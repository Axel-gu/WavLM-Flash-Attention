import torch
import triton
import triton.language as tl
import math

@triton.jit
def _wavlm_flash_attn_fwd_kernel(
    Q, K, V, Gate, BiasTable, sm_scale, KeyPaddingMask, Seqlens,
    L, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_gz, stride_gh, stride_gm,  # Gate strides: (B, H, L)
    stride_bh, stride_bl,             # BiasTable strides: (H, 2*L-1)
    stride_mz, stride_mn,             # KeyPaddingMask strides: (B, L)
    stride_oz, stride_oh, stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr
):
    # Grid: (M, H, B)
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    # Load Actual Sequence Length for this Batch
    actual_len = tl.load(Seqlens + pid_b)

    # --- Optimization 1: Skip Padded Query Blocks ---
    # If the start of this block is beyond the actual length, it's all padding.
    # We just write zeros and exit.
    if pid_m * BLOCK_M >= actual_len:
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tl.arange(0, HEAD_DIM)
        o_ptrs = Out + (pid_b * stride_oz + pid_h * stride_oh + offs_m[:, None] * stride_om + offs_k[None, :] * stride_on)
        # We must mask store because L might not be multiple of BLOCK_M (though here we are in padded region)
        # But safely, we just store 0.
        tl.store(o_ptrs, tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32), mask=offs_m[:, None] < L)
        return

    # Q offsets
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, HEAD_DIM)
    
    # Pointers to Q
    # Q: [B, H, L, D]
    q_ptrs = Q + (pid_b * stride_qz + pid_h * stride_qh + offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk)
    
    # Load Q
    # Masking for L not multiple of BLOCK_M AND strictly within actual_len
    # Actually, standard masking uses L (tensor size), but we can use actual_len for stricter masking?
    # Usually padded tokens in Q are not attended TO, but their OUTPUT is ignored.
    # Loading them is fine (they are in memory).
    q_mask = offs_m[:, None] < actual_len
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)

    # Load Gate
    # Gate: [B, H, L]
    # We need gate for the current query block
    gate_ptrs = Gate + (pid_b * stride_gz + pid_h * stride_gh + offs_m * stride_gm)
    gate = tl.load(gate_ptrs, mask=offs_m < actual_len, other=0.0)
    # gate shape: [BLOCK_M]
    # Expand to [BLOCK_M, 1] for broadcasting
    gate = gate[:, None]

    # Initialize stats
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    
    # Scale Q by sm_scale
    # Cast back to input dtype for dot product
    DTYPE = Q.dtype.element_ty
    q = (q * sm_scale).to(DTYPE)

    # Pointers to K, V base
    k_base = K + (pid_b * stride_kz + pid_h * stride_kh)
    v_base = V + (pid_b * stride_vz + pid_h * stride_vh)
    
    k_term = offs_k[:, None] * stride_kk
    v_term = offs_k[None, :] * stride_vk
    
    # Pointers to BiasTable base
    # BiasTable: [H, 2*L-1]
    # The index is (n - m) + (L - 1)
    # n is in loop, m is offs_m
    bias_base = BiasTable + (pid_h * stride_bh)
    
    # Pointers to KeyPaddingMask
    # KeyPaddingMask: [B, L]
    mask_base = KeyPaddingMask + (pid_b * stride_mz)

    offs_n = tl.arange(0, BLOCK_N)

    # --- Optimization 2: Loop only up to actual_len ---
    # We use actual_len as the loop bound.
    # range in Triton handles dynamic bounds efficiently.
    for start_n in range(0, actual_len, BLOCK_N):
        cols = start_n + offs_n
        
        # Load K
        # K shape: [HEAD_DIM, BLOCK_N]
        k_ptrs = k_base + k_term + cols[None, :] * stride_kn
        k_mask = cols[None, :] < actual_len
        k = tl.load(k_ptrs, mask=k_mask, other=0.0)
        
        # Compute QK^T
        # Q: [BLOCK_M, HEAD_DIM]
        # K: [HEAD_DIM, BLOCK_N]
        # qk = tl.dot(q, k) -> [BLOCK_M, BLOCK_N]
        qk = tl.dot(q, k, allow_tf32=False)
        
        # Compute Bias
        # rel_pos = n - m + (L - 1)
        # Note: We MUST use L (max length) for relative position consistency
        # even if we loop up to actual_len.
        rel_pos = cols[None, :] - offs_m[:, None] + (L - 1)
        
        # Load bias
        # We need to load from BiasTable based on rel_pos
        # Since rel_pos is not contiguous in a simple way for block loading, 
        # we calculate pointers.
        
        bias_ptrs = bias_base + rel_pos * stride_bl
        
        # Mask for bias loading: we care about n < actual_len and m < actual_len
        bias_mask = (cols[None, :] < actual_len) & (offs_m[:, None] < actual_len)
        
        # Safe loading
        bias = tl.load(bias_ptrs, mask=bias_mask, other=0.0) 
        
        # Apply Gated Bias
        # bias = bias * gate
        # gate is [BLOCK_M, 1]
        bias = bias * gate
        
        # Add to score
        qk = qk + bias.to(DTYPE)
        
        # Apply KeyPaddingMask
        # KeyPaddingMask: [B, L]
        # Load mask for current cols
        # Note: If mask is contiguous, 'cols < actual_len' is sufficient.
        # But we keep this to support non-contiguous masks if needed,
        # or just for extra safety.
        mask_ptrs = mask_base + cols * stride_mn
        # mask_val: [BLOCK_N]
        mask_val = tl.load(mask_ptrs, mask=cols < actual_len, other=0.0)
        # Broadcast to [BLOCK_M, BLOCK_N]
        
        is_padded = mask_val[None, :] == 0
        qk = tl.where(is_padded, float("-inf"), qk)
        
        # Mask out-of-bounds keys for Attention (boundary check)
        qk = tl.where(cols[None, :] < actual_len, qk, float("-inf"))
        
        # Online Softmax
        m_i_new = tl.maximum(m_i, tl.max(qk, 1))
        
        # p = exp(qk - m_i_new)
        p = tl.exp(qk - m_i_new[:, None])
        
        # alpha = exp(m_i - m_i_new)
        alpha = tl.exp(m_i - m_i_new)
        
        # l_i update
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_i_new
        
        # Load V
        # V: [BLOCK_N, HEAD_DIM]
        v_ptrs = v_base + cols[:, None] * stride_vn + v_term
        v = tl.load(v_ptrs, mask=cols[:, None] < actual_len, other=0.0)
        
        # acc update
        # acc = acc * alpha + p @ v
        acc = acc * alpha[:, None] + tl.dot(p.to(DTYPE), v, allow_tf32=False)
    
    # Finalize
    # Check for division by zero (if all keys masked or m_i is -inf)
    # If m_i is still -inf, it means no valid keys were found.
    # l_i should be 0.
    # We avoid NaN by masking.
    
    # If l_i == 0, we set it to 1.0 to avoid NaN, result will be 0 anyway because acc is 0.
    l_i = tl.where(l_i == 0.0, 1.0, l_i)
    acc = acc / l_i[:, None]
    
    # Store Output
    # Out: [B, H, L, D]
    o_ptrs = Out + (pid_b * stride_oz + pid_h * stride_oh + offs_m[:, None] * stride_om + offs_k[None, :] * stride_on)
    tl.store(o_ptrs, acc, mask=q_mask)

def wavlm_flash_attn_func(q, k, v, gate, bias_table, key_padding_mask=None, seqlens=None, sm_scale=1.0):
    # Shape checks
    # q: [B, H, L, D]
    # k: [B, H, L, D]
    # v: [B, H, L, D]
    # gate: [B, H, L]
    # bias_table: [H, 2*L-1]
    # key_padding_mask: [B, L] (optional)
    # seqlens: [B] (optional, but recommended for speed)
    
    B, H, L, D = q.shape
    
    if key_padding_mask is None:
        # Create all-ones mask
        key_padding_mask = torch.ones((B, L), device=q.device, dtype=torch.int32)
    else:
        # Ensure it's contiguous and correct type/shape
        if key_padding_mask.dim() == 2:
            pass # [B, L]
        elif key_padding_mask.dim() == 4:
            # Often passed as [B, 1, 1, L]
            key_padding_mask = key_padding_mask.squeeze(1).squeeze(1)
        
        key_padding_mask = key_padding_mask.contiguous()

    if seqlens is None:
         # Default to full length
         seqlens = torch.full((B,), L, device=q.device, dtype=torch.int32)
    else:
         seqlens = seqlens.contiguous()
    
    # Output buffer
    o = torch.empty_like(q)
    
    # Grid
    BLOCK_M = 64
    BLOCK_N = 64
    num_warps = 4
    num_stages = 2

    grid = lambda META: (
        triton.cdiv(L, BLOCK_M),
        H,
        B
    )
    
    _wavlm_flash_attn_fwd_kernel[grid](
        q, k, v, gate, bias_table, sm_scale, key_padding_mask, seqlens,
        L, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        gate.stride(0), gate.stride(1), gate.stride(2),
        bias_table.stride(0), bias_table.stride(1),
        key_padding_mask.stride(0), key_padding_mask.stride(1),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=D,
        num_warps=num_warps, num_stages=num_stages
    )
    
    return o
