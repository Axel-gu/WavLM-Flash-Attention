import torch
import torch.nn as nn
import math
from typing import Optional, Tuple
from transformers.models.wavlm.modeling_wavlm import WavLMAttention
from .wavlm_flash_attn import wavlm_flash_attn_func

class WavLMAttentionTriton(WavLMAttention):
    """
    WavLMAttention with Triton-optimized forward pass.
    Inherits from WavLMAttention to maintain compatibility and state_dict structure.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_bias: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        index=0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        """
        Optimized forward pass using Triton kernel.
        """
        bsz, tgt_len, _ = hidden_states.size()

        # 1. Projections (Q, K, V)
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # Reshape to (B, H, L, D)
        q = q.view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 2. Compute Gating Mechanism
        # Use hidden_states for gating (matching Transformers implementation)
        # input to linear: (B, H, L, D/H)
        
        gated_inputs = hidden_states.view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        relative_position_proj = self.gru_rel_pos_linear(gated_inputs) # (B, H, L, 8)
        relative_position_proj = relative_position_proj.view(bsz, self.num_heads, tgt_len, 2, 4).sum(-1) # (B, H, L, 2)

        gate_a, gate_b = torch.sigmoid(relative_position_proj).chunk(2, dim=-1) # (B, H, L, 1)
        gate_output = gate_a * (gate_b * self.gru_rel_pos_const - 1.0) + 2.0 # (B, H, L, 1)

        # Prepare Gate for Kernel: (B, H, L)
        gate_for_kernel = gate_output.squeeze(-1)
        
        # 3. Prepare Bias Table (O(L) memory)
        
        bias_lookup_table = None
        
        if position_bias is not None:
             # Assume passed position_bias IS the lookup table from previous layer
             # We assume it is (H, 2L-1) or similar appropriate shape
             bias_lookup_table = position_bias
        elif hasattr(self, "rel_attn_embed"):
            # Generate all possible relative distances: [-(L-1), ..., 0, ..., L-1]
            context_len = tgt_len
            memory_len = tgt_len # Self-attention
            dists = torch.arange(-(context_len - 1), memory_len, device=hidden_states.device, dtype=torch.long)
            
            # Compute bucket indices
            final_bucket_idxs = self._relative_positions_bucket(dists)
            
            # Lookup Bias Values
            bias_values_all = self.rel_attn_embed(final_bucket_idxs) # (2L-1, H)
            bias_lookup_table = bias_values_all.transpose(0, 1).contiguous() # (H, 2L-1)
        
        if bias_lookup_table is None:
             # Fallback: should usually not happen if first layer has rel_attn_embed
             # But if it happens, use zeros
             bias_lookup_table = torch.zeros((self.num_heads, 2*tgt_len - 1), device=hidden_states.device, dtype=hidden_states.dtype)

        # 4. Run Triton Attention
        # Ensure inputs are contiguous
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        gate_for_kernel = gate_for_kernel.contiguous()
        
        # Handle attention_mask from Transformers (additive float) -> Triton (binary int)
        # Transformers mask: 0.0 for keep, -inf (or large neg) for pad
        # Triton kernel expects: 1 for keep, 0 for pad (or similar logic in kernel)
        # Our kernel logic: is_padded = mask_val == 0. So 0 means PAD.
        
        key_padding_mask_bool = None
        if attention_mask is not None:
             if attention_mask.dtype in [torch.float16, torch.float32, torch.bfloat16]:
                 # Check if it's the standard additive mask
                 # We assume 0.0 is keep.
                 
                 # Collapse dimensions if 4D (B, 1, 1, L)
                 if attention_mask.dim() == 4:
                     mask_sq = attention_mask.squeeze(1).squeeze(1)
                 else:
                     mask_sq = attention_mask
                 
                 # Create binary mask: 1 where 0.0 (keep), 0 otherwise
                 key_padding_mask_bool = (mask_sq == 0.0).int()
             else:
                 # Assume it's already boolean/int or compatible
                 # If it's boolean, True means keep usually? 
                 # Transformers sometimes passes boolean mask (B, L) where False is masked?
                 # Standard is: 1 for keep, 0 for masked in some contexts, OR 1 for masked in others (BERT).
                 # WavLMModel._compute_mask returns mask where 1 is masked (pad)? No.
                 # Let's verify WavLM behavior.
                 # WavLMModel uses _prepare_4d_attention_mask.
                 # If we receive non-float, convert.
                 key_padding_mask_bool = attention_mask.int()

        # Calculate Sequence Lengths for Block Skipping
        # key_padding_mask_bool: [B, L], 1 for keep, 0 for pad
        if key_padding_mask_bool is not None:
             seqlens = key_padding_mask_bool.sum(dim=1).int()
        else:
             seqlens = torch.full((bsz,), tgt_len, device=q.device, dtype=torch.int32)

        sm_scale = 1.0 / math.sqrt(self.head_dim)
        
        attn_output = wavlm_flash_attn_func(
            q, k, v, 
            gate_for_kernel, 
            bias_lookup_table, 
            key_padding_mask=key_padding_mask_bool, 
            seqlens=seqlens,
            sm_scale=sm_scale
        )
        
        # 5. Reshape Output
        # attn_output is (B, H, L, D)
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, tgt_len, self.embed_dim)
        attn_output = self.out_proj(attn_output)
        
        # We don't return attn_weights in optimized path usually
        attn_weights = None 
        
        # We return position_bias=bias_lookup_table so subsequent layers can reuse it
        return attn_output, attn_weights, bias_lookup_table
