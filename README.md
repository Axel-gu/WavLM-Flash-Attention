# FlashWavLMAttention

This directory contains a standalone, high-performance implementation of WavLM Attention using OpenAI Triton. It is designed to be a drop-in replacement for HuggingFace Transformers' `WavLMModel` to significantly reduce memory usage and increase inference speed, especially for long audio sequences.

## Features

*   **Triton Flash Attention Kernel**: Custom Triton kernel optimized for WavLM's specific requirements (Gated Relative Position Bias).
*   **Memory Optimization**: 
    *   Flash Attention reduces $O(L^2)$ attention matrix memory to linear.
    *   Optimized `WavLMEncoder` forward pass supports $O(1)$ memory layer-wise weighted sum accumulation (useful for feature extraction tasks).
*   **Precision Aligned**: Numerically aligned with PyTorch implementation (disables TF32 in critical sections to maintain precision).
*   **Easy Integration**: Simple patch function to upgrade existing HuggingFace models.

## Algorithm

The core innovation is the integration of WavLM's Gated Relative Position Bias into the Flash Attention block-wise computation. Below is the pseudocode for the Triton kernel:

```python
Algorithm: WavLM Flash Attention Forward Pass
Input: Q, K, V, Gate, BiasTable, KeyPaddingMask, sm_scale
Output: O

# Parallelize over Batch (B) and Heads (H)
for b in 0..B, h in 0..H:
    # Split Q into blocks of size BLOCK_M (Parallelized via Triton Grid)
    for i in 0..ceil(L/BLOCK_M):
        # Initialize accumulators for Online Softmax
        m_i = -inf  # Max score for numerical stability
        l_i = 0     # Denominator (sum of exponentials)
        acc_i = 0   # Numerator (weighted sum of V)

        # Load Q block and Gate block (SRAM)
        Q_i = Load(Q[b, h, i*BLOCK_M:(i+1)*BLOCK_M, :])
        Gate_i = Load(Gate[b, h, i*BLOCK_M:(i+1)*BLOCK_M])
        
        # Scale Q
        Q_i = Q_i * sm_scale

        # Iterate over K, V blocks of size BLOCK_N
        for j in 0..ceil(L/BLOCK_N):
            # Load K block (SRAM)
            K_j = Load(K[b, h, j*BLOCK_N:(j+1)*BLOCK_N, :])

            # 1. Compute Raw Attention Scores
            S_ij = Q_i @ K_j^T  # (BLOCK_M, BLOCK_N)

            # 2. Compute Gated Position Bias (On-the-fly)
            # Calculate relative position indices for the current block
            # RelPos_ij[row, col] = (col_idx - row_idx) + (L - 1)
            RelPos_ij = CalculateBlockRelPos(i, j) 
            
            # Lookup Bias values from pre-computed O(L) table
            Bias_ij = Lookup(BiasTable[h], RelPos_ij)
            
            # Apply Gating Mechanism
            # Bias_ij = Bias_ij * Gate_i (Broadcast)
            Bias_ij = Bias_ij * Gate_i
            
            # Add Bias to Scores
            S_ij = S_ij + Bias_ij

            # 3. Apply KeyPaddingMask
            Mask_j = Load(KeyPaddingMask[b, j*BLOCK_N:(j+1)*BLOCK_N])
            S_ij = Where(Mask_j == 0, -inf, S_ij)

            # 4. Online Softmax Update (Standard FlashAttention Logic)
            m_i_new = max(m_i, rowmax(S_ij))
            P_ij = exp(S_ij - m_i_new)
            
            # Rescale previous accumulators
            alpha = exp(m_i - m_i_new)
            l_i = l_i * alpha + rowsum(P_ij)
            
            # Load V block (SRAM)
            V_j = Load(V[b, h, j*BLOCK_N:(j+1)*BLOCK_N, :])
            
            # Update Attention Output Accumulator
            acc_i = acc_i * alpha + P_ij @ V_j
            
            # Update max for next iteration
            m_i = m_i_new

        # Finalize Output
        O_i = acc_i / l_i
        Store(Out[b, h, i*BLOCK_M:(i+1)*BLOCK_M, :], O_i)
```

## Structure

*   `wavlm_flash_attn.py`: The core Triton kernel implementation.
*   `wavlm_triton_attention.py`: A `torch.nn.Module` wrapper that inherits from `transformers.WavLMAttention` and uses the Triton kernel.
*   `patch_wavlm.py`: Utilities to patch a `WavLMModel` instance in-place.
*   `test_correctness.py`: Script to verify numerical correctness against the original implementation.
*   `benchmark.py`: Script to benchmark memory and speed improvements.

## Usage

### Prerequisites

*   `torch`
*   `triton`
*   `transformers`

### How to use

Simply import `apply_memory_optimization` and pass your WavLM model to it.

```python
import torch
from transformers import WavLMModel
# Make sure FlashWavLMAttention is in your PYTHONPATH
from FlashWavLMAttention.patch_wavlm import apply_memory_optimization

# 1. Load your model
model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus")
model = model.cuda()

# 2. Apply optimization (In-place)
# This replaces all WavLMAttention layers with the Triton version
# And patches the encoder to support memory-efficient weighted sum
apply_memory_optimization(model)

# 3. Run inference as usual
input_values = torch.randn(1, 16000).cuda()
outputs = model(input_values)
```

### Advanced: Layer-wise Weighted Sum

If you are using WavLM for feature extraction where you need a weighted sum of all layers (e.g. for ASR or classification), the patched encoder supports an efficient $O(1)$ memory accumulation method.

```python
# Weights for each layer (num_layers + 1)
weights = torch.softmax(torch.randn(13), dim=0).cuda()

# Pass layer_weights to the encoder
# Note: You usually need to access the encoder directly or modify the forward call
outputs = model.encoder(
    hidden_states, 
    layer_weights=weights
)
# outputs.last_hidden_state will contain the weighted sum
```

## Performance

Benchmarks were conducted on an NVIDIA RTX 4090 GPU.

### Single Batch (Duration vs Memory/Speed)

| Duration (s) | Baseline Mem (MB) | Opt Mem (MB) | Speedup |
| :--- | :--- | :--- | :--- |
| 10 | 528.78 | 547.03 | 4.25x |
| 30 | 842.67 | 860.92 | 3.43x |
| 60 | 1676.73 | 1331.42 | 6.69x |
| 90 | 3257.13 | 1801.91 | 6.08x |
| 120 | 5455.87 | 2271.99 | 6.16x |

*Note: For short sequences, the memory usage is dominated by model weights and intermediate activations rather than the attention matrix, so savings are minimal. However, for long sequences (e.g., 120s), the $O(L^2)$ to $O(L)$ reduction becomes critical, saving >50% memory.*

### Padded Batch Inference

Scenario: Batch Size = 16, Audio Lengths linearly distributed from 2s to 30s.

| Metric | Baseline | Optimized |
| :--- | :--- | :--- |
| Memory (MB) | 8328.02 | 8328.02 |
| Time (s) | 0.482 | 0.253 |
| Speedup | - | **1.91x** |

*Note: The Triton kernel implements efficient **Block Skipping** for padded regions. It skips computation for blocks that are entirely padding, resulting in nearly 2x speedup for this variable-length batch scenario.*
