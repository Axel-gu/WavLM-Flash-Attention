import torch
from transformers import WavLMModel, WavLMConfig
import time
import os
from FlashWavLMAttention.patch_wavlm import apply_memory_optimization

def test_correctness():
    print("--- Testing WavLM Correctness ---")
    
    # Use a standard config
    config = WavLMConfig.from_pretrained("microsoft/wavlm-base-plus")
    # Small model for quick test
    config.num_hidden_layers = 2 
    config.hidden_size = 768
    config.num_attention_heads = 12
    
    model = WavLMModel(config)
    model.eval()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    
    # Create random input
    B, L = 2, 200 # Short sequence
    # WavLMModel takes input_values (raw audio)
    # 16kHz audio. 20000 samples = 1.25s
    L_audio = 16000
    input_values = torch.randn(B, L_audio, device=device)
    
    print("Running Baseline...")
    with torch.no_grad():
        outputs_base = model(input_values)
        hidden_base = outputs_base.last_hidden_state
        
    print("Applying Optimization...")
    apply_memory_optimization(model)
    
    print("Running Optimized...")
    with torch.no_grad():
        outputs_opt = model(input_values)
        hidden_opt = outputs_opt.last_hidden_state
        
    # Compare
    diff = (hidden_base - hidden_opt).abs().max()
    mean_diff = (hidden_base - hidden_opt).abs().mean()
    
    print(f"Max Diff: {diff:.6f}")
    print(f"Mean Diff: {mean_diff:.6f}")
    
    if diff < 1e-4:
        print("PASS: Differences are within acceptable range (TF32/FP32 diffs expected).")
    else:
        print("FAIL: Differences are too large.")

def test_correctness_with_padding():
    print("\n--- Testing WavLM Correctness with Padding (Variable Lengths) ---")
    
    config = WavLMConfig.from_pretrained("microsoft/wavlm-base-plus")
    config.num_hidden_layers = 2 
    config.hidden_size = 768
    config.num_attention_heads = 12
    
    model = WavLMModel(config)
    model.eval()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    
    # Create batch with variable lengths
    B = 16
    max_audio_len = 32000 # 2 seconds
    
    input_values = torch.randn(B, max_audio_len, device=device)
    attention_mask = torch.ones(B, max_audio_len, device=device, dtype=torch.long)
    
    import random
    lengths = []
    
    for i in range(B):
        # Ensure at least one full length
        if i == 0:
            l = max_audio_len 
        else:
            # Random length between 1000 and max
            l = random.randint(1000, max_audio_len)
            
        lengths.append(l)
        
        if l < max_audio_len:
            input_values[i, l:] = 0.0
            attention_mask[i, l:] = 0
    
    print(f"Batch Size: {B}")
    print(f"Lengths: {lengths}")
            
    print("Running Baseline with Padding...")
    with torch.no_grad():
        outputs_base = model(input_values, attention_mask=attention_mask)
        hidden_base = outputs_base.last_hidden_state
        
    print("Applying Optimization...")
    apply_memory_optimization(model)
    
    print("Running Optimized with Padding...")
    with torch.no_grad():
        outputs_opt = model(input_values, attention_mask=attention_mask)
        hidden_opt = outputs_opt.last_hidden_state
        
    # Compare Global Diff
    diff = (hidden_base - hidden_opt).abs().max()
    print(f"Max Diff (Global): {diff:.6f}")

    # Check Valid Regions
    max_valid_diff = 0.0
    
    for i in range(B):
        l = lengths[i]
        # WavLM downsampling factor is roughly 320
        # Valid tokens approx l // 320
        # To be safe, check up to (l // 320) - 2
        valid_tokens = max(1, (l // 320) - 2)
        
        diff_sample = (hidden_base[i, :valid_tokens] - hidden_opt[i, :valid_tokens]).abs().max()
        max_valid_diff = max(max_valid_diff, diff_sample)
        
    print(f"Max Diff (Valid Regions): {max_valid_diff:.6f}")
    
    if max_valid_diff < 1e-4:
        print("PASS: Differences with padding are within acceptable range.")
    else:
        print("FAIL: Differences with padding are too large.")

def test_memory_weighted_sum():
    print("\n--- Testing Weighted Sum Memory Optimization ---")
    
    config = WavLMConfig.from_pretrained("microsoft/wavlm-base-plus")
    config.num_hidden_layers = 4
    model = WavLMModel(config)
    apply_memory_optimization(model)
    model.to("cuda")
    model.eval()
    
    B, L_audio = 1, 16000
    input_values = torch.randn(B, L_audio, device="cuda")
    
    weights = torch.randn(config.num_hidden_layers + 1, device="cuda")
    
    with torch.no_grad():
        extract_features = model.feature_extractor(input_values)
        extract_features = extract_features.transpose(1, 2)
        extract_features, _ = model.feature_projection(extract_features)
        
        out = model.encoder(
            extract_features,
            layer_weights=weights
        )
        
        print("Weighted Sum Output Shape:", out.last_hidden_state.shape)
        print("Optimization successfully ran without error.")

if __name__ == "__main__":
    test_correctness()
    test_correctness_with_padding()
    test_memory_weighted_sum()
