import torch
import time
from transformers import WavLMModel, WavLMConfig
from FlashWavLMAttention.patch_wavlm import apply_memory_optimization

def benchmark():
    print("--- Benchmarking WavLM Memory & Speed ---")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("Skipping benchmark on CPU")
        return

    # Config
    config = WavLMConfig.from_pretrained("microsoft/wavlm-base-plus")
    
    durations = [10, 30, 60, 90, 120]
    B = 1
    
    results = {d: {'baseline_mem': 'N/A', 'baseline_time': 'N/A', 'opt_mem': 'N/A', 'opt_time': 'N/A'} for d in durations}
    
    # 1. Baseline Phase
    print("Running Baseline Benchmark...")
    model = WavLMModel(config).to(device)
    model.eval()
    
    for duration in durations:
        L_audio = duration * 16000
        input_values = torch.randn(B, L_audio, device=device)
        
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        try:
            with torch.no_grad():
                # Warmup
                model(input_values)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                
                start = time.time()
                for _ in range(5):
                    model(input_values)
                torch.cuda.synchronize()
                end = time.time()
                
                peak_mem = torch.cuda.max_memory_allocated() / 1024**2
                avg_time = (end - start) / 5
                
                results[duration]['baseline_mem'] = f"{peak_mem:.2f}"
                results[duration]['baseline_time'] = f"{avg_time:.3f}"
                print(f"Duration {duration}s: {peak_mem:.2f} MB, {avg_time:.3f} s")
        except Exception as e:
            results[duration]['baseline_mem'] = "OOM"
            print(f"Duration {duration}s: OOM")

    del model
    torch.cuda.empty_cache()
    
    # 2. Optimized Phase
    print("\nRunning Optimized Benchmark...")
    model = WavLMModel(config)
    apply_memory_optimization(model)
    model.to(device)
    model.eval()
    
    for duration in durations:
        L_audio = duration * 16000
        input_values = torch.randn(B, L_audio, device=device)
        
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        try:
            with torch.no_grad():
                # Warmup
                model(input_values)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                
                start = time.time()
                for _ in range(5):
                    model(input_values)
                torch.cuda.synchronize()
                end = time.time()
                
                peak_mem = torch.cuda.max_memory_allocated() / 1024**2
                avg_time = (end - start) / 5
                
                results[duration]['opt_mem'] = f"{peak_mem:.2f}"
                results[duration]['opt_time'] = f"{avg_time:.3f}"
                print(f"Duration {duration}s: {peak_mem:.2f} MB, {avg_time:.3f} s")
        except Exception as e:
            results[duration]['opt_mem'] = f"Fail: {e}"
            print(f"Duration {duration}s: Fail")
            
    # Print Summary Table
    print("\n" + "=" * 85)
    print(f"{'Duration (s)':<15} | {'Baseline Mem (MB)':<20} | {'Opt Mem (MB)':<15} | {'Speedup':<10}")
    print("-" * 85)
    
    for d in durations:
        base_mem = results[d]['baseline_mem']
        opt_mem = results[d]['opt_mem']
        base_time = results[d]['baseline_time']
        opt_time = results[d]['opt_time']
        
        speedup = "N/A"
        if base_time != "N/A" and opt_time != "N/A":
            try:
                s = float(base_time) / float(opt_time)
                speedup = f"{s:.2f}x"
            except:
                pass
                
        print(f"{d:<15} | {base_mem:<20} | {opt_mem:<15} | {speedup:<10}")
    print("=" * 85)

    # --- Padded Batch Benchmark ---
    print("\n--- Benchmarking Padded Batch (B=16, Max=30s) ---")
    
    B_pad = 16
    max_duration = 30
    L_max = max_duration * 16000
    
    # Construct Batch with variable lengths
    # Linear distribution from 2s to 30s
    lengths = torch.linspace(2 * 16000, L_max, B_pad).long()
    
    input_values_pad = torch.randn(B_pad, L_max, device=device)
    attention_mask_pad = torch.zeros(B_pad, L_max, device=device, dtype=torch.long)
    
    for i in range(B_pad):
        l = lengths[i].item()
        attention_mask_pad[i, :l] = 1
        # input_values outside mask are already random, typically we set them to 0 or leave them
        # WavLM usually expects input_values to be raw audio. 
        # Processor typically pads with 0.
        input_values_pad[i, l:] = 0.0

    # 1. Baseline Padded
    print("Running Baseline Padded...")
    model = WavLMModel(config).to(device)
    model.eval()
    
    base_pad_mem = "N/A"
    base_pad_time = "N/A"
    
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            # Warmup
            model(input_values_pad, attention_mask=attention_mask_pad)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            
            start = time.time()
            for _ in range(5):
                model(input_values_pad, attention_mask=attention_mask_pad)
            torch.cuda.synchronize()
            end = time.time()
            
            peak_mem = torch.cuda.max_memory_allocated() / 1024**2
            avg_time = (end - start) / 5
            
            base_pad_mem = f"{peak_mem:.2f}"
            base_pad_time = f"{avg_time:.3f}"
            print(f"Baseline Padded: {peak_mem:.2f} MB, {avg_time:.3f} s")
    except Exception as e:
        print(f"Baseline Padded OOM/Error: {e}")
        base_pad_mem = "OOM"
        
    del model
    torch.cuda.empty_cache()

    # 2. Optimized Padded
    print("Running Optimized Padded...")
    model = WavLMModel(config)
    apply_memory_optimization(model)
    model.to(device)
    model.eval()
    
    opt_pad_mem = "N/A"
    opt_pad_time = "N/A"
    
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            # Warmup
            model(input_values_pad, attention_mask=attention_mask_pad)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            
            start = time.time()
            for _ in range(5):
                model(input_values_pad, attention_mask=attention_mask_pad)
            torch.cuda.synchronize()
            end = time.time()
            
            peak_mem = torch.cuda.max_memory_allocated() / 1024**2
            avg_time = (end - start) / 5
            
            opt_pad_mem = f"{peak_mem:.2f}"
            opt_pad_time = f"{avg_time:.3f}"
            print(f"Optimized Padded: {peak_mem:.2f} MB, {avg_time:.3f} s")
    except Exception as e:
        print(f"Optimized Padded Error: {e}")
        opt_pad_mem = f"Fail: {e}"

    # Print Padded Summary
    print("\n" + "=" * 60)
    print(f"{'Metric':<20} | {'Baseline':<15} | {'Optimized':<15}")
    print("-" * 60)
    print(f"{'Memory (MB)':<20} | {base_pad_mem:<15} | {opt_pad_mem:<15}")
    print(f"{'Time (s)':<20} | {base_pad_time:<15} | {opt_pad_time:<15}")
    
    speedup_pad = "N/A"
    if base_pad_time != "N/A" and opt_pad_time != "N/A":
         try:
             s = float(base_pad_time) / float(opt_pad_time)
             speedup_pad = f"{s:.2f}x"
         except: pass
    print(f"{'Speedup':<20} | {'':<15} | {speedup_pad:<15}")
    print("=" * 60)

if __name__ == "__main__":
    benchmark()
