#!/usr/bin/env python3
"""
Nortlin Sonnet - Performance Benchmark
Compara CPU vs GPU v Etapa 1 vs Etapa 2
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch
import torch.nn as nn
import time
import os

# Suprimir avisos
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import warnings
warnings.filterwarnings("ignore")

class SimpleBenchmark:
    def __init__(self):
        self.results = {}
        
    def benchmark_forward_pass(self, model, x, device="cpu", num_runs=10):
        """Benchmark forward pass"""
        model = model.to(device)
        x = x.to(device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(2):
                _ = model(x)
        
        # Time
        if device == "cuda":
            torch.cuda.synchronize()
        
        start = time.time()
        with torch.no_grad():
            for _ in range(num_runs):
                _ = model(x)
        
        if device == "cuda":
            torch.cuda.synchronize()
        
        elapsed = time.time() - start
        return elapsed / num_runs
    
    def benchmark_training_step(self, model, x, y, device="cpu", num_runs=10):
        """Benchmark training step"""
        model = model.to(device)
        x = x.to(device)
        y = y.to(device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        
        # Warmup
        for _ in range(2):
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
        
        if device == "cuda":
            torch.cuda.synchronize()
        
        start = time.time()
        for _ in range(num_runs):
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
        
        if device == "cuda":
            torch.cuda.synchronize()
        
        elapsed = time.time() - start
        return elapsed / num_runs
    
    def print_results(self):
        print("\n" + "="*70)
        print("📊 PERFORMANCE BENCHMARK - Nortlin Sonnet")
        print("="*70)
        
        print("\n┌─ Forward Pass (10x, ms) ─────────────────────┐")
        for key, val in self.results.items():
            if "forward" in key:
                model = key.split("-")[0]
                device = key.split("-")[1]
                ms = val * 1000
                print(f"│ {model:20} ({device:4}): {ms:8.2f} ms")
        print("└──────────────────────────────────────────────┘")
        
        print("\n┌─ Training Step (10x, ms) ────────────────────┐")
        for key, val in self.results.items():
            if "training" in key:
                model = key.split("-")[0]
                device = key.split("-")[1]
                ms = val * 1000
                print(f"│ {model:20} ({device:4}): {ms:8.2f} ms")
        print("└──────────────────────────────────────────────┘")
        
        # Speedups
        print("\n┌─ GPU Speedup (vs CPU) ───────────────────────┐")
        for model_name in ["Etapa1", "Etapa2", "GPU"]:
            forward_cpu_key = f"{model_name}-cpu-forward"
            forward_gpu_key = f"{model_name}-cuda-forward"
            
            if forward_cpu_key in self.results and forward_gpu_key in self.results:
                speedup = self.results[forward_cpu_key] / self.results[forward_gpu_key]
                print(f"│ {model_name:20}: {speedup:6.1f}x faster")
        print("└──────────────────────────────────────────────┘")
        
        # Memory
        print("\n┌─ GPU Memory Usage ────────────────────────────┐")
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**2
            cached = torch.cuda.memory_cached() / 1024**2
            total = torch.cuda.get_device_properties(0).total_memory / 1024**2
            print(f"│ Allocated: {allocated:6.1f} MB")
            print(f"│ Cached:    {cached:6.1f} MB")
            print(f"│ Total GPU: {total:6.0f} MB")
        print("└──────────────────────────────────────────────┘")

def estimate_training_time(epoch_time_sec, num_epochs=200):
    """Estima tempo total de treinamento"""
    total_sec = epoch_time_sec * num_epochs
    hours = total_sec / 3600
    
    return {
        'total_seconds': total_sec,
        'total_hours': hours,
        'total_minutes': total_sec / 60,
    }

def main():
    print("\n🚀 Iniciando Benchmark de Performance...")
    print("GPU disponivel?", "✅ SIM" if torch.cuda.is_available() else "❌ NAO")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    benchmark = SimpleBenchmark()
    
    # ========================
    # ETAPA 1 - Simple Model
    # ========================
    print("\n[1/3] Carregando Etapa1 (Simple Model)...")
    from tokenizer import SimpleTokenizer
    try:
        from model import SimpleLanguageModel
    except ImportError:
        print("   ⚠️  SimpleLanguageModel não encontrado, pulando Etapa 1")
        return
    
    tokenizer = SimpleTokenizer()
    vocab_size = tokenizer.vocab_size
    
    model_etapa1 = SimpleLanguageModel(
        vocab_size=vocab_size,
        embedding_dim=128,
        hidden_dim=256,
        num_layers=2,
        max_seq_len=128
    )
    print(f"   Parametros: {sum(p.numel() for p in model_etapa1.parameters()):,}")
    
    # Test data
    batch_size = 32
    seq_len = 128
    x_cpu = torch.randint(0, vocab_size, (batch_size, seq_len))
    y_cpu = torch.randint(0, vocab_size, (batch_size, 1))
    
    # CPU Benchmark
    print("   Benchmarking CPU...")
    forward_cpu = benchmark.benchmark_forward_pass(model_etapa1, x_cpu, device="cpu")
    benchmark.results["Etapa1-cpu-forward"] = forward_cpu
    training_cpu = benchmark.benchmark_training_step(model_etapa1, x_cpu, y_cpu.squeeze(), device="cpu")
    benchmark.results["Etapa1-cpu-training"] = training_cpu
    
    # GPU Benchmark
    if torch.cuda.is_available():
        print("   Benchmarking GPU...")
        forward_gpu = benchmark.benchmark_forward_pass(model_etapa1, x_cpu, device="cuda")
        benchmark.results["Etapa1-cuda-forward"] = forward_gpu
        training_gpu = benchmark.benchmark_training_step(model_etapa1, x_cpu, y_cpu.squeeze(), device="cuda")
        benchmark.results["Etapa1-cuda-training"] = training_gpu
    
    # ========================
    # ETAPA 2 - Attention Model
    # ========================
    print("\n[2/3] Carregando Etapa2 (Attention Model)...")
    try:
        from model import ImprovedLanguageModel
        
        model_etapa2 = ImprovedLanguageModel(
            vocab_size=vocab_size,
            embedding_dim=256,
            num_heads=4,
            hidden_dim=512,
            num_layers=4,
            max_seq_len=128
        )
        print(f"   Parametros: {sum(p.numel() for p in model_etapa2.parameters()):,}")
        
        # CPU Benchmark
        print("   Benchmarking CPU...")
        forward_cpu = benchmark.benchmark_forward_pass(model_etapa2, x_cpu, device="cpu", num_runs=5)
        benchmark.results["Etapa2-cpu-forward"] = forward_cpu
        training_cpu = benchmark.benchmark_training_step(model_etapa2, x_cpu, y_cpu.squeeze(), device="cpu", num_runs=5)
        benchmark.results["Etapa2-cpu-training"] = training_cpu
        
        # GPU Benchmark
        if torch.cuda.is_available():
            print("   Benchmarking GPU...")
            forward_gpu = benchmark.benchmark_forward_pass(model_etapa2, x_cpu, device="cuda", num_runs=5)
            benchmark.results["Etapa2-cuda-forward"] = forward_gpu
            training_gpu = benchmark.benchmark_training_step(model_etapa2, x_cpu, y_cpu.squeeze(), device="cuda", num_runs=5)
            benchmark.results["Etapa2-cuda-training"] = training_gpu
    except ImportError:
        print("   ⚠️  Etapa2 nao encontrada, pulando...")
    
    # ========================
    # GPU VERSION - Optimized
    # ========================
    print("\n[3/3] Carregando GPU Version...")
    try:
        from config import D_MODEL, NUM_HEADS, HIDDEN_DIM, NUM_LAYERS, SEQUENCE_LENGTH
        from model import create_model_gpu
        
        model_gpu = create_model_gpu(vocab_size)
        print(f"   Parametros: {sum(p.numel() for p in model_gpu.parameters()):,}")
        
        # Test data com seq_len maior
        x_gpu = torch.randint(0, vocab_size, (batch_size, SEQUENCE_LENGTH))
        
        # GPU Benchmark
        if torch.cuda.is_available():
            print("   Benchmarking GPU...")
            forward_gpu = benchmark.benchmark_forward_pass(model_gpu, x_gpu, device="cuda")
            benchmark.results["GPU-cuda-forward"] = forward_gpu
            training_gpu = benchmark.benchmark_training_step(model_gpu, x_gpu, y_cpu.squeeze(), device="cuda")
            benchmark.results["GPU-cuda-training"] = training_gpu
    except Exception as e:
        print(f"   ⚠️  GPU Version error: {e}")
    
    # ========================
    # Print Results
    # ========================
    benchmark.print_results()
    
    # ========================
    # Training Time Estimates
    # ========================
    print("\n┌─ Estimativas de Tempo (200 epochs) ────────┐")
    
    if torch.cuda.is_available() and "GPU-cuda-forward" in benchmark.results:
        # Assumir 10 forward+backward por epocha com dataset 132KB
        # 132KB / batch 256 ≈ 516 batches por epoch
        BATCHES_PER_EPOCH = 516
        time_per_batch = benchmark.results["GPU-cuda-training"]
        time_per_epoch = time_per_batch * BATCHES_PER_EPOCH
        
        estimate = estimate_training_time(time_per_epoch, 200)
        print(f"│ GPU Training (200 epochs):")
        print(f"│   per epoch: {time_per_epoch:.1f}s ({time_per_epoch/60:.1f} min)")
        print(f"│   total: {estimate['total_hours']:.1f}h ({estimate['total_minutes']:.0f} min)")
    print("└────────────────────────────────────────────┘")
    
    print("\n✅ Benchmark completo!")
    print("\n💡 Dica: Rode 'python setup.py' para começar o treinamento")

if __name__ == "__main__":
    main()
