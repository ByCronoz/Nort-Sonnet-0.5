"""
Script para verificar setup da GPU e VRAM disponivel
Nortlin Sonnet Coding Edition
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch


def check_gpu():
    """Verifica GPU e exibe informacoes"""
    
    print("=" * 70)
    print("[GPU] Nortlin Sonnet - GPU Status Check")
    print("=" * 70)
    print()
    
    # Check CUDA availability
    print(f"[CUDA] Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[CUDNN] Enabled: {torch.backends.cudnn.enabled}")
        print(f"[Device] {torch.cuda.get_device_name(0)}")
    print()
    
    if not torch.cuda.is_available():
        print("[WARNING] CUDA nao disponivel! Rodando em CPU sera muito lento.")
        print("[TIP] Instale CUDA toolkit para uso de GPU")
        return False
    
    # Device count
    device_count = torch.cuda.device_count()
    print(f"[DEVICES] Quantidade: {device_count}")
    print()
    
    # Per-device info
    for i in range(device_count):
        props = torch.cuda.get_device_properties(i)
        
        print(f"[DEVICE {i}] {props.name}")
        print(f"  - Compute capability: {props.major}.{props.minor}")
        print(f"  - Memory: {props.total_memory / 1e9:.1f} GB")
        print()
    
    # Current device
    current = torch.cuda.current_device()
    print(f"[CURRENT] Device ID: {current}")
    
    # Memory info
    allocated = torch.cuda.memory_allocated(current) / 1e9
    reserved = torch.cuda.memory_reserved(current) / 1e9
    total = torch.cuda.get_device_properties(current).total_memory / 1e9
    
    print(f"[MEMORY] Total: {total:.1f} GB")
    print(f"[MEMORY] Allocated: {allocated:.2f} GB")
    print(f"[MEMORY] Reserved: {reserved:.2f} GB")
    print(f"[MEMORY] Available: {total - allocated:.2f} GB")
    print()
    
    # PyTorch info
    print(f"[PYTORCH] Version: {torch.__version__}")
    print(f"[PYTORCH] CUDA version: {torch.version.cuda}")
    print()
    
    # Recommendation
    print("[RECOMMENDATION]")
    if total >= 12:
        print("  ✓ Excelente! Sua GPU pode treinar Nortlin Sonnet facilmente")
        print("  - Use as configs de GPU para maxima eficiencia")
    elif total >= 8:
        print("  ✓ Bom! Pode treinar com algumas limitacoes")
        print("  - Reduza batch_size se necessario")
    elif total >= 6:
        print("  ~ OK! Pode treinar mas lentamente")
        print("  - Use batch_size pequeno e menos epochs")
    else:
        print("  ~ Limitado! Pode ficar lento")
        print("  - Use CPU para treinos mais simples")
    
    print()
    return True


def estimate_memory(batch_size=256, seq_len=512, d_model=512, num_layers=8):
    """Estima memoria necessaria"""
    
    print("=" * 70)
    print("[MEMORY] Nortlin Sonnet - Memory Estimation")
    print("=" * 70)
    print()
    
    # Model size
    # embeddings + attention layers + ffn layers
    vocab_size = 256
    
    # Aproximacao
    embedding_params = vocab_size * d_model
    per_layer_params = (3 * d_model * d_model) + (2 * d_model * 2048) # attention + ffn
    total_params = embedding_params + (num_layers * per_layer_params)
    
    model_memory = (total_params * 4) / 1e9  # float32
    
    print(f"[MODEL] Parametros: {total_params:,}")
    print(f"[MODEL] Memoria (FP32): {model_memory:.2f} GB")
    print(f"[MODEL] Memoria (FP16): {model_memory/2:.2f} GB (mixed precision)")
    print()
    
    # Forward pass
    forward_memory = (batch_size * seq_len * d_model * 4) / 1e9
    print(f"[FORWARD] Batch {batch_size} x Seq {seq_len}")
    print(f"[FORWARD] Memoria: {forward_memory:.2f} GB")
    print()
    
    # Total durante treino
    total_training = model_memory + (model_memory * 2) + forward_memory  # model + grad + forward
    print(f"[TOTAL] Estimado durante treino: {total_training:.2f} GB")
    print()
    
    # Recomendacoes
    if total_training <= 8:
        print("[OK] Fits em GPU de 12GB facilmente!")
    elif total_training <= 12:
        print("[OK] Fits em GPU de 12GB")
    else:
        print("[WARNING] Pode precisar de ajustes")


def test_forward_pass():
    """Testa forward pass na GPU"""
    
    print("=" * 70)
    print("[TEST] Nortlin Sonnet - Forward Pass Test")
    print("=" * 70)
    print()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"[DEVICE] {device}")
    print()
    
    try:
        print("[TEST] Criando dummy model...")
        
        import config
        from model import create_model_gpu
        model = create_model_gpu(
            vocab_size=config.VOCAB_SIZE,
            d_model=config.D_MODEL,
            num_heads=config.NUM_HEADS,
            hidden_dim=config.HIDDEN_DIM,
            num_layers=config.NUM_LAYERS,
            device="cuda"
        )
        
        print(f"[OK] Modelo criado: {model.num_params:,} params")
        
        # Test forward
        print("[TEST] Forward pass...")
        batch_size = 4
        seq_len = 512
        x = torch.randint(0, 256, (batch_size, seq_len), device=device)
        
        with torch.no_grad():
            output = model(x)
        
        print(f"[OK] Output shape: {output.shape}")
        print("[OK] GPU funcionando perfeitamente!")
        
    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()


def main():
    
    # Check GPU
    if not check_gpu():
        print("[WARNING] GPU nao disponivel. Modelo rodara em CPU (muito lento)")
        return
    
    # Estimate memory
    estimate_memory()
    
    # Test GPU
    test_forward_pass()


if __name__ == "__main__":
    main()
