"""
Script de geracao otimizado para GPU
Nortlin Sonnet Coding Edition
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch
import torch.nn.functional as F
import os
from tokenizer import SimpleTokenizer
from model import create_model_gpu
import config


def load_model(checkpoint_path, device='cuda'):
    """Carrega modelo treinado"""
    
    # Carrega tokenizer
    tokenizer_path = checkpoint_path.replace('.pt', '_tokenizer.json')
    if not os.path.exists(tokenizer_path):
        print(f"[ERROR] Tokenizer nao encontrado: {tokenizer_path}")
        return None, None, None
    
    tokenizer = SimpleTokenizer()
    tokenizer.load(tokenizer_path)
    
    # Carrega modelo
    model = create_model_gpu(
        vocab_size=tokenizer.vocab_size,
        d_model=config.D_MODEL,
        num_heads=config.NUM_HEADS,
        hidden_dim=config.HIDDEN_DIM,
        num_layers=config.NUM_LAYERS,
        device=device
    )
    
    if not os.path.exists(checkpoint_path):
        print(f"[ERROR] Modelo nao encontrado: {checkpoint_path}")
        return None, None, None
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"[OK] Modelo carregado")
    print(f"  - Vocab: {tokenizer.vocab_size}")
    print(f"  - Params: {model.num_params:,}")
    print(f"  - Device: {device}")
    
    return model, tokenizer, device


@torch.no_grad()
def generate_batch(model, tokenizer, prompts, max_length=256, temperature=0.6, 
                   device='cuda'):
    """Gera multiplos textos em paralelo (batch)"""
    
    model.eval()
    
    results = []
    
    for prompt in prompts:
        tokens = tokenizer.encode(prompt)
        if not tokens:
            results.append(prompt)
            continue
        
        generated = list(tokens)
        
        for _ in range(max_length):
            # Use GPU memory efficiently
            context = generated[-(config.MAX_SEQ_LEN - 1):]
            x = torch.tensor([context], dtype=torch.long, device=device)
            
            logits = model(x)
            next_logits = logits[0, -1, :] / temperature
            
            # Aplicar top-k
            top_k_logits, top_k_indices = torch.topk(next_logits, config.TOP_K, dim=-1)
            less_than_top_k = next_logits < top_k_logits[-1]
            next_logits[less_than_top_k] = float('-inf')
            
            # Aplicar nucleus
            probs = F.softmax(next_logits, dim=-1)
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumsum = torch.cumsum(sorted_probs, dim=-1)
            sorted_indices_to_remove = cumsum > config.TOP_P
            sorted_indices_to_remove[0] = False
            indices_to_remove = sorted_indices[sorted_indices_to_remove]
            next_logits[indices_to_remove] = float('-inf')
            
            # Sample
            next_logits[next_logits == float('-inf')] = -1e10
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, 1).item()
            generated.append(next_token)
        
        results.append(tokenizer.decode(generated))
    
    return results


def interactive_mode():
    """Modo interativo para geração"""
    
    print("\n" + "=" * 70)
    print("[INTERACTIVE] Nortlin Sonnet Coding Edition")
    print("=" * 70)
    print("Commands: 'exit', 'help', 'config'")
    print()
    
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    model, tokenizer, _ = load_model(config.CHECKPOINT_PATH, device)
    
    if model is None:
        print("[ERROR] Nao foi possivel carregar o modelo")
        print("[TIP] Primeiro execute: python train_gpu.py")
        return
    
    print("\n[READY] Modelo pronto para geracao\n")
    
    while True:
        prompt = input("[INPUT] Prompt: ").strip()
        
        if prompt.lower() == 'exit':
            print("[BYE] Ate logo!")
            break
        
        if prompt.lower() == 'help':
            print("[HELP] Digite um prompt e o modelo vai gerar codigo/texto")
            print("[HELP] Use 'exit' para sair")
            continue
        
        if prompt.lower() == 'config':
            print(f"[CONFIG]")
            print(f"  - Temp: {config.TEMPERATURE}")
            print(f"  - Top-K: {config.TOP_K}")
            print(f"  - Top-P: {config.TOP_P}")
            print(f"  - Max: {config.MAX_GENERATION_LENGTH}")
            continue
        
        if not prompt:
            continue
        
        print(f"\n[GENERATING] Aguarde...")
        
        result = generate_batch(
            model, tokenizer, [prompt],
            max_length=config.MAX_GENERATION_LENGTH,
            temperature=config.TEMPERATURE,
            device=device
        )[0]
        
        print(f"\n[OUTPUT]\n{result}\n")


def test_mode():
    """Modo teste com prompts de coding"""
    
    print("=" * 70)
    print("[TEST] Nortlin Sonnet Coding Test Generation")
    print("=" * 70)
    print()
    
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    model, tokenizer, _ = load_model(config.CHECKPOINT_PATH, device)
    
    if model is None:
        print("[ERROR] Modelo nao encontrado")
        print("[TIP] Execute primeiro: python train_gpu.py")
        return
    
    prompts = [
        "def factorial",
        "function sum",
        "class Node",
        "async def fetch",
        "const filter",
    ]
    
    print("[RUNNING] Gerando para multiplos prompts...\n")
    
    results = generate_batch(
        model, tokenizer, prompts,
        max_length=config.MAX_GENERATION_LENGTH,
        temperature=config.TEMPERATURE,
        device=device
    )
    
    for prompt, result in zip(prompts, results):
        print(f"[PROMPT] {prompt}")
        print(f"[RESULT] {result}\n")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        interactive_mode()
    else:
        test_mode()
