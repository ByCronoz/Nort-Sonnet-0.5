"""
Quick test - Testa modelo em batch (não interativo)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch
import torch.nn.functional as F
import os

from tokenizer import SimpleTokenizer
from model import create_model_gpu


def load_checkpoint(checkpoint_path, device='cuda'):
    """Carrega modelo do checkpoint"""
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Tokenizer
    tokenizer_path = checkpoint_path.replace('.pt', '_tokenizer.json')
    tokenizer = SimpleTokenizer()
    
    if os.path.exists(tokenizer_path):
        tokenizer.load(tokenizer_path)
    
    # Modelo
    model = create_model_gpu(
        vocab_size=tokenizer.vocab_size,
        d_model=512,
        num_heads=8,
        hidden_dim=2048,
        num_layers=8,
        device=device
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, tokenizer, device


@torch.no_grad()
def generate_short(model, tokenizer, prompt, max_tokens=50, device='cuda'):
    """Gera texto curto"""
    
    tokens = tokenizer.encode(prompt)
    if not tokens:
        return prompt
    
    generated = list(tokens)
    
    for _ in range(max_tokens):
        context = generated[-(512 - 1):]
        x = torch.tensor([context], dtype=torch.long, device=device)
        logits = model(x)
        next_logits = logits[0, -1, :] / 0.8
        
        # Top-K + Top-P
        top_k = 30
        top_k_logits, _ = torch.topk(next_logits, top_k)
        indices_to_remove = next_logits < top_k_logits[-1]
        next_logits[indices_to_remove] = float('-inf')
        
        probs = F.softmax(next_logits, dim=-1)
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        
        sorted_indices_to_remove = cumsum > 0.9
        sorted_indices_to_remove[0] = False
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        next_logits[indices_to_remove] = float('-inf')
        
        next_logits[next_logits == float('-inf')] = -1e10
        probs = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1).item()
        
        generated.append(next_token)
    
    return tokenizer.decode(generated)


def main():
    print("\n" + "=" * 70)
    print("🤖 NORTLIN SONNET - QUICK TEST")
    print("=" * 70 + "\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Checkpoint
    checkpoints_dir = Path(__file__).parent.parent.parent / 'checkpoints'
    epoch_files = list(checkpoints_dir.glob('model_coding_epoch*.pt'))
    
    if not epoch_files:
        print("[ERROR] Nenhum checkpoint encontrado")
        return
    
    latest = sorted(epoch_files, key=lambda x: int(x.stem.split('epoch')[-1]))[-1]
    
    print(f"[CHECKPOINT] {latest.name}")
    
    # Load
    model, tokenizer, _ = load_checkpoint(str(latest), device)
    print(f"[MODEL] {model.num_params:,} params | Vocab: {tokenizer.vocab_size}")
    print(f"[DEVICE] {device}\n")
    
    # Test prompts
    test_prompts = [
        "def ",
        "class ",
        "import ",
        "async def ",
        "def fibonacci",
    ]
    
    print("=" * 70)
    print("GENERATION TESTS")
    print("=" * 70 + "\n")
    
    for prompt in test_prompts:
        result = generate_short(model, tokenizer, prompt, max_tokens=40, device=device)
        print(f"PROMPT: {repr(prompt)}")
        print(f"OUTPUT: {repr(result)}\n")
    
    print("=" * 70)
    print("✅ Test complete!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
