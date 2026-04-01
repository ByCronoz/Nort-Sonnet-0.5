"""
Nort Sonnet - Chat Interativo Turbo
Geração ultra-rápida com KV-Cache e Efeito Streaming
"""

import sys
import os
import torch
import torch.nn.functional as F
from pathlib import Path

# Adiciona raiz ao path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tokenizer import BPETokenizer
from model import create_model_gpu


def load_model(checkpoint_path, device='cuda'):
    """Carrega o modelo e o tokenizer"""
    print(f"\n[1/3] [DIR] Carregando checkpoint: {Path(checkpoint_path).name}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Resolver caminho do tokenizer
    tokenizer_path = checkpoint_path.replace('.pt', '_tokenizer.json')
    tokenizer = BPETokenizer()
    
    if os.path.exists(tokenizer_path):
        tokenizer.load(tokenizer_path)
    else:
        # Tenta na pasta master
        tokenizer_path = str(Path(checkpoint_path).parent / "model_coding_tokenizer.json")
        if os.path.exists(tokenizer_path):
            tokenizer.load(tokenizer_path)
        else:
            print(f"[!] Tokenizer não encontrado!")
            return None, None
    
    import config
    
    # Criar modelo dinamicamente lendo as configss
    model = create_model_gpu(
        vocab_size=tokenizer.vocab_size,
        d_model=config.D_MODEL,
        num_heads=config.NUM_HEADS,
        hidden_dim=config.HIDDEN_DIM,
        num_layers=config.NUM_LAYERS,
        device=device
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"[2/3] [MODEL] Modelo preparado ({model.num_params/1e6:.1f}M parâmetros)")
    return model, tokenizer


@torch.no_grad()
def chat_stream(model, tokenizer, prompt, max_new_tokens=256, temperature=0.7, top_p=0.9, device='cuda'):
    """Gera texto usando KV-Cache para velocidade máxima"""
    
    # Prepara prompt
    tokens = tokenizer.encode(prompt)
    x = torch.tensor([tokens], dtype=torch.long, device=device)
    
    # Gera primeiro token (sem cache)
    logits, kv_caches = model(x, pos_offset=0, kv_caches=None)
    
    generated_ids = list(tokens)
    
    for i in range(max_new_tokens):
        # Sampling no ÚLTIMO token
        next_logits = logits[0, -1, :] / temperature
        probs = F.softmax(next_logits, dim=-1)
        
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        sorted_indices_to_remove = cumsum > top_p
        
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        next_logits[indices_to_remove] = float('-inf')
        
        probs = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1).item()
        
        if next_token == tokenizer.reverse_vocab.get('<|end|>', -1):
            break
            
        text_chunk = tokenizer.decode([next_token])
        print(text_chunk, end="", flush=True)
        
        generated_ids.append(next_token)
        
        # Próximo passo com KV-cache (apenas o novo token)
        x_next = torch.tensor([[next_token]], dtype=torch.long, device=device)
        pos_offset = len(generated_ids) - 1
        logits, kv_caches = model(x_next, pos_offset=pos_offset, kv_caches=kv_caches)

    print("\n" + "-" * 70)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("\n" + "="*50)
    print("      NORT SONNET 0.5 - by Nortlin")
    print("="*50)
    
    # Localizar melhor checkpoint
    checkpoint_dir = Path(__file__).parent.parent.parent / 'checkpoints'
    checkpoints = list(checkpoint_dir.glob('*.pt'))
    
    if not checkpoints:
        print("\n[!] Nenhum treinamento encontrado!")
        print("[INFO] Execute: python nort.py train")
        return
        
    latest_cp = max(checkpoints, key=os.path.getmtime)
    
    model, tokenizer = load_model(str(latest_cp), device)
    
    if not model: return

    print("\n[3/3] [OK] Pronto para conversar! (type 'exit' to quit)")
    
    while True:
        try:
            prompt = input("\n[USER]: ").strip()
            if prompt.lower() in ['exit', 'quit', 'q']: break
            if not prompt: continue
            
            # Formato de conversa que combina com o dataset (com o espaco apos o :)
            full_prompt = f"<|start|>\n[USER]: {prompt}\n[NORT]: "
            
            chat_stream(model, tokenizer, full_prompt, device=device)
            
        except KeyboardInterrupt:
            break

    print("\n\n[BYE] Encerrando chat. Ate logo!")


if __name__ == "__main__":
    main()
