"""
Script de treinamento do Nort Sonnet Coding Edition - GPU Optimizado
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler
import os
import json

from tokenizer import SimpleTokenizer
from model import create_model_gpu, NortSonnetCoding
import config


class TextDataset(Dataset):
    """Dataset otimizado para GPU"""
    
    def __init__(self, text, tokenizer, seq_length=512):
        import sys
        self.seq_length = seq_length
        
        # Encoding em chunks para não travar com textos grandes
        chunk_size = 10_000  # 10KB por chunk
        chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
        total_chunks = len(chunks)
        
        all_tokens = []
        bar_len = 30
        for ci, chunk in enumerate(chunks):
            all_tokens.extend(tokenizer.encode(chunk))
            pct = (ci + 1) / total_chunks
            filled = int(bar_len * pct)
            bar = "=" * filled + "-" * (bar_len - filled)
            sys.stdout.write(f"\r  [ENCODE] [{bar}] {pct*100:.0f}% ({ci+1}/{total_chunks} chunks)")
            sys.stdout.flush()
        print()
        
        self.tokens = all_tokens
        
        self.data = []
        for i in range(0, len(self.tokens) - seq_length, seq_length):
            self.data.append({
                'input': self.tokens[i:i + seq_length],
                'target': self.tokens[i + 1:i + seq_length + 1]
            })
        
        print(f"[DS] Dataset: {len(self.data)} sequencias de {seq_length} tokens")

    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        return (
            torch.tensor(item['input'], dtype=torch.long),
            torch.tensor(item['target'], dtype=torch.long)
        )


class WarmupScheduler:
    """Learning rate scheduler com warmup (Cosine Decay)"""
    
    def __init__(self, optimizer, base_lr, warmup_steps, total_steps):
        import math
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.step_num = 0
    
    def step(self):
        import math
        self.step_num += 1
        
        if self.step_num <= self.warmup_steps:
            # Linear warmup
            lr = self.base_lr * (self.step_num / self.warmup_steps)
        else:
            # Cosine decay
            progress = (self.step_num - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            progress = min(1.0, max(0.0, progress))
            lr = self.base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))
            
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr


def train_epoch(epoch, model, dataloader, optimizer, scheduler, scaler, criterion, device, num_epochs):
    """Treina uma epoca com mixed precision e gradient accumulation"""
    import sys
    
    model.train()
    total_loss = 0
    num_batches = len(dataloader)
    accumulation_steps = getattr(config, 'GRADIENT_ACCUMULATION_STEPS', 1)
    
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer.zero_grad()
    
    bar_len = 30
    
    for batch_idx, (x, y) in enumerate(dataloader):
        x = x.to(device)
        y = y.to(device)
        
        device_type = 'cuda' if 'cuda' in str(device) else 'cpu'
        with torch.amp.autocast(device_type=device_type, dtype=torch.float16):
            logits, _ = model(x)
            loss = criterion(logits.view(-1, model.vocab_size), y.view(-1))
            loss = loss / accumulation_steps
        
        scaler.scale(loss).backward()
        
        if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == num_batches:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()
        
        total_loss += loss.item() * accumulation_steps
        
        # Barra de progresso
        pct = (batch_idx + 1) / num_batches
        filled = int(bar_len * pct)
        bar = "=" * filled + "-" * (bar_len - filled)
        avg_loss = total_loss / (batch_idx + 1)
        lr = optimizer.param_groups[0]['lr']
        sys.stdout.write(f"\r  Epoch {epoch}/{num_epochs} [{bar}] {pct*100:.0f}% | Loss: {avg_loss:.4f} | LR: {lr:.6f}")
        sys.stdout.flush()
    
    print()  # Nova linha
    return total_loss / len(dataloader)


def save_checkpoint(model, tokenizer, epoch, loss, checkpoint_path):
    """Salva checkpoint"""
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'loss': loss,
    }, checkpoint_path)
    
    tokenizer.save(checkpoint_path.replace('.pt', '_tokenizer.json'))
    print(f"  [SAVE] Checkpoint: {checkpoint_path} (Loss: {loss:.4f})")


def main():
    """Treinamento principal otimizado para GPU"""
    
    print("=" * 70)
    print("[NORT] Sonnet 0.5 - GPU Training (by Nortlin)")
    print("=" * 70)
    print()
    
    # Device setup
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"[GPU] Device: {device}")
    
    if device.type == 'cuda':
        print(f"[GPU] CUDA Device: {torch.cuda.get_device_name(0)}")
        print(f"[GPU] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    print()
    
    # Carregamento de dados - FOCADO em conversas
    data_dir = "data"
    # Ignorar o dataset_coding.txt (27MB de docs crus que polui o treino)
    skip_files = {"dataset_coding.txt"}
    
    print(f"[DATA] Carregando dados de conversa de: {data_dir}/")
    
    all_text = ""
    files_loaded = 0
    
    if os.path.exists(data_dir):
        # Apenas carrega conversations.txt para ensinar a conversar
        for file in os.listdir(data_dir):
            if file != "conversations.txt":
                print(f"  [-] {file:30} (ignorado - queremos apenas conversas)")
                continue
            
            file_path = os.path.join(data_dir, file)
            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read().strip()
                
                if len(content) < 10: continue
                
                if not content.startswith("<|start|>"):
                    content = f"<|start|>\n{content}\n<|end|>"
                
                all_text += "\n\n" + content
                files_loaded += 1
                print(f"  [+] {file:30} ({len(content):,d} chars)")
                
            except Exception as e:
                print(f"  [!] Erro: {file}: {e}")
    
    # Repetir dados de conversa para reforcar o padrao [USER]/[NORT]
    # Um modelo pequeno precisa ver os padroes muitas vezes (oversampling)
    repeats = 30
    all_text = (all_text + "\n") * repeats
    print(f"\n[OK] Dados: {len(all_text):,d} chars de {files_loaded} fontes (x{repeats} repeticoes)")
    
    if not all_text.strip():
        print("[ERROR] Nenhum dado encontrado na pasta data/!")
        return


    print(f"\n[OK] Memória total: {len(all_text):,d} caracteres de {files_loaded} fontes.")
    print()
    
    # Tokenizer - Agora usa o texto consolidado dinamicamente
    from tokenizer import BPETokenizer
    tokenizer = BPETokenizer(target_vocab_size=config.VOCAB_SIZE)
    print(f"[TOKEN] Construindo vocabulario (BPETokenizer)...")
    tokenizer.build_vocab(all_text)
    print(f"[TOKEN] Vocab size: {tokenizer.vocab_size}")
    print()
    
    # Dataset e Dataloader - Usando all_text consolidado
    dataset = TextDataset(all_text, tokenizer, config.SEQUENCE_LENGTH)
    dataloader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # Important for GPU
        pin_memory=True
    )
    print()
    
    # Model
    print(f"[MODEL] Criando modelo...")
    model = create_model_gpu(
        vocab_size=tokenizer.vocab_size,
        d_model=config.D_MODEL,
        num_heads=config.NUM_HEADS,
        hidden_dim=config.HIDDEN_DIM,
        num_layers=config.NUM_LAYERS,
        device=device
    )
    
    print(f"[MODEL] Parametros: {model.num_params:,}")
    print(f"[MODEL] Memoria: {model.num_params * 4 / 1e9:.2f} GB (float32)")
    print()
    
    # Optimizer e Scheduler
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=0.01)
    # Cosine scheduler properly respecting configured LR
    total_steps = len(dataloader) * config.NUM_EPOCHS
    scheduler = WarmupScheduler(optimizer, config.LEARNING_RATE, config.WARMUP_STEPS, total_steps)
    criterion = nn.CrossEntropyLoss()
    
    # Mixed precision scaler
    scaler = GradScaler()
    
    print(f"[TRAIN] Iniciando treinamento...")
    print(f"[TRAIN] Epochs: {config.NUM_EPOCHS}")
    print(f"[TRAIN] Batch size: {config.BATCH_SIZE}")
    print(f"[TRAIN] Learning rate: {config.LEARNING_RATE}")
    print()
    
    best_loss = float('inf')
    
    for epoch in range(1, config.NUM_EPOCHS + 1):
        train_loss = train_epoch(epoch, model, dataloader, optimizer, scheduler, scaler, criterion, device, config.NUM_EPOCHS)
        
        print(f"\n[EPOCH] {epoch}/{config.NUM_EPOCHS} Complete | Loss: {train_loss:.4f}\n")
        
        if train_loss < best_loss:
            best_loss = train_loss
            save_checkpoint(model, tokenizer, epoch, train_loss, config.CHECKPOINT_PATH)
        
        if epoch % 10 == 0:
            save_checkpoint(model, tokenizer, epoch, train_loss, 
                          config.CHECKPOINT_PATH.replace('.pt', f'_epoch{epoch}.pt'))
    
    print("=" * 70)
    print(f"[DONE] Treinamento concluido!")
    print(f"  - Melhor Loss: {best_loss:.4f}")
    print(f"  - Modelo: {config.CHECKPOINT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
