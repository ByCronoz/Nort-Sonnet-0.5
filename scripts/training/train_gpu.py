"""
Script de treinamento otimizado para GPU RTX 3060 - 12GB VRAM
Reduz batch size e epochs para treino eficiente
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import os

from tokenizer import SimpleTokenizer
from model import create_model_gpu

# ====== CONFIG OTIMIZADA PARA GPU 12GB ======
BATCH_SIZE = 32
LEARNING_RATE = 0.0002
NUM_EPOCHS = 50
SEQUENCE_LENGTH = 512
WARMUP_STEPS = 500
GRADIENT_CLIP = 1.0
DATA_PATH = "data/dataset_coding.txt"
CHECKPOINT_PATH = "checkpoints/nortlin_gpu.pt"
DEVICE = "cuda"


class TextDataset(Dataset):
    """Dataset otimizado para GPU"""
    
    def __init__(self, text, tokenizer, seq_length=512):
        self.tokens = tokenizer.encode(text)
        self.seq_length = seq_length
        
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


def train_epoch(epoch, model, dataloader, optimizer, criterion, device, num_epochs):
    """Treina uma época"""
    
    model.train()
    total_loss = 0
    num_batches = len(dataloader)
    
    for batch_idx, (x, y) in enumerate(dataloader):
        x = x.to(device)
        y = y.to(device)
        
        optimizer.zero_grad()
        
        logits = model(x)
        loss = criterion(logits.view(-1, model.vocab_size), y.view(-1))
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        optimizer.step()
        
        total_loss += loss.item()
        
        # Print progress
        if (batch_idx + 1) % max(1, num_batches // 5) == 0:
            avg_loss = total_loss / (batch_idx + 1)
            progress = (batch_idx + 1) / num_batches * 100
            print(f"  [EPOCH {epoch}/{num_epochs}] {progress:.0f}% | Loss: {avg_loss:.4f}")
    
    return total_loss / len(dataloader)


def main():
    """Treinamento otimizado para GPU"""
    
    print("=" * 70)
    print("[NORTLIN] Sonnet Coding Edition - GPU Training (RTX 3060 Optimized)")
    print("=" * 70)
    print()
    
    # Device setup
    device = torch.device(DEVICE)
    print(f"[GPU] Device: {device}")
    print(f"[GPU] CUDA Device: {torch.cuda.get_device_name(0)}")
    print(f"[GPU] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()
    
    # Carrega dados
    if not os.path.exists(DATA_PATH):
        print(f"[ERROR] Dataset não encontrado: {DATA_PATH}")
        return
    
    print(f"[DATA] Carregando: {DATA_PATH}")
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        text = f.read()
    
    print(f"[DATA] Tamanho: {len(text):,} caracteres ({len(text)/1024/1024:.2f} MB)")
    print()
    
    # Tokenizer
    tokenizer = SimpleTokenizer()
    print(f"[TOKEN] Construindo vocabulario...")
    tokenizer.build_vocab(text)
    print(f"[TOKEN] Vocab size: {tokenizer.vocab_size}")
    print()
    
    # Dataset e Dataloader
    dataset = TextDataset(text, tokenizer, SEQUENCE_LENGTH)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    print()
    
    # Model
    print(f"[MODEL] Criando modelo...")
    model = create_model_gpu(
        vocab_size=tokenizer.vocab_size,
        d_model=512,
        num_heads=8,
        hidden_dim=2048,
        num_layers=8,
        device=device
    )
    
    print(f"[MODEL] Parametros: {model.num_params:,}")
    print(f"[MODEL] Memória: {model.num_params * 4 / 1e9:.2f} GB (float32)")
    print()
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    
    print(f"[TRAIN] Iniciando treinamento...")
    print(f"[TRAIN] Epochs: {NUM_EPOCHS}")
    print(f"[TRAIN] Batch size: {BATCH_SIZE}")
    print(f"[TRAIN] Learning rate: {LEARNING_RATE}")
    print()
    
    best_loss = float('inf')
    
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_epoch(epoch, model, dataloader, optimizer, criterion, device, NUM_EPOCHS)
        
        print(f"\n[EPOCH] {epoch}/{NUM_EPOCHS} Complete | Loss: {train_loss:.4f}\n")
        
        # Salva se loss melhorar
        if train_loss < best_loss:
            best_loss = train_loss
            os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'loss': train_loss,
            }, CHECKPOINT_PATH)
            print(f"  [SAVE] Checkpoint: {CHECKPOINT_PATH} (Loss: {train_loss:.4f})\n")
    
    print("=" * 70)
    print(f"[DONE] Treinamento concluido!")
    print(f"  - Melhor Loss: {best_loss:.4f}")
    print(f"  - Modelo: {CHECKPOINT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
