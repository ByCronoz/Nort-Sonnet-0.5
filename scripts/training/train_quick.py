"""
Script de teste de treinamento - apenas 2 épocas com batch_size reduzido
Para validar que o pipeline funciona corretamente
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import os

from tokenizer import SimpleTokenizer
from model import create_model_gpu, NortlinSonnetCoding
import config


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
    """Treina uma epoca com mixed precision"""
    
    model.train()
    total_loss = 0
    num_batches = len(dataloader)
    
    for batch_idx, (x, y) in enumerate(dataloader):
        x = x.to(device)
        y = y.to(device)
        
        optimizer.zero_grad()
        
        logits = model(x)
        loss = criterion(logits.view(-1, model.vocab_size), y.view(-1))
        
        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP)
        optimizer.step()
        
        total_loss += loss.item()
        
        # Print progress
        if (batch_idx + 1) % max(1, num_batches // 5) == 0:
            avg_loss = total_loss / (batch_idx + 1)
            progress = (batch_idx + 1) / num_batches * 100
            lr = optimizer.param_groups[0]['lr']
            print(f"  [EPOCH {epoch}/{num_epochs}] {progress:.0f}% | Loss: {avg_loss:.4f}")
    
    return total_loss / len(dataloader)


def main():
    """Teste rápido de treinamento"""
    
    print("=" * 70)
    print("[NORTLIN] Sonnet Coding Edition - QUICK TRAINING TEST")
    print("=" * 70)
    print()
    
    # Device setup
    device = torch.device("cpu")  # Forcar CPU para teste
    print(f"[GPU] Device: {device}")
    print()
    
    # Carrega dados
    if not os.path.exists(config.DATA_PATH):
        print(f"[ERROR] Dataset nao encontrado: {config.DATA_PATH}")
        return
    
    print(f"[DATA] Carregando: {config.DATA_PATH}")
    with open(config.DATA_PATH, 'r', encoding='utf-8') as f:
        text = f.read()
    
    print(f"[DATA] Tamanho: {len(text):,} caracteres ({len(text)/1024/1024:.2f} MB)")
    print()
    
    # Tokenizer
    tokenizer = SimpleTokenizer()
    print(f"[TOKEN] Construindo vocabulario...")
    tokenizer.build_vocab(text)
    print(f"[TOKEN] Vocab size: {tokenizer.vocab_size}")
    print()
    
    # Dataset e Dataloader - REDUZIDO PARA TESTE
    dataset = TextDataset(text, tokenizer, config.SEQUENCE_LENGTH)
    dataloader = DataLoader(
        dataset,
        batch_size=32,  # REDUZIDO de 256 para teste rápido
        shuffle=True,
        num_workers=0,
        pin_memory=False  # CPU nao precisa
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
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=0.001)  # LR maior para teste
    criterion = nn.CrossEntropyLoss()
    
    print(f"[TRAIN] Teste rápido: 2 épocas com batch_size=32")
    print()
    
    # Apenas 2 épocas para teste
    num_epochs = 2
    for epoch in range(1, num_epochs + 1):
        print(f"\n[EPOCH BEGIN] {epoch}/{num_epochs}")
        train_loss = train_epoch(epoch, model, dataloader, optimizer, criterion, device, num_epochs)
        print(f"[EPOCH DONE] {epoch}/{num_epochs} | Loss: {train_loss:.4f}\n")
    
    print("=" * 70)
    print(f"[SUCCESS] Teste de treinamento completo!")
    print(f"  - Final Loss: {train_loss:.4f}")
    print(f"  - Modelo validado e pronto para treinamento full")
    print("=" * 70)
    print()
    print("[NEXT] Para treinar completo:")
    print("  python nortlin.py train")


if __name__ == "__main__":
    main()
