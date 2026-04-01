"""
Script de treinamento otimizado para CPU - reduz batch size dinamicamente
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch

# Reduz batch size significativamente para CPU
import config
config.BATCH_SIZE = 16  # Reduzido de 256
config.NUM_EPOCHS = 10  # Reduzido de 200 para teste

# Agora importa e executa o treinamento
from scripts.training.train import main

if __name__ == "__main__":
    print("[INFO] Treinamento otimizado para CPU")
    print(f"[INFO] Batch size: {config.BATCH_SIZE}")
    print(f"[INFO] Epochs: {config.NUM_EPOCHS}")
    print()
    main()
