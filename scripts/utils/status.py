#!/usr/bin/env python3
"""
Nortlin Sonnet - Project Status Report
Mostra status completo do setup GPU
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import os
import json

def get_file_size(path):
    """Retorna tamanho do arquivo em formato legivel"""
    if not path.exists():
        return "❌ NOT FOUND"
    
    size = path.stat().st_size
    if size < 1024:
        return f"{size} B"
    elif size < 1024**2:
        return f"{size/1024:.1f} KB"
    else:
        return f"{size/(1024**2):.1f} MB"

def check_pytorch():
    """Checa PyTorch + CUDA"""
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        version = torch.__version__
        
        if cuda_available:
            device = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            return {
                'status': '✅ OK',
                'version': version,
                'cuda': True,
                'device': device,
                'vram_gb': f"{vram:.1f}"
            }
        else:
            return {
                'status': '⚠️  CPU only',
                'version': version,
                'cuda': False
            }
    except ImportError:
        return {'status': '❌ NOT INSTALLED'}

def print_header(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def main():
    workspace = Path(__file__).parent
    
    print("""
╔════════════════════════════════════════════════════════╗
║                                                        ║
║  🤖 NORTLIN SONNET 0.5 - PROJECT STATUS REPORT       ║
║                                                        ║
║  Coding Edition | GPU Optimized                       ║
║                                                        ║
╚════════════════════════════════════════════════════════╝
    """)
    
    # ========================================
    # 1. Python & PyTorch Status
    # ========================================
    print_header("1. ENVIRONMENT")
    
    print(f"Python:     {sys.version.split()[0]}")
    
    pytorch_info = check_pytorch()
    print(f"PyTorch:    {pytorch_info.get('version', '❌ NOT INSTALLED')}")
    
    if pytorch_info.get('cuda'):
        print(f"GPU:        {pytorch_info['device']}")
        print(f"VRAM:       {pytorch_info['vram_gb']} GB")
        print(f"Status:     ✅ GPU READY")
    else:
        print(f"Status:     {pytorch_info.get('status', '❌ ERROR')}")
    
    # ========================================
    # 2. Core Files
    # ========================================
    print_header("2. CORE FILES STATUS")
    
    core_files = {
        'tokenizer.py': 'Tokenizer',
        'config.py': 'Config (GPU Optimized)',
        'model.py': 'Model (GPU) - RoPE',
        'train.py': 'Training (GPU) - Mixed Precision',
        'generate.py': 'Generation (GPU)',
        'check.py': 'GPU Diagnostics',
        'extract_skills.py': 'Dataset Extraction',
    }
    
    for filename, description in core_files.items():
        path = workspace / filename
        exists = "✅" if path.exists() else "❌"
        size = get_file_size(path) if path.exists() else ""
        print(f"{exists} {filename:25} - {description:30} {size}")
    
    # ========================================
    # 3. Documentation
    # ========================================
    print_header("3. DOCUMENTATION")
    
    docs = {
        'README_GPU_CODING.md': 'Complete GPU Setup Guide',
        'QUICK_START.md': 'Quick Start (5 min)',
        'status.py': 'This report',
    }
    
    for filename, description in docs.items():
        path = workspace / filename
        exists = "✅" if path.exists() else "❌"
        print(f"{exists} {filename:25} - {description}")
    
    # ========================================
    # 4. Data
    # ========================================
    print_header("4. DATASETS")
    
    datasets = {
        'data/dataset.txt': 'Original dataset (CPU)',
        'data/dataset_coding.txt': 'Coding dataset (GPU)',
    }
    
    for filepath, description in datasets.items():
        path = workspace / filepath
        exists = "✅" if path.exists() else "❌"
        size = get_file_size(path) if path.exists() else "(not extracted yet)"
        print(f"{exists} {filepath:30} - {description:20} {size}")
    
    # ========================================
    # 5. Checkpoints
    # ========================================
    print_header("5. TRAINED MODELS")
    
    checkpoints_dir = workspace / "checkpoints"
    
    if checkpoints_dir.exists():
        checkpoints = list(checkpoints_dir.glob("*.pt")) + list(checkpoints_dir.glob("*.pth"))
        
        if checkpoints:
            for checkpoint in checkpoints:
                size = get_file_size(checkpoint)
                print(f"✅ {checkpoint.name:40} {size}")
        else:
            print("❌ No trained models yet")
            print("   (Run: python train_gpu.py)")
    else:
        print("❌ No checkpoints directory")
    
    # ========================================
    # 6. Architecture Comparison
    # ========================================
    print_header("6. MODEL ARCHITECTURE COMPARISON")
    
    archs = {
        'Etapa 1 (CPU)': {
            'params': '284K',
            'd_model': 128,
            'layers': 2,
            'features': 'Simple embedding + FFN',
            'device': 'CPU only'
        },
        'Etapa 2 (CPU)': {
            'params': '2.1M',
            'd_model': 256,
            'layers': 4,
            'features': 'Self-attention + Multi-head',
            'device': 'CPU only'
        },
        'GPU Version': {
            'params': '~10M',
            'd_model': 512,
            'layers': 8,
            'features': 'RoPE + Pre-norm + Compact Attention',
            'device': 'CUDA (12GB RTX 3060)'
        }
    }
    
    for name, info in archs.items():
        print(f"\n  {name}")
        print(f"    Parameters:  {info['params']}")
        print(f"    D_Model:     {info['d_model']}")
        print(f"    Layers:      {info['layers']}")
        print(f"    Features:    {info['features']}")
        print(f"    Device:      {info['device']}")
    
    # ========================================
    # 7. GPU Configuration
    # ========================================
    print_header("7. GPU CONFIGURATION")
    
    try:
        from config_gpu import (
            D_MODEL, NUM_HEADS, HIDDEN_DIM, NUM_LAYERS,
            BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS,
            SEQUENCE_LENGTH, USE_MIXED_PRECISION,
            USE_GRADIENT_CHECKPOINTING
        )
        
        print(f"Model Settings:")
        print(f"  D_Model:                 {D_MODEL}")
        print(f"  Attention Heads:         {NUM_HEADS}")
        print(f"  Hidden Dimension:        {HIDDEN_DIM}")
        print(f"  Num Layers:              {NUM_LAYERS}")
        print(f"  Sequence Length:         {SEQUENCE_LENGTH}")
        
        print(f"\nTraining Settings:")
        print(f"  Batch Size:              {BATCH_SIZE}")
        print(f"  Learning Rate:           {LEARNING_RATE}")
        print(f"  Epochs:                  {NUM_EPOCHS}")
        
        print(f"\nOptimizations:")
        print(f"  Mixed Precision (FP16):  {'✅ YES' if USE_MIXED_PRECISION else '❌ NO'}")
        print(f"  Gradient Checkpointing:  {'✅ YES' if USE_GRADIENT_CHECKPOINTING else '❌ NO'}")
    except ImportError:
        print("❌ config_gpu.py not found")
    
    # ========================================
    # 8. Next Steps
    # ========================================
    print_header("8. NEXT STEPS")
    
    steps = [
        ("1. Verify GPU", "python check_gpu.py"),
        ("2. Extract Dataset", "python extract_skills.py"),
        ("3. Train Model", "python train_gpu.py"),
        ("4. Generate Code", "python generate_gpu.py --interactive"),
        ("5. Use Setup Wizard", "python setup.py"),
    ]
    
    for step_name, command in steps:
        print(f"  {step_name}")
        print(f"    $ {command}\n")
    
    # ========================================
    # Summary
    # ========================================
    print_header("SUMMARY")
    
    status_ok = (
        workspace.exists() and
        (workspace / "model.py").exists() and
        (workspace / "config.py").exists() and
        (workspace / "train.py").exists() and
        pytorch_info.get('cuda', False)
    )
    
    if status_ok:
        print("✅ Project Status: READY FOR TRAINING")
        print("\n   Start with: python setup.py")
        print("   Or directly: python check.py")
    else:
        missing = []
        if not (workspace / "model.py").exists():
            missing.append("model.py")
        if not (workspace / "config.py").exists():
            missing.append("config_gpu.py")
        if not pytorch_info.get('cuda', False):
            missing.append("CUDA support")
        
        print("⚠️  Project Status: INCOMPLETE")
        print(f"\n   Missing: {', '.join(missing)}")
    
    print("\n" + "="*60 + "\n")

if __name__ == "__main__":
    main()
