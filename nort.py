#!/usr/bin/env python3
"""
Nort Sonnet - Central Launcher
Execute qualquer script da raiz

Uso:
    python nort.py check        → Verifica GPU
    python nort.py test         → Testa modelo e tokenizador
    python nort.py setup        → Menu interativo
    python nort.py train        → Treina modelo (apenas codigo)
    python nort.py train_chat   → Treina modelo (apenas conversas)
    python nort.py train_hybrid → Treina modelo (codigo + conversas)
    python nort.py infer        → Inferência interativa
    python nort.py generate     → Gera código (batch)
    python nort.py extract      → Extrai dataset
    python nort.py benchmark    → Benchmark
    python nort.py status       → Status do projeto
    python nort.py summary      → Resumo final e próximos passos
"""

import sys
import subprocess
from pathlib import Path

COMMANDS = {
    'check': 'scripts/utils/check.py',
    'test': 'scripts/utils/test.py',
    'setup': 'scripts/utils/setup.py',
    'train': 'scripts/training/train.py',
    'train_chat': 'scripts/training/train_chat.py',
    'train_hybrid': 'scripts/training/train_hybrid.py',
    'infer': 'scripts/generation/infer.py',
    'generate': 'scripts/generation/generate.py',
    'extract': 'scripts/utils/extract_skills.py',
    'benchmark': 'scripts/training/benchmark.py',
    'status': 'scripts/utils/status.py',
    'summary': 'scripts/utils/summary.py',
}

def main():
    if len(sys.argv) < 2:
        print("\n[NORT] Sonnet - Central Launcher\n")
        print("Comandos disponíveis:")
        for cmd, script in COMMANDS.items():
            print(f"  python nort.py {cmd:12} → {script}")
        sys.exit(1)
    
    command = sys.argv[1].lower()
    
    if command not in COMMANDS:
        print(f"❌ Comando desconhecido: {command}")
        print(f"Comandos válidos: {', '.join(COMMANDS.keys())}")
        sys.exit(1)
    
    script_path = Path(__file__).parent / COMMANDS[command]
    
    if not script_path.exists():
        print(f"❌ Script não encontrado: {script_path}")
        sys.exit(1)
    
    # Executar script com argumentos adicionais
    result = subprocess.run(
        [sys.executable, str(script_path)] + sys.argv[2:],
        cwd=Path(__file__).parent
    )
    sys.exit(result.returncode)

if __name__ == "__main__":
    main()
