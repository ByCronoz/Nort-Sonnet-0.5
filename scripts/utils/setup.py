#!/usr/bin/env python3
"""
Nortlin Sonnet 0.5 - GPU Setup Assistant
Setup completo para treinar LLM specializado em CODING na GPU
"""

import os
import sys
from pathlib import Path

# Add root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import subprocess

class SetupWizard:
    def __init__(self):
        self.workspace = Path(__file__).parent.parent.parent  # Go to root
        self.data_dir = self.workspace / "data"
        self.checkpoints_dir = self.workspace / "checkpoints"
        
    def print_banner(self):
        print("""
╔════════════════════════════════════════════════════════╗
║                                                        ║
║     🤖 NORTLIN SONNET 0.5 - GPU SETUP WIZARD          ║
║                                                        ║
║     Coding Edition | RTX 3060 Optimized               ║
║                                                        ║
╚════════════════════════════════════════════════════════╝
        """)
    
    def print_menu(self):
        print("""
┌─────────────────────────────────────────────────────┐
│  O QUE VOCÊ QUER FAZER?                             │
├─────────────────────────────────────────────────────┤
│                                                     │
│  1. 🔍 Verificar GPU (check.py)                    │
│  2. 📚 Extrair Dataset Coding (extract_skills.py)  │
│  3. 🚀 Treinar Modelo (train.py)                   │
│  4. 💬 Gerar Texto/Código (generate.py)            │
│  5. ⚙️  Setup Completo (1→2→3)                     │
│  6. 📖 Ver README                                   │
│  0. ❌ Sair                                         │
│                                                     │
└─────────────────────────────────────────────────────┘
        """)
    
    def check_gpu(self):
        print("\n[1] Verificando GPU...")
        try:
            result = subprocess.run(
                [sys.executable, "check.py"],
                cwd=self.workspace,
                capture_output=False
            )
            return result.returncode == 0
        except Exception as e:
            print(f"❌ Erro: {e}")
            return False
    
    def extract_dataset(self):
        print("\n[2] Extraindo dataset de CODING...")
        try:
            result = subprocess.run(
                [sys.executable, "extract_skills.py"],
                cwd=self.workspace,
                capture_output=False
            )
            if result.returncode == 0:
                print("\n✅ Dataset extraido com sucesso!")
                if (self.data_dir / "dataset_coding.txt").exists():
                    size = (self.data_dir / "dataset_coding.txt").stat().st_size
                    print(f"   📁 Tamanho: {size:,} bytes ({size/1024:.1f} KB)")
            return result.returncode == 0
        except Exception as e:
            print(f"❌ Erro: {e}")
            return False
    
    def train_model(self):
        print("\n[3] Iniciando treino na GPU...")
        print("""
ATENÇÃO: Este processo pode demorar várias horas!

Configuracoes:
  • Epochs: 200
  • Batch Size: 256
  • Sequence Length: 512
  • Mixed Precision: SIM
  • Gradient Checkpointing: SIM
  
Pressione CTRL+C para parar em qualquer momento

        """)
        input("Pressione ENTER para começar...")
        
        try:
            result = subprocess.run(
                [sys.executable, "train.py"],
                cwd=self.workspace
            )
            return result.returncode == 0
        except KeyboardInterrupt:
            print("\n⚠️  Treino interrompido pelo usuario")
            return False
        except Exception as e:
            print(f"❌ Erro: {e}")
            return False
    
    def generate_text(self):
        print("\n[4] Modo de Geração (Interativo)...")
        print("""
Digite seus prompts de CODING:
  • def factorial
  • async function fetch
  • class UserManager
  • for i in range
  
Digite 'sair' para voltar ao menu
        """)
        
        try:
            result = subprocess.run(
                [sys.executable, "generate.py", "--interactive"],
                cwd=self.workspace
            )
            return result.returncode == 0
        except Exception as e:
            print(f"❌ Erro: {e}")
            return False
    
    def full_setup(self):
        print("\n[5] SETUP COMPLETO")
        print("Executando: GPU Check → Dataset Extraction → Training")
        print("=" * 50)
        
        # Step 1: Check GPU
        if not self.check_gpu():
            print("\n❌ Falha ao verificar GPU. Abortando...")
            return False
        
        input("\nPressione ENTER para continuar com a extração...")
        
        # Step 2: Extract Dataset
        if not self.extract_dataset():
            print("\n❌ Falha ao extrair dataset. Abortando...")
            return False
        
        input("\nPressione ENTER para começar o treino...")
        
        # Step 3: Train
        if not self.train_model():
            print("\n⚠️  Treino concluido ou interrompido")
            return True
        
        return True
    
    def show_readme(self):
        readme_path = self.workspace / "README_GPU_CODING.md"
        if readme_path.exists():
            print("\n" + "="*50)
            with open(readme_path, 'r', encoding='utf-8') as f:
                print(f.read())
            print("="*50 + "\n")
        else:
            print("❌ README_GPU_CODING.md nao encontrado")
    
    def ensure_dirs(self):
        self.data_dir.mkdir(exist_ok=True)
        self.checkpoints_dir.mkdir(exist_ok=True)
    
    def run(self):
        self.ensure_dirs()
        self.print_banner()
        
        while True:
            self.print_menu()
            choice = input("Escolha uma opcao (0-6): ").strip()
            
            if choice == "0":
                print("\n👋 Até logo! Happy coding!\n")
                break
            elif choice == "1":
                self.check_gpu()
            elif choice == "2":
                self.extract_dataset()
            elif choice == "3":
                self.train_model()
            elif choice == "4":
                self.generate_text()
            elif choice == "5":
                self.full_setup()
            elif choice == "6":
                self.show_readme()
            else:
                print("❌ Opcao invalida! Tente novamente")
            
            input("\nPressione ENTER para voltar ao menu...")
            os.system("cls" if os.name == "nt" else "clear")
            self.print_banner()

def main():
    # Set UTF-8 encoding for Windows
    if sys.platform == "win32":
        os.environ["PYTHONIOENCODING"] = "utf-8"
    
    wizard = SetupWizard()
    wizard.run()

if __name__ == "__main__":
    main()
