"""
Script para extrair skills e criar dataset de coding especializado
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import os
import json

SKILLS_PATH = r"C:\Users\ByCronoz\.claude\skills"

def get_all_skills_folders(base_path):
    """Lista todos os diretórios de skills disponíveis"""
    if not os.path.exists(base_path):
        return []
    return [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))]

def extract_from_directory(directory, extensions=('.txt', '.md', '.json', '.py', '.js', '.ts', '.rs', '.go', '.sh', '.css', '.html')):
    """Extrai texto de arquivos de forma RECURSIVA em um diretório"""
    texts = []
    if not os.path.exists(directory):
        return []
        
    for root, dirs, files in os.walk(directory):
        for item in files:
            if item == "dataset_coding.txt": continue # Pula o arquivo de saida
            
            item_path = os.path.join(root, item)
            if item.lower().endswith(extensions):
                try:
                    with open(item_path, 'r', encoding='utf-8', errors='ignore') as f:
                        content = f.read().strip()
                        if len(content) > 20:
                            # Adiciona delimitadores se não existirem
                            if not content.startswith("<|start|>"):
                                # Se estiver em subpasta, inclui o nome da subpasta no log
                                rel_path = os.path.relpath(item_path, directory)
                                content = f"<|start|>\n[FILE: {rel_path}]\n{content}\n<|end|>"
                            texts.append(content)
                except:
                    pass
    return texts

def main():
    print("=" * 70)
    print("[EXTRACT] Nort Sonnet Universal Extractor")
    print("=" * 70)
    
    all_blocks = []
    
    # 1. Extrair da pasta DATA (Datasets internos e criados)
    data_dir = "data"
    print(f"\n[DATA] Verificando pasta {data_dir}...")
    data_texts = extract_from_directory(data_dir)
    all_blocks.extend(data_texts)
    
    # 2. Extrair de TODAS AS SKILLS (Conhecimento Total do Usuário)
    folders = get_all_skills_folders(SKILLS_PATH)
    print(f"\n[SKILLS] Verificando {len(folders)} expertises em {SKILLS_PATH}...")
    
    for skill in folders:
        skill_path = os.path.join(SKILLS_PATH, skill)
        # Tenta extrair da skill (limitando para evitar datasets absurdos, ex: 1MB per skill)
        print(f"  [+] {skill}", end="\r")
        skill_texts = extract_from_directory(skill_path)
        
        # Formata os blocos da skill
        for t in skill_texts:
            # Envolve em tag se não estiver
            if not t.startswith("<|start|>"):
                all_blocks.append(f"<|start|>\n[SKILL: {skill}]\n{t}\n<|end|>")
            else:
                all_blocks.append(t)
            
    # 3. Finalizar e Salvar
    combined_text = "\n\n".join(all_blocks)
    combined_text = combined_text.replace("\x00", "").strip()
    
    print("\n" + "=" * 70)
    print(f"[SUMMARY] Super-Dataset Criado!")
    print(f"  - Total de blocos de conhecimento: {len(all_blocks)}")
    print(f"  - Total de caracteres: {len(combined_text):,}")
    print(f"  - Tamanho em MB: {len(combined_text) / (1024*1024):.2f}")
    print("=" * 70)
    
    dataset_path = "data/dataset_coding.txt"
    with open(dataset_path, 'w', encoding='utf-8') as f:
        f.write(combined_text)
    
    print(f"\n[OK] Dataset salvo: {dataset_path}")
    print("[INFO] Agora execute: python nort.py train")

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
