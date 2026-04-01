"""
Tokenizer BPE (Byte Pair Encoding) para Nort Sonnet 0.5 Coding Edition
Implementação em Python puro para manter o espírito "from scratch" do projeto.
"""

import os
import json
import collections
from typing import List, Dict, Tuple


class BPETokenizer:
    """Tokenizer Byte Pair Encoding especializado em código"""
    
    def __init__(self, target_vocab_size: int = 2048):
        self.vocab_size = target_vocab_size
        self.vocab = {}
        self.reverse_vocab = {}
        self.merges = {}
        self.special_tokens = ["<pad>", "<|start|>", "<|end|>", "<unk>"]
        
    def _get_stats(self, ids: List[int]) -> Dict[Tuple[int, int], int]:
        """Calcula a frequencia de pares adjacentes"""
        counts = collections.defaultdict(int)
        for i in range(len(ids) - 1):
            counts[(ids[i], ids[i+1])] += 1
        return counts

    def _merge(self, ids: List[int], pair: Tuple[int, int], idx: int) -> List[int]:
        """Substitui todas as ocorrencias do par pelo novo ID"""
        new_ids = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
                new_ids.append(idx)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        return new_ids

    def build_vocab(self, text: str, max_sample_bytes: int = 500_000):
        """Treina o BPE numa amostra representativa do texto"""
        import sys
        
        # Amostra o texto se for muito grande (BPE so precisa aprender padroes)
        raw_bytes = text.encode("utf-8")
        if len(raw_bytes) > max_sample_bytes:
            # Pega pedacos do inicio, meio e fim para diversidade
            third = max_sample_bytes // 3
            mid = len(raw_bytes) // 2
            sample = raw_bytes[:third] + raw_bytes[mid:mid+third] + raw_bytes[-third:]
            print(f"[TOKEN] Texto original: {len(raw_bytes)/1e6:.1f}MB -> Amostra BPE: {len(sample)/1e3:.0f}KB")
        else:
            sample = raw_bytes
        
        print(f"[TOKEN] Iniciando treino do BPE (Target: {self.vocab_size} tokens)...")
        
        ids = list(sample)
        
        # Inicializa o vocab com os bytes e special tokens
        self.vocab = {i: bytes([i]) for i in range(256)}
        next_id = 256
        
        for st in self.special_tokens:
            self.vocab[next_id] = st.encode("utf-8")
            next_id += 1
            
        num_merges = self.vocab_size - next_id
        
        # Iteratively merge most frequent pairs
        bar_len = 30
        for i in range(num_merges):
            stats = self._get_stats(ids)
            if not stats:
                break
            
            best_pair = max(stats, key=stats.get)
            idx = next_id + i
            
            ids = self._merge(ids, best_pair, idx)
            self.merges[best_pair] = idx
            self.vocab[idx] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            
            # Barra de progresso
            pct = (i + 1) / num_merges
            filled = int(bar_len * pct)
            bar = "=" * filled + "-" * (bar_len - filled)
            sys.stdout.write(f"\r  [BPE] [{bar}] {pct*100:.1f}% ({i+1}/{num_merges})")
            sys.stdout.flush()

        print()
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}
        print(f"[OK] BPE treinado! Vocab size final: {len(self.vocab)}")


    def encode(self, text: str) -> List[int]:
        """Converte texto em IDs usando as regras de merge aprendidas"""
        tokens = list(text.encode("utf-8"))
        while len(tokens) >= 2:
            stats = self._get_stats(tokens)
            # Procura o melhor par que esta no nosso merges dict
            pair = min(stats.keys(), key=lambda p: self.merges.get(p, float('inf')))
            if pair not in self.merges:
                break
            
            tokens = self._merge(tokens, pair, self.merges[pair])
        return tokens

    def decode(self, ids: List[int]) -> str:
        """Converte IDs de volta para texto"""
        tokens = b"".join([self.vocab.get(i, b"\xef\xbf\xbd") for i in ids])
        return tokens.decode("utf-8", errors="replace")

    def save(self, path: str):
        """Salva merges e vocab"""
        data = {
            "merges": {f"{k[0]},{k[1]}": v for k, v in self.merges.items()},
            "vocab_size": self.vocab_size
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        print(f"[OK] Tokenizer salvo em {path}")

    def load(self, path: str):
        """Carrega regras de merge"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.vocab_size = data["vocab_size"]
        self.merges = {tuple(map(int, k.split(','))): v for k, v in data["merges"].items()}
        
        # Reconstrói vocab a partir dos merges
        self.vocab = {i: bytes([i]) for i in range(256)}
        next_id = 256
        for st in self.special_tokens:
            self.vocab[next_id] = st.encode("utf-8")
            next_id += 1
            
        # Segue a ordem dos merges para reconstruir os IDs maiores
        for pair, idx in sorted(self.merges.items(), key=lambda x: x[1]):
            self.vocab[idx] = self.vocab[pair[0]] + self.vocab[pair[1]]
            
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}
        print(f"[OK] BPE carregado com {len(self.vocab)} tokens")

# Alias para compatibilidade com o script antigo se necessario
SimpleTokenizer = BPETokenizer
