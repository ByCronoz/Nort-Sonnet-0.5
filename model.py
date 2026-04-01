"""
Nort Sonnet 0.5 - Coding Edition (by Nortlin)
Arquitetura inspirada no Qwen2.5-Coder:
- GQA (Grouped Query Attention) - 8 Q heads, 2 KV heads
- SwiGLU activation
- RMSNorm
- RoPE com theta=1000000
- KV-Cache para inferencia rapida
- Weight Tying (embedding = lm_head)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class RMSNorm(nn.Module):
    """RMSNorm (epsilon=1e-6 como Qwen2.5)"""
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class RotaryEmbedding(nn.Module):
    """RoPE com theta alto (1M como Qwen2.5-Coder)"""
    
    def __init__(self, head_dim, max_seq_len=4096, theta=1000000.0):
        super().__init__()
        self.head_dim = head_dim
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)
    
    def forward(self, x, offset=0):
        # x: (B, num_heads, T, head_dim)
        seq_len = x.shape[2]
        t = torch.arange(seq_len, device=x.device, dtype=torch.float32) + offset
        freqs = torch.outer(t, self.inv_freq)  # (T, head_dim/2)
        cos = freqs.cos()  # (T, head_dim/2)
        sin = freqs.sin()  # (T, head_dim/2)
        return cos, sin


def apply_rope(x, cos, sin):
    """Aplica RoPE nos tensores Q e K"""
    # x: (B, H, T, D)
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    # cos/sin: (T, half) -> (1, 1, T, half)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class GQAttention(nn.Module):
    """Grouped Query Attention (GQA) - Inspirado no Qwen2.5-Coder
    
    Multiplas query heads compartilham poucas KV heads.
    Ex: 8 Q heads com 2 KV heads = cada KV head serve 4 Q heads.
    Isso economiza ~60% de VRAM no KV-Cache.
    """
    
    def __init__(self, d_model, num_q_heads=8, num_kv_heads=2, dropout=0.0):
        super().__init__()
        assert d_model % num_q_heads == 0
        assert num_q_heads % num_kv_heads == 0
        
        self.d_model = d_model
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_q_heads
        self.num_groups = num_q_heads // num_kv_heads  # 4 Q heads por KV head
        
        # Q tem num_q_heads, mas K e V tem menos (num_kv_heads)
        self.wq = nn.Linear(d_model, num_q_heads * self.head_dim, bias=True)
        self.wk = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=True)
        self.wv = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=True)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        
        self.rope = RotaryEmbedding(self.head_dim)
        self.dropout = dropout
    
    def forward(self, x, pos_offset=0, kv_cache=None):
        B, T, C = x.shape
        
        # Projecoes
        q = self.wq(x).view(B, T, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        
        # RoPE aplicado em Q e K
        cos, sin = self.rope(q, offset=pos_offset)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        
        # KV Cache
        if kv_cache is not None:
            prev_k, prev_v = kv_cache
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)
        new_kv_cache = (k, v)
        
        # Expandir KV heads para match com Q heads (GQA)
        # K: (B, num_kv_heads, S, D) -> (B, num_q_heads, S, D)
        k = k.unsqueeze(2).expand(-1, -1, self.num_groups, -1, -1).reshape(B, self.num_q_heads, -1, self.head_dim)
        v = v.unsqueeze(2).expand(-1, -1, self.num_groups, -1, -1).reshape(B, self.num_q_heads, -1, self.head_dim)
        
        # Flash Attention
        is_causal = (T > 1) and (kv_cache is None)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=is_causal)
        
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(out), new_kv_cache


class SwiGLU(nn.Module):
    """SwiGLU FFN (silu activation como Qwen2.5)"""
    
    def __init__(self, d_model, hidden_dim, dropout=0.0):
        super().__init__()
        self.gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.up = nn.Linear(d_model, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        return self.down(self.dropout(F.silu(self.gate(x)) * self.up(x)))


class NortBlock(nn.Module):
    """Bloco Transformer com GQA + SwiGLU"""
    
    def __init__(self, d_model, num_q_heads, num_kv_heads, hidden_dim, dropout=0.0):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = GQAttention(d_model, num_q_heads, num_kv_heads, dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, hidden_dim, dropout)
        
    def forward(self, x, pos_offset=0, kv_cache=None):
        attn_out, new_kv_cache = self.attn(self.norm1(x), pos_offset, kv_cache)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, new_kv_cache


class NortSonnetCoding(nn.Module):
    """Nort Sonnet 0.5 Coding Edition (by Nortlin)
    
    Arquitetura Qwen2.5-Coder style com GQA.
    ~25-35M parametros dependendo do vocab_size.
    """
    
    def __init__(self, vocab_size, d_model=512, num_q_heads=8, num_kv_heads=2,
                 hidden_dim=2048, num_layers=8, dropout=0.0, max_seq_len=4096):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        self.blocks = nn.ModuleList([
            NortBlock(d_model, num_q_heads, num_kv_heads, hidden_dim, dropout)
            for _ in range(num_layers)
        ])
        
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.embedding.weight = self.lm_head.weight  # Weight Tying
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)
    
    def forward(self, x, pos_offset=0, kv_caches=None):
        B, T = x.shape
        
        x = self.embedding(x)
        
        new_kv_caches = []
        for i, block in enumerate(self.blocks):
            prev_cache = kv_caches[i] if kv_caches is not None else None
            x, cache = block(x, pos_offset, prev_cache)
            new_kv_caches.append(cache)
            
        x = self.norm(x)
        logits = self.lm_head(x)
        
        return logits, new_kv_caches
    
    @property
    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def create_model_gpu(vocab_size, d_model=512, num_heads=8, hidden_dim=2048, 
                      num_layers=8, dropout=0.0, device=None):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # GQA: 8 Q heads, 2 KV heads (ratio 4:1 como Qwen2.5-Coder)
    num_kv_heads = max(2, num_heads // 4)
    model = NortSonnetCoding(vocab_size, d_model, num_heads, num_kv_heads, hidden_dim, num_layers, dropout)
    return model.to(device)


if __name__ == "__main__":
    model = create_model_gpu(2048)
    print(f"[MODEL] Nort Sonnet 0.5 (by Nortlin) - Qwen2.5-Coder style")
    print(f"[PARAMS] {model.num_params:,}")
    print(f"[ARCH] GQA: 8 Q-heads, 2 KV-heads | SwiGLU | RMSNorm | RoPE theta=1M")
