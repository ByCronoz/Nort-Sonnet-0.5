# 🧠 Nort Sonnet 0.5

LLM (Large Language Model) treinado do zero com arquitetura moderna inspirada no Qwen2.5-Coder. Código + Conversação em português.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

## 🚀 Features

- **Arquitetura Moderna**: GQA (Grouped Query Attention), SwiGLU, RMSNorm, RoPE
- **~100M Parâmetros**: Modelo eficiente para RTX 3060 (12GB)
- **Tokenizer BPE**: Byte Pair Encoding para melhor compressão
- **KV-Cache**: Inferência rápida com cache de atenção
- **Treinamento Híbrido**: Código + Conversas
- **100% Português**: Treinado para responder em português

**🟢 Etapa 1**: Core funcional (✅ Concluído)
- ✅ Tokenizer char-level
- ✅ Modelo básico com Embedding + FeedForward
- ✅ Loop de treinamento
- ✅ Geração de texto

**🟡 Etapa 2 (Atual)**: Transformer completo (✅ Concluído)
- ✅ Self-Attention com múltiplas cabeças
- ✅ Positional Encoding
- ✅ Residual Connections
- ✅ Layer Normalization
- ✅ Learning Rate Warmup
- ✅ Top-K e Nucleus Sampling
- ✅ Gradient Clipping
- ✅ Label Smoothing

**🔴 Etapa 3 (Próxima)**
- Aumentar dataset significativamente
- Adicionar Byte Pair Encoding (BPE) tokenizer
- Suportar sequências mais longas
- Implementar caching de KV para geração mais rápida

## 📁 Estrutura do Projeto

```
nortlin-sonnet-0.5/
├── data/
│   └── dataset.txt              # Dataset expandido de treinamento
├── checkpoints/
│   ├── model.pt                 # Pesos do modelo melhorado
│   └── model_tokenizer.json     # Vocabulário
├── config.py                    # Configurações (Etapa 2 atualizado)
├── tokenizer.py                 # Tokenizer char-level
├── model.py                     # Arquitetura Transformer completa
├── train.py                     # Script de treinamento melhorado
├── generate.py                  # Script de geração com múltiplos samplings
├── requirements.txt             # Dependências
└── README.md
```

## 🚀 Começando

### 1. Instalar dependências

```bash
pip install -r requirements.txt
```

### 2. Preparar dados

O arquivo `data/dataset.txt` já contém um dataset educacional. Para melhores resultados, adicione mais textos:
- Conversas
- Artigos
- Logs
- Poesia
- Código

**Tamanho recomendado**: 1MB - 100MB para treinos melhores

### 3. Treinar o modelo

```bash
python train.py
```

Isso irá:
- Construir o vocabulário do seu dataset
- Treinar o modelo por N épocas com Warmup Learning Rate
- Salvar checkpoints a cada 10 épocas ou quando melhorar a loss
- Mostrar progresso detalhado de treinamento

### 4. Gerar texto

**Teste rápido com múltiplos prompts:**
```bash
python generate.py
```

**Modo interativo:**
```bash
python generate.py --interactive
```

## 📊 Configurações (Etapa 2)

Edite `config.py` para ajustar:

```python
# Arquitetura Transformer
D_MODEL = 256              # Dimensão do embedding (aumentado)
NUM_HEADS = 8              # Número de cabeças de atenção
HIDDEN_DIM = 512           # Dimensão da camada FeedForward
NUM_LAYERS = 4             # Número de blocos Transformer
DROPOUT = 0.1              # Dropout para regularização

# Treinamento
BATCH_SIZE = 64            # Tamanho do lote (aumentado)
LEARNING_RATE = 0.0005     # Taxa base de aprendizado
NUM_EPOCHS = 100           # Número de épocas
SEQUENCE_LENGTH = 128      # Comprimento das sequências
WARMUP_STEPS = 500         # Steps para warmup

# Geração
MAX_GENERATION_LENGTH = 150 # Comprimento máximo
TEMPERATURE = 0.8          # Criatividade
TOP_K = 50                 # Top-K sampling
TOP_P = 0.9               # Nucleus sampling
```

## 🔄 Fluxo de Dados (Etapa 2)

```
Texto
   ↓
Tokenizer
   ↓
Embedding + Positional Encoding
   ↓
Multihead Self-Attention + Residual
   ↓
Layer Normalization
   ↓
FeedForward + Residual
   ↓
Layer Normalization
   ↓
(Repetir N vezes)
   ↓
Output Layer
   ↓
Loss + Backpropagation
```

## 📝 Novos Recursos da Etapa 2

### Self-Attention
Permite ao modelo entender relações entre todos os tokens na sequência, capturando dependências de longo alcance de forma eficiente.

### Multi-Head Attention
4 ou mais "cabeças" procuram relações diferentes simultaneamente:
- Uma cabeça pode focar em substantivos
- Outra em verbos
- Outra em estrutura sintática
- Etc.

### Positional Encoding
Informa ao modelo a posição de cada token usando senos e cossenos:
```
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

### Residual Connections
Permite treinar modelos muito mais profundos:
```
output = LayerNorm(x + Attention(x))
output = LayerNorm(output + FeedForward(output))
```

### Learning Rate Warmup
A taxa de aprendizado aumenta gradualmente no início do treinamento:
- Evita instabilidade inicial
- Resulta em convergência mais suave
- Essencial para Transformers

### Top-K e Nucleus Sampling
Estratégias sofisticadas de geração:
- **Greedy**: Escolhe sempre o token mais provável (determinístico)
- **Top-K**: Seleciona dos K mais prováveis (balanceado)
- **Nucleus**: Seleciona até probabilidade P (adaptativo)

## 📈 Resultados Esperados

Após treinamento na Etapa 2, você deve observar:

✅ Loss decrescente durante as épocas
✅ Geração de texto mais coerente
✅ Melhor captura de padrões no dataset
✅ Contexto mais utilizado na geração

⚠️ Ainda não espera ChatGPT!
- Dataset ainda só 10-20KB (vs bilhões de tokens para GPT-3)
- Modelo ainda relativamente pequeno (~500K parâmetros)
- Treinamento em CPU é lento
- Contexto limitado a 512 tokens

## 💡 Dicas para Treinar (Etapa 2)

### Hardware
- **GPU (recomendado)**: Treinamento ~50x mais rápido
  ```python
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  ```
- **CPU**: Funciona mas é lento. Use batches menores ou menos épocas.

### Dataset
- Quanto mais dados, melhor
- Mínimo ~1MB para aprender padrões decentes
- Máximo 100MB+ para treinos mais profundos

### Temperatura na Geração
- `0.0` = Determinístico (repetitivo)
- `0.5-0.7` = Balanceado (recomendado)
- `1.0` = Normal
- `1.5+` = Muito criativo (caótico)

### Top-K vs Top-P
- **Top-K=50**: Funciona bem em geral
- **Top-P=0.9**: Mais adaptativo baseado na confiança do modelo
- Combinar ambos: melhor controle

## 🧪 Exemplo de Uso Avançado

```python
import torch
from tokenizer import SimpleTokenizer
from model import create_model
from generate import generate

# Detectar GPU se disponível
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Carregar modelo treinado
model, tokenizer, device = load_model_and_tokenizer('checkpoints/model.pt')

# Gerar com diferentes estratégias
# 1. Determinístico (temperatura 0)
text1 = generate(model, tokenizer, "Transformers", temperature=0, device=device)
print("Determinístico:", text1)

# 2. Criativo (temperatura alta)
text2 = generate(model, tokenizer, "Transformers", temperature=1.5, device=device)
print("Criativo:", text2)

# 3. Top-K sampling
text3 = generate(model, tokenizer, "Transformers", top_k=10, temperature=0.7, device=device)
print("Top-K:", text3)

# 4. Nucleus sampling
text4 = generate(model, tokenizer, "Transformers", top_p=0.95, temperature=0.7, device=device)
print("Nucleus:", text4)
```

## 📚 Conceitos Aprendidos (Etapa 2)

Ao completar a Etapa 2, você entenderá:

✅ Arquitetura completa de Transformers
✅ Self-Attention e Multi-Head Attention
✅ Positional Encoding
✅ Residual Connections e Layer Normalization
✅ Learning Rate Scheduling
✅ Diferentes estratégias de sampling
✅ Otimização com AdamW
✅ Regularização com Dropout e Label Smoothing

## 🎯 Próximas Evoluções (Etapa 3)

Para tornar o Nort Sonnet ainda melhor:

1. **Tokenizer Melhorado**
   - Implementar Byte Pair Encoding (BPE)
   - Reduzir vocabulário eficientemente
   - Melhorar taxa de compressão

2. **Dataset Maior**
   - Incorporar fontes públicas de texto
   - Balancear qualidade vs quantidade
   - Diversificar domínios

3. **Otimizações**
   - Flash Attention para speedup
   - KV caching para geração mais rápida
   - Mixed precision training

4. **Recursos Avançados**
   - Fine-tuning eficiente (LoRA)
   - Quantização de modelo
   - Distributed training

## ⚠️ Limitações Conhecidas

- ❌ Dataset ainda muito pequeno
- ❌ Contexto limitado a 512 tokens
- ❌ Sem suporte a imagens/multimodal
- ❌ Sem system prompts ou alignment
- ⚠️ Qualidade ainda bem abaixo de modelos modernos

**Isso é esperado!** O objetivo é educacional e progressivo.

## 📖 Referências

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Artigo original Transformer
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/) - Explicação visual
- [Transformers from Scratch](https://e2eml.school/transformers.html) - Tutorial
- [PyTorch Documentation](https://pytorch.org/docs/)
- [The State of Sparsity in Deep Neural Networks](https://arxiv.org/abs/1902.09574)

## 🤝 Contribuições

Este é um projeto educacional. Sinta-se livre para:
- Experimentar com diferentes arquiteturas
- Adicionar novos recursos
- Melhorar o treinamento
- Criar variações
- Reportar problemas/bugs

## 📊 Estatísticas do Modelo

```
Etapa 1 (Inicial):
- Parâmetros: ~124K
- Camadas: 2
- Dim: 128
- Loss final: ~2.17

Etapa 2 (Atual):
- Parâmetros: ~2.4M
- Camadas: 4
- Dim: 256
- Heads: 8
- Expectativa Loss: ~1.5-1.8 (melhorado)
```

## 📄 Licença

MIT License - Sinta-se livre para usar em projetos comerciais ou educacionais.

---

**Versão**: 0.5  
**Status**: 🟡 Etapa 2 Completa  
**Data**: Março 2026

Divirta-se explorando o mundo dos Transformers! 🚀
