"""
Configuracoes do Nort Sonnet 0.5 (by Nortlin)
Arquitetura Qwen2.5-Coder style - Otimizado para RTX 3060 (12GB)
"""

# ============================================================
# ARQUITETURA TRANSFORMER OTIMIZADA PARA GPU
# ============================================================
VOCAB_SIZE = 4096        # Vocabulario maior para melhor compressão de codigo
D_MODEL = 768            # Hidden size (Aumentado para ~100M Params)
NUM_HEADS = 12           # Query heads
NUM_KV_HEADS = 3         # KV heads (GQA ratio 4:1)
HIDDEN_DIM = 3072        # Intermediate size (SwiGLU)
NUM_LAYERS = 12          # Blocos Transformer (Mais profundo)
DROPOUT = 0.0            # Qwen2.5 usa dropout=0
MAX_SEQ_LEN = 2048       # Contexto adequando para GPU 12GB

# ============================================================
# CONFIGURACOES DE TREINAMENTO (Otimizado para GPU)
# ============================================================
BATCH_SIZE = 8           # Menor VRAM requirement já que o modelo cresceu
LEARNING_RATE = 3e-4     # Taxa padrao para modelos ~100M
NUM_EPOCHS = 200         # Epocas para fixar bem o padrao
SEQUENCE_LENGTH = 512    # Tamanho maximo de input durante treino
WARMUP_STEPS = 100       # Warmup rapido
GRADIENT_CLIP = 1.0
GRADIENT_ACCUMULATION_STEPS = 4  # Batch virtual de 32 (8 * 4)

# ============================================================
# OTIMIZACOES PARA GPU / MEMORIA
# ============================================================
USE_MIXED_PRECISION = True  # Usar float16 quando possivel
USE_GRADIENT_CHECKPOINTING = True  # Salva memoria
USE_FLASH_ATTENTION = True  # ATIVADO (Suporte adicionado ao model.py)
COMPILE_MODEL = False  # Pode ativar depois

# ============================================================
# DADOS E CHECKPOINTS
# ============================================================
DATA_PATH = "data/dataset_coding.txt"  # Dataset de CODING
CHECKPOINT_PATH = "checkpoints/model_coding.pt"
CHECKPOINT_DIR = "checkpoints"

# ============================================================
# GERACAO
# ============================================================
MAX_GENERATION_LENGTH = 256  # Gerar muito mais para codigo
TEMPERATURE = 0.6  # Menos aleatorio para codigo preciso
TOP_K = 100  # Mais opcoes
TOP_P = 0.95  # Nucleus sampling
REPETITION_PENALTY = 1.2  # Penaliza repeticoes

# ============================================================
# DISPOSITIVO
# ============================================================
DEVICE = "cuda"  # Usar GPU
USE_DEVICE_OPTIMIZATIONS = True
