# ================================================================================
# SUTRA-X 100M: SOVEREIGN REASONING & PYTHON CODER CONFIGURATION
# Drop-In High-Capacity Configuration for sutra_x/train.py
# ================================================================================
# Founder & Sovereign Authority: Akash Gautam (Akash Ji)
# Architecture: SUTRA-X (Non-Transformer Recurrent Foundation Model)
# Target Scale: ~109.5 Million Parameters (109,469,208 Exact)
# Model Role: Sovereign Edge Reasoning & Python Specialist (Micro-Copilot)
# Hardware Target: Single NVIDIA A100 / L4 / T4 (Google Cloud Vertex AI / Kaggle)
# ================================================================================

import os

# -----------------------------------------------------------------------------
# 1. I/O & Checkpoint Settings
# -----------------------------------------------------------------------------
# Cloud VM (Kaggle / Colab) fallback detection
if os.path.exists('/kaggle/working'):
    out_dir = '/kaggle/working/out_sutra_100m'
elif os.path.exists('/content/drive'):
    out_dir = '/content/drive/MyDrive/sutra_100m_checkpoints'
else:
    out_dir = 'out_sutra_100m'

eval_interval = 250             # Evaluate validation loss every 250 steps
eval_iters = 5                  # 5 batches (~20-40k tokens) for fast validation on T4
log_interval = 25               # Console logging every 25 steps
always_save_checkpoint = True   # Retain best checkpoint based on validation loss
init_from = 'scratch'           # 'scratch' or 'resume'

# -----------------------------------------------------------------------------
# 2. Data & Batching Settings (Optimized for 2.5B - 3B Token Corpus)
# -----------------------------------------------------------------------------
dataset = 'coder_100m'          # Specialized Python Code + Math + Reasoning Corpus
block_size = 512                # 512-token sequence context (Deep recursive horizon)
batch_size = 8                  # Micro-batch per GPU forward pass (VRAM safe: < 4 GB)
gradient_accumulation_steps = 8 # Effective Batch Size = 64 (8 x 8)
                                # Tokens per step = 64 x 512 = 32,768 tokens

# -----------------------------------------------------------------------------
# 3. SUTRA-X 100M Master Metric Architecture (~109.5M Parameters)
# -----------------------------------------------------------------------------
n_layer = 12                    # 12 Deep Cognitive Flow Layers
n_embd = 768                    # 768-dimensional continuous semantic manifold
n_mem_heads = 12                # 12 Block-diagonal memory heads (d_head=64 -> 144x faster S_t GEMMs!)
vocab_size = 50257              # Standard Tiktoken GPT-2 BPE Vocabulary
dropout = 0.0                   # Zero dropout during massive pretraining (standard LLM/SLM practice)
bias = True                     # Learnable bias in projections
use_checkpoint = True           # Per-block activation checkpointing (fits 100M comfortably in T4 16GB VRAM)

# Module 1: Pratibha Liquid Continuous ODE Flow
dt = 0.05
tau_base = 2.5

# Module 2: System-2 Predictive Attractor Loop
k_rec = 3                       # 3 Banach fixed-point contraction cycles per layer
gamma_rec = 0.01

# Module 3: Madhava-Ramanujan O(1) Memory
depth = 2                       # Depth-2 Continued Fraction Padé Resolvent
gamma_mem = 0.95

# Module 4: Navya-Nyaya Epistemic Delimiters & Badha Gate
r_v = 32                        # Rank-32 Avacchedaka delimiter subspace (scaled for d=768)
eta_proj = 0.1

# Module 5: Active Inference Variational Free Energy
beta_kl = 0.1
gamma_nyaya = 0.05

# Module 6: Master Equation 5 Paninian SVD Synaptogenesis
synaptogenesis_interval = 250   # Trigger autonomous surgery check every 250 steps
synap_threshold = 0.25          # Epistemic surprise threshold (D_KL)

# -----------------------------------------------------------------------------
# 4. Optimizer & Cosine Schedule (Chinchilla Optimal for 2.5B Tokens)
# -----------------------------------------------------------------------------
learning_rate = 3.0e-4          # Optimal peak LR for 100M parameter foundation models
min_lr = 3.0e-5                 # Minimum LR at cosine decay tail (10% of peak)
max_iters = 75000               # 75,000 steps x 32,768 tokens/step = ~2.46 Billion Tokens
warmup_iters = 2000             # 2,000 steps smooth linear warmup (~65M tokens)
lr_decay_iters = 75000          # Decay matching full training horizon
decay_lr = True
weight_decay = 0.1              # Standard AdamW 2D matrix weight decay
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0                 # Gradient norm clipping for numerical stability

# -----------------------------------------------------------------------------
# 5. Kaggle Dual-T4 Multi-Session Notes (Curriculum Training)
# -----------------------------------------------------------------------------
# Stage 1 (Fast Pretrain, block_size=256 -> ~2x throughput on Kaggle T4 x2 DDP):
#   torchrun --standalone --nproc_per_node=2 sutra_x/train.py sutra_x/config/train_sutra_100m.py --block_size=256 --batch_size=8 --gradient_accumulation_steps=8
# Stage 2 (Resume at full block_size=512 from read-only /kaggle/input checkpoint):
#   torchrun --standalone --nproc_per_node=2 sutra_x/train.py sutra_x/config/train_sutra_100m.py --init_from=resume --extend_context=True --resume_ckpt=/kaggle/input/<prev-run>/out_sutra_100m/ckpt.pt
