# SUTRA-X Google Colab GPU Universe Configuration (sutra_x/config/train_universe_colab.py)
# Optimized for high-throughput training on NVIDIA T4 / V100 / A100 GPU

out_dir = 'out_universe'
eval_interval = 50              # Evaluate every 50 steps
eval_iters = 4                  # 4 batches for fast, smooth validation
log_interval = 10               # Log every 10 steps

dataset = 'universe'            # Uses data/universe (453,791 tokens from sutra_knowledge_universe.txt)
batch_size = 8                  # Lean batch size per forward pass
block_size = 64                 # 64-token continuous cognitive context
gradient_accumulation_steps = 4 # Effective batch size = 32 (8 x 4)

# SUTRA-X Architecture
n_layer = 4                     # 4 deep neuro-symbolic layers
n_embd = 128                    # 128-dimensional continuous semantic manifold
k_rec = 3                       # 3 Banach fixed-point contraction cycles
depth = 2                       # Depth-2 Ramanujan Continued Fraction
r_v = 16                        # Rank-16 Vedic Avacchedaka Subspace

# Optimization (Chinchilla Cosine Schedule)
learning_rate = 6e-4
max_iters = 1000                # 1,000 GPU iterations (~2-3 minutes on T4)
warmup_iters = 50
lr_decay_iters = 1000
min_lr = 6e-5
weight_decay = 0.01

# Epistemic Active Inference & Synaptogenesis
synaptogenesis_interval = 100   # Paninian SVD rank pruning every 100 steps
synap_threshold = 0.15
