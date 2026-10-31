# SUTRA-X Google Colab GPU Universe Configuration (sutra_x/config/train_universe_colab.py)
# Pure English Sovereign Knowledge Universe (Zero Tokenizer Fragmentation)
# Optimized for high-throughput training on NVIDIA T4 / V100 / A100 GPU

out_dir = 'out_universe'
eval_interval = 50              # Evaluate every 50 steps
eval_iters = 5                  # 5 batches for fast, smooth validation
log_interval = 10               # Log every 10 steps

dataset = 'universe'            # Pure English Universe (174,113 tokens)
batch_size = 8                  # Per-forward-pass batch size
block_size = 64                 # 64-token continuous cognitive context
gradient_accumulation_steps = 4 # Effective batch size = 32 (8 x 4)

# SUTRA-X Deep Architecture
n_layer = 8                     # 8 deep neuro-symbolic layers (8x thinking brain capacity)
n_embd = 256                    # 256-dimensional continuous semantic manifold
k_rec = 3                       # 3 Banach fixed-point contraction cycles
depth = 2                       # Depth-2 Ramanujan Continued Fraction
r_v = 16                        # Rank-16 Vedic Avacchedaka Subspace

# Optimization (Chinchilla Cosine Schedule)
learning_rate = 5e-4
max_iters = 1500                # 1,500 GPU iterations (~35-40 minutes on T4 GPU)
warmup_iters = 50
lr_decay_iters = 1500
min_lr = 5e-5
weight_decay = 0.01

# Epistemic Active Inference & Synaptogenesis
synaptogenesis_interval = 100   # Paninian SVD rank pruning every 100 steps
synap_threshold = 0.15
