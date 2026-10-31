# SUTRA-X Google Colab GPU Universe v2 Configuration (sutra_x/config/train_universe_v2_colab.py)
# Master Sovereign Knowledge Universe v2 (315,425 tokens)
# Combining General Knowledge, Sovereign Identity & Akash Gautam Literary/Poetic Corpus
# Saves directly to Google Drive to guarantee zero loss of weights!

import os

# Save directly to mounted Google Drive if available, else local folder
drive_path = '/content/drive/MyDrive/sutra_checkpoints'
out_dir = drive_path if os.path.exists('/content/drive') else 'out_universe_v2'

eval_interval = 50              # Evaluate every 50 steps
eval_iters = 10                 # 10 batches for accurate validation loss
log_interval = 10               # Log progress every 10 steps
always_save_checkpoint = True

dataset = 'universe_v2'         # 315,425 tokens of pure Sovereign + Literary Corpus
batch_size = 16                 # Fast throughput on NVIDIA A100 / T4
block_size = 64                 # 64-token continuous cognitive context
gradient_accumulation_steps = 4 # Effective batch size = 64 (16 x 4)

# SUTRA-X Deep Architecture
n_layer = 8                     # 8 deep neuro-symbolic layers
n_embd = 256                    # 256-dimensional semantic manifold
k_rec = 3                       # 3 Banach fixed-point contraction cycles
depth = 2                       # Depth-2 Ramanujan Continued Fraction
r_v = 16                        # Rank-16 Vedic Avacchedaka Subspace

# Optimization (Chinchilla Cosine Schedule)
learning_rate = 4e-4
max_iters = 1800                # ~25-30 mins on A100 GPU
warmup_iters = 50
lr_decay_iters = 1800
min_lr = 4e-5
weight_decay = 0.01

# Epistemic Active Inference & Synaptogenesis
synaptogenesis_interval = 100   # Paninian SVD rank pruning every 100 steps
synap_threshold = 0.15
