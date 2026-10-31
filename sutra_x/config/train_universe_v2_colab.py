# SUTRA-X v2.1 Google Colab Scaled Universe Configuration
# Master Architecture: 10 Layers, 288 Embedding Dimension, 128 Context Window (~22.80M Parameters)
# Trained on Master Universe v2 (315,425 tokens)
# Automatically saves checkpoints directly to Google Drive for zero data loss!

import os

# Save directly to mounted Google Drive if available, else local directory
drive_path = '/content/drive/MyDrive/sutra_checkpoints'
out_dir = drive_path if os.path.exists('/content/drive') else 'out_universe_v2'

# Evaluation & Logging
eval_interval = 50              # Evaluate validation loss every 50 steps
eval_iters = 10                 # 10 batches for accurate validation loss
log_interval = 10               # Log progress every 10 steps
always_save_checkpoint = True

# Data & Context Settings
dataset = 'universe_v2'         # 315,425 tokens of pure Sovereign + Literary Corpus
batch_size = 16                 # Per-forward-pass micro-batch size
block_size = 128                # Double context memory window (128 tokens ~ 100 words)
gradient_accumulation_steps = 4 # Effective batch size = 64 (16 x 4)

# SUTRA-X v2.1 Deep Architecture (~22.80M Parameters)
n_layer = 10                    # 10 Deep Cognitive Layers (Enhanced multi-step reasoning)
n_embd = 288                    # 288-dimensional continuous semantic manifold
k_rec = 4                       # 4 Banach fixed-point contraction cycles per layer
depth = 3                       # Depth-3 Ramanujan Continued Fraction bounded memory
r_v = 16                        # Rank-16 Vedic Avacchedaka delimiter subspace
dropout = 0.0                   # Zero dropout for dense epistemic convergence
bias = True

# Optimization (Chinchilla Cosine Learning Rate Schedule)
learning_rate = 3.5e-4          # Stable learning rate for 10-layer depth
max_iters = 1800                # ~35 minutes on A100 GPU (~4 compute units)
warmup_iters = 50               # Smooth linear warmup
lr_decay_iters = 1800           # Decay matching max iterations
min_lr = 3.5e-5                 # Minimum learning rate (learning_rate / 10)
weight_decay = 0.01

# Epistemic Active Inference & Synaptogenesis
synaptogenesis_interval = 100   # Paninian SVD rank pruning every 100 steps
synap_threshold = 0.15
