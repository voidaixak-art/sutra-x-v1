# SUTRA-X Fast CPU Configuration Preset (sutra_x/config/train_sutra_fast.py)
# Optimized for fast interactive execution on consumer CPU

out_dir = 'out_sutra_fast'
eval_interval = 10              # Evaluate every 10 steps
eval_iters = 2                  # 2 batches for quick eval
log_interval = 1

dataset = 'sutra'
batch_size = 2                  # Lean batch size for CPU
block_size = 32                 # 32 tokens context for 2x faster execution
gradient_accumulation_steps = 2 # Effective batch size = 4

# SUTRA-X Architecture
n_layer = 2                     # 2 layers for rapid iterations
n_embd = 128
k_rec = 2                       # 2 Banach contraction cycles
depth = 2                       # Depth-2 Continued Fraction
r_v = 16

# Optimization
learning_rate = 5e-4
max_iters = 100                 # 100 iterations
warmup_iters = 10
lr_decay_iters = 100
min_lr = 5e-5
weight_decay = 0.01

synaptogenesis_interval = 25
synap_threshold = 0.15

