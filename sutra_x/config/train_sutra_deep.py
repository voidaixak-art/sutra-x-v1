# SUTRA-X Full Deep Configuration Preset (sutra_x/config/train_sutra_deep.py)
# Full 4-layer cognitive stack for high-density knowledge convergence

out_dir = 'out_sutra'
eval_interval = 25
eval_iters = 5
log_interval = 1

dataset = 'sutra'
batch_size = 4
block_size = 64
gradient_accumulation_steps = 1

# SUTRA-X Architecture (Deep Scaled Brain)
n_layer = 8
n_embd = 256
k_rec = 4
depth = 3
r_v = 16

# Optimization
learning_rate = 3e-4
max_iters = 500
warmup_iters = 20
lr_decay_iters = 500
min_lr = 3e-5
weight_decay = 0.01

synaptogenesis_interval = 50
synap_threshold = 0.20

