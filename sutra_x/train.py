"""
================================================================================
SUTRA-X v2.0: CANONICAL PYTORCH TRAINING ENGINE (sutra_x/train.py)
Direct Sovereign Evolution of Karpathy's nanoGPT train.py
================================================================================
Founder & Sovereign Authority: Akash Gautam (Akash Ji)
Lead AI Researcher: Antigravity (Advanced Agentic Systems)

Features:
  - 100% Karpathy nanoGPT Parity:
      * np.memmap ultra-fast streaming data loader (0 KB RAM leak)
      * Chinchilla Cosine Learning Rate Schedule with Linear Warmup
      * 2D Weight-Decayed vs 1D No-Decayed AdamW Parameter Partitioning
      * Gradient Accumulation & Adaptive Gradient Clipping
      * Checkpointing with loss tracking and best validation retention
  - SUTRA-X Sovereign Research Extensions:
      * Master Equation 3 Variational Free Energy Minimization (CE + D_KL + Badha)
      * Master Equation 5 Paninian SVD Synaptogenesis Autonomous Surgery Loop
      * Axiomatic Bank (C_Sigma, Pi_v) State Checkpointing
      * Auto-Dataset Preparation from data/sutra_master_corpus.txt
================================================================================
"""

import os
import sys
import time
import math
import pickle
from contextlib import nullcontext

# Windows UTF-8 console support
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

# Ensure root directory is in sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from sutra_x.model import SutraConfig, SutraModel


# -----------------------------------------------------------------------------
# 1. Default Configuration (Designed for SUTRA-X Master Dialogue Convergence)
# -----------------------------------------------------------------------------

# I/O Settings
out_dir = 'out_sutra'
eval_interval = 25              # Frequency of validation evaluation
log_interval = 10               # Frequency of console logging
eval_iters = 5                  # Batches used to estimate validation loss (~10s)
always_save_checkpoint = True   # Always save best checkpoint
init_from = 'scratch'           # 'scratch' or 'resume'

# Data Settings (Memory-Optimized Uniformity)
dataset = 'universe_v2'
batch_size = 4                  # Micro-batch size per optimization step (VRAM safe)
block_size = 64                 # Context sequence length (64 tokens)
gradient_accumulation_steps = 16 # Accumulate gradients over micro-steps (effective batch = 64)

# SUTRA-X Architecture Hyperparameters (v2.1 Scaled Brain ~22.80M params)
n_layer = 10                    # Number of cognitive layers (10 deep layers)
n_embd = 288                    # Semantic coordinate dimension (288-dim)
k_rec = 3                       # System-2 recursive Banach contraction cycles
depth = 2                       # Ramanujan Continued-Fraction depth
r_v = 16                        # Navya-Nyaya Avacchedaka delimiter rank
dropout = 0.0                   # Regularization dropout probability
bias = True                     # Learnable bias in projections

# AdamW Optimizer Settings (Chinchilla Cosine Schedule)
learning_rate = 3.5e-4          # Max learning rate for 10-layer depth
max_iters = 1800                # Total training iterations
weight_decay = 0.01             # Weight decay for 2D matrix weights
beta1 = 0.9                     # AdamW beta 1
beta2 = 0.95                    # AdamW beta 2
grad_clip = 1.0                 # Gradient norm clipping threshold

# Learning Rate Decay Settings (Chinchilla Cosine with Warmup)
decay_lr = True
warmup_iters = 50               # Linear warmup steps
lr_decay_iters = 1800           # Should be roughly equal to max_iters
min_lr = 3.5e-5                 # Minimum learning rate (learning_rate / 10)

# SUTRA-X Epistemic & Synaptogenesis Settings
synaptogenesis_interval = 50    # Interval to check and trigger Paninian SVD surgery
synap_threshold = 0.20          # Epistemic surprise threshold (D_KL)

# Hardware & System Detection
device = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float32'
compile_model = False           # torch.compile (requires PyTorch 2.0+ on Linux/CUDA)

# -----------------------------------------------------------------------------
# Dynamic Configurator Overrides (nanoGPT Parity)
# -----------------------------------------------------------------------------
config_keys = [k for k, v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
configurator_path = os.path.join(os.path.dirname(__file__), 'configurator.py')
if os.path.exists(configurator_path) and len(sys.argv) > 1:
    exec(open(configurator_path, encoding='utf-8').read())
config = {k: globals()[k] for k in config_keys}


# -----------------------------------------------------------------------------
# 2. Automated Dataset Preparation (Zero Manual Setup)
# -----------------------------------------------------------------------------

def prepare_dataset_if_needed(data_dir: str, dataset_name: str = 'sutra'):
    """Encodes raw corpus text into memmapped uint16 binary tokens if not present."""
    train_bin = os.path.join(data_dir, 'train.bin')
    val_bin = os.path.join(data_dir, 'val.bin')
    meta_pkl = os.path.join(data_dir, 'meta.pkl')

    if os.path.exists(train_bin) and os.path.exists(val_bin):
        return

    os.makedirs(data_dir, exist_ok=True)
    if dataset_name == 'universe_v2':
        raw_corpus_path = os.path.join(ROOT_DIR, 'data', 'sutra_knowledge_universe_v2.txt')
    elif dataset_name == 'universe':
        raw_corpus_path = os.path.join(ROOT_DIR, 'data', 'sutra_knowledge_universe.txt')
    else:
        raw_corpus_path = os.path.join(ROOT_DIR, 'data', 'sutra_master_corpus.txt')
        if not os.path.exists(raw_corpus_path):
            raw_corpus_path = os.path.join(ROOT_DIR, 'data', 'sutra_knowledge_universe.txt')

    print(f"[DATA PREPARATION] Tokenizing master corpus from {raw_corpus_path}...")
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")

    with open(raw_corpus_path, 'r', encoding='utf-8') as f:
        raw_text = f.read()

    tokens = enc.encode_ordinary(raw_text)
    n_tokens = len(tokens)
    split_idx = int(n_tokens * 0.9)

    train_tokens = np.array(tokens[:split_idx], dtype=np.uint16)
    val_tokens = np.array(tokens[split_idx:], dtype=np.uint16)

    train_tokens.tofile(train_bin)
    val_tokens.tofile(val_bin)

    meta = {'vocab_size': 50257}
    with open(meta_pkl, 'wb') as f:
        pickle.dump(meta, f)

    print(f"[DATA PREPARATION COMPLETE] Train tokens: {len(train_tokens):,}, Val tokens: {len(val_tokens):,}")


# -----------------------------------------------------------------------------
# 3. Environment & Memory-Mapped Data Loader
# -----------------------------------------------------------------------------

# Multi-GPU DDP Detection
ddp = int(os.environ.get('RANK', -1)) != -1
if ddp:
    init_process_group(backend='nccl')
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = (ddp_rank == 0)
    seed_offset = ddp_rank
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    master_process = True
    seed_offset = 0
    ddp_world_size = 1

if master_process:
    os.makedirs(out_dir, exist_ok=True)

torch.manual_seed(1337 + seed_offset)
device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# Prepare Dataset
data_dir = os.path.join(ROOT_DIR, 'data', dataset)
prepare_dataset_if_needed(data_dir, dataset)

def get_batch(split: str):
    """Loads a random causal batch via memory-mapped disk streaming."""
    filename = 'train.bin' if split == 'train' else 'val.bin'
    data = np.memmap(os.path.join(data_dir, filename), dtype=np.uint16, mode='r')
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    if device_type == 'cuda':
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


# -----------------------------------------------------------------------------
# 4. Model Instantiation & Checkpoint Restoration
# -----------------------------------------------------------------------------

iter_num = 0
best_val_loss = 1e9

model_args = dict(
    n_layer=n_layer,
    n_embd=n_embd,
    vocab_size=50257,
    block_size=block_size,
    dropout=dropout,
    bias=bias,
    k_rec=k_rec,
    depth=depth,
    r_v=r_v
)

if init_from == 'scratch':
    if master_process:
        print("[SUTRA-X ENGINE] Instantiating brand new model from scratch...")
    sutra_conf = SutraConfig(**model_args)
    model = SutraModel(sutra_conf)
elif init_from == 'resume':
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    if master_process:
        print(f"[SUTRA-X ENGINE] Resuming sovereign training from {ckpt_path}...")
    checkpoint = torch.load(ckpt_path, map_location=device)
    checkpoint_model_args = checkpoint['model_args']
    for k in model_args.keys():
        if k in checkpoint_model_args:
            model_args[k] = checkpoint_model_args[k]
    sutra_conf = SutraConfig(**model_args)
    model = SutraModel(sutra_conf)
    state_dict = checkpoint['model']
    # Strip any potential unwanted prefixes
    unwanted_prefix = '_orig_mod.'
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    if 'Pi_v' in checkpoint:
        model.Pi_v.copy_(checkpoint['Pi_v'])
    if 'C_Sigma' in checkpoint:
        model.C_Sigma.copy_(checkpoint['C_Sigma'])
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']

model.to(device)

if master_process:
    total_params = model.get_num_params()
    print(f"[SUTRA-X ENGINE] Architecture verified. Total parameters: {total_params:,}")

# Optimizer Setup (Karpathy 2D Matrix Weight Decay vs 1D No-Decay)
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
if init_from == 'resume' and 'optimizer' in checkpoint:
    optimizer.load_state_dict(checkpoint['optimizer'])
checkpoint = None  # Free RAM

if hasattr(torch.amp, 'GradScaler'):
    scaler = torch.amp.GradScaler(device_type, enabled=(dtype == 'float16' and device_type == 'cuda'))
else:
    scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16' and device_type == 'cuda'))

# Wrap DDP container if distributed
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])


# -----------------------------------------------------------------------------
# 5. Validation Loss Evaluation Loop
# -----------------------------------------------------------------------------

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# -----------------------------------------------------------------------------
# 6. Chinchilla Cosine Learning Rate Schedule with Warmup
# -----------------------------------------------------------------------------

def get_lr(it: int) -> float:
    # 1. Linear warmup
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    # 2. Clamped minimum learning rate post-decay
    if it > lr_decay_iters:
        return min_lr
    # 3. Half-cosine decay
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


# -----------------------------------------------------------------------------
# 7. SUTRA-X Sovereign Master Training Loop
# -----------------------------------------------------------------------------

if master_process:
    print("=" * 80)
    print("STARTING SUTRA-X v2.0 SOVEREIGN COGNITIVE TRAINING")
    print(f"Device: {device} | DType: {dtype} | Context Block Size: {block_size}")
    print(f"Batch Size: {batch_size} | Total Iterations: {max_iters}")
    print("Zero Transformer Pollution | Pure Indian-Mathematical Bedrock")
    print("=" * 80)

X, Y = get_batch('train')
t0 = time.time()
raw_model = model.module if ddp else model

while True:
    # 1. Update learning rate per cosine schedule
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # 2. Periodic Validation & Checkpointing
    if iter_num % eval_interval == 0 and master_process:
        eval_t0 = time.time()
        losses = estimate_loss()
        eval_dt = time.time() - eval_t0
        print(f"\n---> [EVAL STEP {iter_num:4d}] Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f} (Eval time: {eval_dt*1000:.0f}ms)")

        # Save checkpoint if validation loss improves or forced
        if losses['val'] < best_val_loss or always_save_checkpoint:
            best_val_loss = min(best_val_loss, losses['val'])
            if iter_num > 0:
                ckpt_save_path = os.path.join(out_dir, 'ckpt.pt')
                checkpoint_dict = {
                    'model': raw_model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'model_args': model_args,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                    'Pi_v': raw_model.Pi_v,
                    'C_Sigma': raw_model.C_Sigma,
                }
                print(f"     [CHECKPOINT] Saving sovereign checkpoint to {ckpt_save_path} (Best Val Loss: {best_val_loss:.4f})")
                torch.save(checkpoint_dict, ckpt_save_path)

    # 3. Master Equation 5: Autonomous Paninian Synaptogenesis Trigger
    if iter_num > 0 and iter_num % synaptogenesis_interval == 0 and master_process:
        synap_report = raw_model.trigger_synaptogenesis(threshold=synap_threshold)
        if synap_report.get('triggered', False):
            print(f"     [SYNAPTOGENESIS TRIGGERED] Epistemic Surprise D_KL = {synap_report['surprise']:.4f}")
            print(f"     Distilled Singular Value: {synap_report['singular_value']:.4f} | Rewire Norm: {synap_report['rewire_norm']:.6f}")

    # 4. Gradient Accumulation Forward-Backward Step
    for micro_step in range(gradient_accumulation_steps):
        with ctx:
            logits, loss = model(X, Y)
            if gradient_accumulation_steps > 1:
                loss = loss / gradient_accumulation_steps

        X, Y = get_batch('train')  # Prefetch next batch asynchronously
        scaler.scale(loss).backward()

    # 5. Gradient Clipping & Optimizer Update
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    # 6. Timing & Live Logging
    t1 = time.time()
    dt = t1 - t0
    t0 = t1

    if iter_num % log_interval == 0 and master_process:
        loss_val = loss.item() * gradient_accumulation_steps
        surprise_val = getattr(raw_model, 'last_surprise', 0.0)
        grad_norm_val = grad_norm.item() if grad_clip != 0.0 else 0.0
        print(f"step {iter_num:4d} | Free Energy: {loss_val:.4f} | Surprise D_KL: {surprise_val:.4f} | Grad: {grad_norm_val:.3f} | LR: {lr:.2e} | {dt*1000:.1f}ms")

    iter_num += 1

    # Termination Condition
    if iter_num > max_iters:
        break

if ddp:
    destroy_process_group()

if master_process:
    print("\n" + "=" * 80)
    print("SUTRA-X v2.0 TRAINING COMPLETE! ALL CHECKPOINTS PRESERVED.")
    print("=" * 80)

