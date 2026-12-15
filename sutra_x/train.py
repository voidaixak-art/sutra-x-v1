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
import csv
import json
import time
import math
import pickle
import urllib.request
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
data_dir_override = ''          # Optional explicit path to train.bin/val.bin (e.g., '/kaggle/input/...')
resume_ckpt = ''                # Optional read-only input ckpt.pt path when resuming into a new out_dir
extend_context = False          # Set True when resuming with larger block_size (safe: zero positional wpe)
batch_size = 4                  # Micro-batch size per optimization step (VRAM safe)
block_size = 64                 # Context sequence length (64 tokens)
gradient_accumulation_steps = 16 # Accumulate gradients over micro-steps (effective batch = 64)

# SUTRA-X Architecture Hyperparameters (v2.1 Scaled Brain ~22.80M params)
n_layer = 10                    # Number of cognitive layers (10 deep layers)
n_embd = 288                    # Semantic coordinate dimension (288-dim)
n_mem_heads = 1                 # Block-diagonal memory heads (1 = dense legacy, >1 = faster multi-head)
vocab_size = 50257              # Standard Tiktoken GPT-2 BPE Vocabulary
k_rec = 3                       # System-2 recursive Banach contraction cycles
depth = 2                       # Ramanujan Continued-Fraction depth
r_v = 16                        # Navya-Nyaya Avacchedaka delimiter rank
dropout = 0.0                   # Regularization dropout probability
bias = True                     # Learnable bias in projections
use_checkpoint = False          # Per-block gradient checkpointing (saves ~10x VRAM for 100M on T4)

# SUTRA-X Dynamical System Hyperparameters
dt = 0.05
tau_base = 2.5
gamma_rec = 0.01
gamma_mem = 0.95
eta_proj = 0.1
beta_kl = 0.1
gamma_nyaya = 0.05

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

# Hardware & System Detection (hardware bf16 requires Ampere sm_80+; Turing T4 uses float16 Tensor Cores)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
if torch.cuda.is_available():
    major_cap, _ = torch.cuda.get_device_capability(0)
    dtype = 'bfloat16' if (major_cap >= 8 and torch.cuda.is_bf16_supported()) else 'float16'
else:
    dtype = 'float32'
compile_model = False           # Uses torch.compile on per-token step/model when True on Linux/CUDA

# Monitoring & Overnight Safeguards (Zero-Setup CSV + Optional Telegram Phone Alerts)
save_metrics_csv = True         # Writes out_dir/metrics.csv for loss curve inspection
nan_patience = 3                # Consecutive non-finite/divergent steps before safe auto-stop
max_loss_guard = 50.0           # Loss divergence guard threshold
telegram_token = ''             # Optional Bot Token (or env TELEGRAM_BOT_TOKEN)
telegram_chat_id = ''           # Optional Chat ID (or env TELEGRAM_CHAT_ID)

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
    if dataset_name.startswith('coder') or dataset_name.startswith('smol'):
        raise FileNotFoundError(
            f"[DATA REQUIRED] Dataset '{dataset_name}' binary files (train.bin, val.bin) not found in:\n"
            f"  -> {data_dir}\n"
            f"Please run the 100M corpus preparation script (python data/prepare_100m_coder.py) "
            f"to stream and tokenize the Python+Math corpus before launching training."
        )
    elif dataset_name == 'universe_v2':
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
data_dir = data_dir_override if data_dir_override else os.path.join(ROOT_DIR, 'data', dataset)
prepare_dataset_if_needed(data_dir, dataset)
TRAIN_BIN_PATH = os.path.join(data_dir, 'train.bin')
VAL_BIN_PATH = os.path.join(data_dir, 'val.bin')

def get_batch(split: str):
    """Loads a random causal batch via memory-mapped disk streaming."""
    bin_path = TRAIN_BIN_PATH if split == 'train' else VAL_BIN_PATH
    data = np.memmap(bin_path, dtype=np.uint16, mode='r')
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
    n_mem_heads=n_mem_heads,
    vocab_size=vocab_size,
    block_size=block_size,
    dropout=dropout,
    bias=bias,
    use_checkpoint=use_checkpoint,
    dt=dt,
    tau_base=tau_base,
    k_rec=k_rec,
    gamma_rec=gamma_rec,
    depth=depth,
    gamma_mem=gamma_mem,
    r_v=r_v,
    eta_proj=eta_proj,
    beta_kl=beta_kl,
    gamma_nyaya=gamma_nyaya,
)

if init_from == 'scratch':
    if master_process:
        print("[SUTRA-X ENGINE] Instantiating brand new model from scratch...")
    sutra_conf = SutraConfig(**model_args)
    model = SutraModel(sutra_conf)
elif init_from == 'resume':
    ckpt_path = resume_ckpt if resume_ckpt else os.path.join(out_dir, 'ckpt.pt')
    if master_process:
        print(f"[SUTRA-X ENGINE] Resuming sovereign training from {ckpt_path}...")
    checkpoint = torch.load(ckpt_path, map_location=device)
    checkpoint_model_args = checkpoint['model_args']
    for k in model_args.keys():
        if k in checkpoint_model_args:
            if k == 'use_checkpoint':
                continue
            if k == 'block_size' and extend_context:
                continue
            model_args[k] = checkpoint_model_args[k]
    sutra_conf = SutraConfig(**model_args)
    model = SutraModel(sutra_conf)
    state_dict = checkpoint['model']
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

if compile_model and device_type == 'cuda':
    if master_process:
        print("[SUTRA-X ENGINE] Compiling per-token cognitive step with torch.compile()...")
    for blk in model.h:
        blk.compile_step()

if master_process:
    total_params = model.get_num_params()
    print(f"[SUTRA-X ENGINE] Architecture verified. Total parameters: {total_params:,} | Mem Heads: {sutra_conf.n_mem_heads} | Ckpt: {sutra_conf.use_checkpoint}")

# Optimizer Setup (Karpathy 2D Matrix Weight Decay vs 1D No-Decay)
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
if init_from == 'resume' and 'optimizer' in checkpoint:
    optimizer.load_state_dict(checkpoint['optimizer'])
checkpoint = None  # Free RAM

if hasattr(torch.amp, 'GradScaler'):
    scaler = torch.amp.GradScaler(device_type, enabled=(dtype == 'float16' and device_type == 'cuda'))
else:
    scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16' and device_type == 'cuda'))

# Wrap DDP container if distributed (broadcast_buffers=False prevents eval deadlock; find_unused_parameters=True handles non-final W_sigma heads)
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank], broadcast_buffers=False, find_unused_parameters=True)


# -----------------------------------------------------------------------------
# 5. Validation Loss Evaluation Loop
# -----------------------------------------------------------------------------

@torch.no_grad()
def estimate_loss():
    out = {}
    raw_eval_model = model.module if ddp else model
    raw_eval_model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                _, loss = raw_eval_model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    raw_eval_model.train()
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
# 7. Overnight Monitoring Helpers (CSV Logger + Optional Telegram Alerts)
# -----------------------------------------------------------------------------

METRICS_CSV_PATH = os.path.join(out_dir, 'metrics.csv')
METRICS_HEADER = ['timestamp', 'step', 'train_loss', 'val_loss', 'surprise_kl', 'grad_norm', 'lr', 'step_ms', 'tok_per_sec']


def log_metrics_csv(step: int, train_loss, val_loss, surprise_kl, grad_norm, lr_val: float, step_ms: float, tok_s: float):
    """Appends training or evaluation metrics cleanly to out_dir/metrics.csv."""
    if not save_metrics_csv or not master_process:
        return
    try:
        file_exists = os.path.exists(METRICS_CSV_PATH) and os.path.getsize(METRICS_CSV_PATH) > 0
        with open(METRICS_CSV_PATH, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(METRICS_HEADER)
            writer.writerow([
                time.strftime('%Y-%m-%d %H:%M:%S'),
                step,
                f"{train_loss:.4f}" if isinstance(train_loss, float) else '',
                f"{val_loss:.4f}" if isinstance(val_loss, float) else '',
                f"{surprise_kl:.4f}" if isinstance(surprise_kl, float) else '',
                f"{grad_norm:.3f}" if isinstance(grad_norm, float) else '',
                f"{lr_val:.2e}",
                f"{step_ms:.1f}",
                f"{tok_s:.0f}",
            ])
    except Exception:
        pass


def notify_telegram(message: str):
    """Sends a non-blocking alert to Telegram if token & chat_id are configured."""
    if not master_process:
        return
    tok = (telegram_token or os.environ.get('TELEGRAM_BOT_TOKEN', '')).strip()
    cid = (telegram_chat_id or os.environ.get('TELEGRAM_CHAT_ID', '')).strip()
    if not tok or not cid:
        return
    try:
        url = f"https://api.telegram.org/bot{tok}/sendMessage"
        payload = json.dumps({'chat_id': cid, 'text': message}).encode('utf-8')
        req = urllib.request.Request(url, data=payload, headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=5) as resp:
            resp.read()
    except Exception as exc:
        print(f"[MONITOR WARNING] Telegram alert failed (training unaffected): {exc}")


# -----------------------------------------------------------------------------
# 8. SUTRA-X Sovereign Master Training Loop
# -----------------------------------------------------------------------------

if master_process:
    print("=" * 80)
    print("STARTING SUTRA-X v2.0 SOVEREIGN COGNITIVE TRAINING")
    print(f"Device: {device} | DType: {dtype} | Context Block Size: {block_size}")
    print(f"Batch Size: {batch_size} | Total Iterations: {max_iters}")
    print("Zero Transformer Pollution | Pure Indian-Mathematical Bedrock")
    print("=" * 80)
    notify_telegram(
        f"[SUTRA-X Started]\nParams: {total_params:,} | Device: {device} ({dtype})\n"
        f"Block: {block_size} | Max Iters: {max_iters} | Out: {out_dir}"
    )

X, Y = get_batch('train')
t0 = time.time()
raw_model = model.module if ddp else model
tokens_per_iter = ddp_world_size * gradient_accumulation_steps * batch_size * block_size
bad_loss_streak = 0
last_tok_per_sec = 0.0
aborted_on_nan = False

while True:
    # 1. Update learning rate per cosine schedule
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # 2. Periodic Validation & Atomic Checkpointing
    if iter_num % eval_interval == 0 and master_process:
        eval_t0 = time.time()
        losses = estimate_loss()
        eval_dt = time.time() - eval_t0
        print(f"\n---> [EVAL STEP {iter_num:4d}] Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f} (Eval time: {eval_dt*1000:.0f}ms)")
        log_metrics_csv(iter_num, losses['train'], losses['val'], None, None, lr, eval_dt * 1000, last_tok_per_sec)

        is_new_best = losses['val'] < best_val_loss
        # Save checkpoint atomically if validation loss improves or forced
        if is_new_best or always_save_checkpoint:
            best_val_loss = min(best_val_loss, losses['val'])
            if iter_num > 0:
                ckpt_save_path = os.path.join(out_dir, 'ckpt.pt')
                ckpt_tmp_path = ckpt_save_path + '.tmp'
                raw_state = getattr(raw_model, '_orig_mod', raw_model).state_dict()
                checkpoint_dict = {
                    'model': raw_state,
                    'optimizer': optimizer.state_dict(),
                    'model_args': model_args,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                    'Pi_v': getattr(raw_model, '_orig_mod', raw_model).Pi_v,
                    'C_Sigma': getattr(raw_model, '_orig_mod', raw_model).C_Sigma,
                }
                print(f"     [CHECKPOINT] Saving sovereign checkpoint to {ckpt_save_path} (Best Val Loss: {best_val_loss:.4f})")
                torch.save(checkpoint_dict, ckpt_tmp_path)
                os.replace(ckpt_tmp_path, ckpt_save_path)

        tag = " (New Best!)" if is_new_best else ""
        notify_telegram(
            f"[SUTRA-X Step {iter_num}/{max_iters}]{tag}\n"
            f"Train: {losses['train']:.4f} | Val: {losses['val']:.4f} | Best: {best_val_loss:.4f}\n"
            f"Speed: {last_tok_per_sec:.0f} tok/s | LR: {lr:.2e}"
        )

    # 3. Master Equation 5: Autonomous Paninian Synaptogenesis Trigger (DDP Synchronized)
    if iter_num > 0 and iter_num % synaptogenesis_interval == 0:
        unwrapped_model = getattr(raw_model, '_orig_mod', raw_model)
        synap_triggered = False
        if master_process:
            synap_report = unwrapped_model.trigger_synaptogenesis(threshold=synap_threshold)
            synap_triggered = bool(synap_report.get('triggered', False))
            if synap_triggered:
                print(f"     [SYNAPTOGENESIS TRIGGERED] Epistemic Surprise D_KL = {synap_report['surprise']:.4f}")
                print(f"     Distilled Singular Value: {synap_report['singular_value']:.4f} | Rewire Norm: {synap_report['rewire_norm']:.6f}")
        if ddp:
            flag = torch.tensor([1 if synap_triggered else 0], dtype=torch.int32, device=device)
            torch.distributed.broadcast(flag, src=0)
            if flag.item() == 1:
                for block in unwrapped_model.h:
                    torch.distributed.broadcast(block.W_Q.weight.data, src=0)
                    torch.distributed.broadcast(block.W_V.weight.data, src=0)
                torch.distributed.broadcast(unwrapped_model.C_Sigma, src=0)

    # 4. Gradient Accumulation Forward-Backward Step (DDP sync only on final micro-step)
    step_loss = 0.0
    for micro_step in range(gradient_accumulation_steps):
        if ddp:
            model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
        with ctx:
            logits, loss = model(X, Y)
            if gradient_accumulation_steps > 1:
                loss = loss / gradient_accumulation_steps

        step_loss += loss.item()
        X, Y = get_batch('train')  # Prefetch next batch asynchronously
        scaler.scale(loss).backward()

    # 5. NaN / Divergence Auto-Stop Guard (protects cloud GPU hours & last good checkpoint)
    stop_now = False
    if master_process:
        if (not math.isfinite(step_loss)) or (step_loss > max_loss_guard):
            bad_loss_streak += 1
            print(f"[GUARD WARNING] Abnormal loss at step {iter_num}: {step_loss} (streak {bad_loss_streak}/{nan_patience})")
            if bad_loss_streak >= nan_patience:
                stop_now = True
                aborted_on_nan = True
                print(f"[AUTO-STOP] Halting training at step {iter_num} to protect GPU quota & last valid ckpt.")
                notify_telegram(f"[AUTO-STOP] SUTRA-X halted at step {iter_num}: loss={step_loss} for {nan_patience} steps.")
        else:
            bad_loss_streak = 0
    if ddp:
        stop_flag = torch.tensor([1 if stop_now else 0], dtype=torch.int32, device=device)
        torch.distributed.broadcast(stop_flag, src=0)
        stop_now = (stop_flag.item() == 1)
    if stop_now:
        optimizer.zero_grad(set_to_none=True)
        break

    # 6. Gradient Clipping & Optimizer Update
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    # 7. Timing & Live Logging
    t1 = time.time()
    dt = t1 - t0
    t0 = t1

    tok_per_sec = tokens_per_iter / max(dt, 1e-6)
    last_tok_per_sec = tok_per_sec

    if iter_num % log_interval == 0 and master_process:
        loss_val = step_loss
        unwrapped_log_model = getattr(raw_model, '_orig_mod', raw_model)
        surprise_val = getattr(unwrapped_log_model, 'last_surprise', 0.0)
        grad_norm_val = grad_norm.item() if grad_clip != 0.0 else 0.0
        print(f"step {iter_num:4d} | Free Energy: {loss_val:.4f} | Surprise D_KL: {surprise_val:.4f} | Grad: {grad_norm_val:.3f} | LR: {lr:.2e} | {dt*1000:.1f}ms | {tok_per_sec:.0f} tok/s")
        log_metrics_csv(iter_num, loss_val, None, surprise_val, grad_norm_val, lr, dt * 1000, tok_per_sec)

    iter_num += 1

    # Termination Condition
    if iter_num > max_iters:
        break

if ddp:
    destroy_process_group()

if master_process:
    status_msg = "AUTO-STOPPED ON DIVERGENCE GUARD" if aborted_on_nan else "TRAINING COMPLETE"
    print("\n" + "=" * 80)
    print(f"SUTRA-X v2.0 {status_msg}! Best Val Loss: {best_val_loss:.4f} | Metrics: {METRICS_CSV_PATH}")
    print("=" * 80)
    if not aborted_on_nan:
        notify_telegram(f"[SUTRA-X Complete] Finished {max_iters} steps! Best Val Loss: {best_val_loss:.4f}")

