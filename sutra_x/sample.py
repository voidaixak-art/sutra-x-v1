"""
================================================================================
SUTRA-X v2.0: AUTOREGRESSIVE GENERATION & INFERENCE ENGINE (sutra_x/sample.py)
Direct Sovereign Evolution of Karpathy's nanoGPT sample.py
================================================================================
Founder & Sovereign Authority: Akash Gautam (Akash Ji)
Lead AI Researcher: Antigravity (Advanced Agentic Systems)

Features:
  - Loads trained sovereign checkpoint from out_sutra/ckpt.pt
  - Zero Transformer Pollution (100% Indian-Mathematical Bedrock)
  - Autoregressive generation with temperature, top_k sampling, and EOS stopping
  - Native Tiktoken GPT-2 BPE encoding/decoding
================================================================================
"""

import os
import sys
import pickle
from dataclasses import fields
from contextlib import nullcontext

# Windows UTF-8 console support
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
import tiktoken

# Ensure root directory is in sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from sutra_x.model import SutraConfig, SutraModel


# -----------------------------------------------------------------------------
# 1. Generation Parameters
# -----------------------------------------------------------------------------

out_dir = 'out_sutra'
init_from = 'resume'            # 'resume' from out_dir/ckpt.pt or 'scratch'
prompt = "User: Who created you?\nSUTRA-X:"
num_samples = 1                 # Number of generation samples to produce
max_new_tokens = 64             # Max tokens generated per sample
temperature = 0.8               # Sampling temperature (1.0 = standard, <1.0 = focused)
top_k = 40                      # Retain only top_k most likely tokens
seed = 1337
device = 'cuda' if torch.cuda.is_available() else 'cpu'
if torch.cuda.is_available():
    major_cap, _ = torch.cuda.get_device_capability(0)
    dtype = 'bfloat16' if (major_cap >= 8 and torch.cuda.is_bf16_supported()) else 'float16'
else:
    dtype = 'float32'

# Dynamic CLI configurator override (Karpathy nanoGPT parity)
configurator_path = os.path.join(ROOT_DIR, 'sutra_x', 'configurator.py')
if os.path.exists(configurator_path):
    with open(configurator_path, 'r', encoding='utf-8') as f:
        exec(f.read())


# -----------------------------------------------------------------------------
# 2. System & Context Setup
# -----------------------------------------------------------------------------

torch.manual_seed(seed)
device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)


# -----------------------------------------------------------------------------
# 3. Model Loading
# -----------------------------------------------------------------------------

# Checkpoint Path Detection (Positional arg, CLI flag, or out_dir)
if len(sys.argv) > 1 and not sys.argv[1].startswith('--') and (sys.argv[1].endswith('.pt') or os.path.exists(sys.argv[1])):
    ckpt_path = sys.argv[1]
else:
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    if not os.path.exists(ckpt_path) and os.path.exists(os.path.join(ROOT_DIR, 'ckpt.pt')):
        ckpt_path = os.path.join(ROOT_DIR, 'ckpt.pt')

if init_from == 'resume' and os.path.exists(ckpt_path):
    print(f"[SUTRA-X INFERENCE] Loading trained sovereign checkpoint from {ckpt_path}...")
    checkpoint = torch.load(ckpt_path, map_location=device)
    valid_fields = {f.name for f in fields(SutraConfig)}
    model_args = {k: v for k, v in checkpoint['model_args'].items() if k in valid_fields}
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
    print(f"[SUTRA-X INFERENCE] Checkpoint loaded (iter {checkpoint.get('iter_num', 0)}, best val loss {checkpoint.get('best_val_loss', 0.0):.4f})")
else:
    print("[SUTRA-X INFERENCE] No checkpoint found or scratch mode requested. Using baseline model...")
    sutra_conf = SutraConfig()
    model = SutraModel(sutra_conf)

model.eval()
model.to(device)


# -----------------------------------------------------------------------------
# 4. Real-Time Streaming Generation (Typewriter Effect)
# -----------------------------------------------------------------------------

enc = tiktoken.get_encoding("gpt2")
encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
decode = lambda l: enc.decode(l)

# Unescape literal \n from CLI arguments
prompt = prompt.replace('\\n', '\n')
start_ids = encode(prompt)
x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]

@torch.no_grad()
def generate_stream(model, idx, max_new_tokens, temperature=1.0, top_k=None):
    """
    Yields newly generated token strings one by one in real-time (typewriter streaming).
    Can be imported by sample.py, chat.py, or any future Web UI.
    """
    for _ in range(max_new_tokens):
        idx_cond = idx if idx.size(1) <= model.config.block_size else idx[:, -model.config.block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-5)
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
        probs = torch.nn.functional.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        token_id = idx_next.item()
        token_str = decode([token_id])
        # Smart Stop: Automatically halt when the model finishes its answer
        if token_id == 50256 or token_id == 12982 or token_str.strip() in ["User", "User:"]:
            break
        idx = torch.cat((idx, idx_next), dim=1)
        yield token_str, idx

print("=" * 80)
print(f"SUTRA-X v2.0 SAMPLING ENGINE (Device: {device} | Streaming: Active)")
print("=" * 80)

with torch.no_grad():
    with ctx:
        for k in range(num_samples):
            if num_samples > 1:
                print(f"\n--- SAMPLE {k+1} OF {num_samples} ---")
            
            # Print the prompt once
            sys.stdout.write(prompt)
            sys.stdout.flush()

            # Stream newly generated tokens one by one with live typewriter output
            curr_x = x
            for token_str, curr_x in generate_stream(model, curr_x, max_new_tokens, temperature=temperature, top_k=top_k):
                sys.stdout.write(token_str)
                sys.stdout.flush()

            print("\n" + "-" * 50)

