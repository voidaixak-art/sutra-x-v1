"""
================================================================================
SUTRA-X v2.0: INTERACTIVE SOVEREIGN CONVERSATIONAL ENGINE (sutra_x/chat.py)
Autonomous Dialogue Terminal with Real-Time Streaming & Stop Sequences
================================================================================
Founder & Sovereign Authority: Akash Gautam (Akash Ji)
Lead AI Researcher: Antigravity (Advanced Agentic Systems)

Features:
  - Loads 18.1M sovereign checkpoint ONCE into memory for instant responses
  - Typewriter live token streaming with zero latency
  - Production-grade Stop Sequences (Industry parity with OpenAI/Anthropic)
  - Interactive loop (chat continuously until you type 'exit' or 'quit')
================================================================================
"""

import os
import sys
from dataclasses import fields
import torch
import tiktoken
from contextlib import nullcontext

# Windows UTF-8 console support
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Ensure root directory is in sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from sutra_x.model import SutraConfig, SutraModel


# -----------------------------------------------------------------------------
# 1. System Setup & Model Loading (Loaded ONCE into RAM)
# -----------------------------------------------------------------------------

device = 'cuda' if torch.cuda.is_available() else 'cpu'
if torch.cuda.is_available():
    major_cap, _ = torch.cuda.get_device_capability(0)
    dtype = 'bfloat16' if (major_cap >= 8 and torch.cuda.is_bf16_supported()) else 'float16'
else:
    dtype = 'float32'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device == 'cpu' else torch.amp.autocast(device_type=device, dtype=ptdtype)

# Dynamic CLI Checkpoint Path Support
if len(sys.argv) > 1 and not sys.argv[1].startswith('--'):
    ckpt_path = sys.argv[1]
elif len(sys.argv) > 1 and sys.argv[1].startswith('--ckpt='):
    ckpt_path = sys.argv[1].split('=', 1)[1]
else:
    ckpt_path = os.path.join(ROOT_DIR, 'ckpt.pt')
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(ROOT_DIR, 'out_sutra_100m', 'ckpt.pt')
    if not os.path.exists(ckpt_path):
        ckpt_path = 'ckpt.pt'

print("=" * 70)
print("       SUTRA-X v2.0 SOVEREIGN COGNITIVE ENGINE")
print("=" * 70)
print(f"[LOADING] Initializing model into memory on {device.upper()}...")

if os.path.exists(ckpt_path):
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
    print(f"[SUCCESS] Checkpoint loaded (iter {checkpoint.get('iter_num', 0)}, best val loss {checkpoint.get('best_val_loss', 0.0):.4f})")
else:
    print(f"[ERROR] Checkpoint {ckpt_path} not found! Using baseline config.")
    sutra_conf = SutraConfig()
    model = SutraModel(sutra_conf)

model.eval()
model.to(device)

enc = tiktoken.get_encoding("gpt2")
encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
decode = lambda l: enc.decode(l)


# -----------------------------------------------------------------------------
# 2. Streaming Generator with Industry-Standard Stop Sequences
# -----------------------------------------------------------------------------

@torch.no_grad()
def generate_stream(model, idx, max_new_tokens=45, temperature=0.1, top_k=40):
    """
    Industry-Standard Autoregressive Streamer.
    Generates and yields tokens live with Stop-Sequence protection.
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
        
        # Stop Token Checks (Industry Standard: EOS + Stop Sequences)
        token_str = decode([token_id])
        if token_id in (50256, 12982) or token_str.strip() in ("User", "User:"):
            break

        idx = torch.cat((idx, idx_next), dim=1)
        yield token_str, idx


# -----------------------------------------------------------------------------
# 3. Interactive Chat Loop
# -----------------------------------------------------------------------------

def start_chat():
    print("-" * 70)
    print("Welcome, Akash Ji! SUTRA-X is live and ready.")
    print("Type your question below. To exit, simply type 'exit' or 'quit'.")
    print("-" * 70)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nSUTRA-X: Sovereign session concluded. Pranam!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit", "q", "bye"):
            print("SUTRA-X: Pranam! Session closed.")
            break

        # Format prompt according to training distribution (No trailing space after colon)
        formatted_prompt = f"User: {user_input}\nSUTRA-X:"
        start_ids = encode(formatted_prompt)
        x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]

        sys.stdout.write("SUTRA-X: ")
        sys.stdout.flush()

        with torch.no_grad():
            with ctx:
                curr_x = x
                for token_str, curr_x in generate_stream(model, curr_x, max_new_tokens=40, temperature=0.1, top_k=40):
                    sys.stdout.write(token_str)
                    sys.stdout.flush()

        print()  # Clean newline after response


if __name__ == "__main__":
    start_chat()
