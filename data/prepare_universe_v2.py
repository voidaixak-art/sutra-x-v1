# -*- coding: utf-8 -*-
"""
prepare_universe_v2.py
Pre-tokenizes sutra_knowledge_universe_v2.txt into memmapped binary token arrays (train.bin, val.bin)
and saves meta.pkl with vocabulary details.
"""

import os
import pickle
import numpy as np
import tiktoken

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_FILE = os.path.join(ROOT_DIR, 'data', 'sutra_knowledge_universe_v2.txt')
OUT_DIR = os.path.join(ROOT_DIR, 'data', 'universe_v2')

os.makedirs(OUT_DIR, exist_ok=True)

print(f"[1/3] Reading {INPUT_FILE}...")
with open(INPUT_FILE, 'r', encoding='utf-8') as f:
    data = f.read()

print(f"[2/3] Encoding with GPT-2 BPE (tiktoken)...")
enc = tiktoken.get_encoding("gpt2")
tokens = enc.encode(data, allowed_special={"<|endoftext|>"})
total_tokens = len(tokens)
print(f" -> Total tokens encoded: {total_tokens:,}")

# 90% train, 10% val split
n = len(tokens)
train_tokens = tokens[:int(n * 0.9)]
val_tokens = tokens[int(n * 0.9):]

print(f"[3/3] Saving binary files to {OUT_DIR}...")
train_arr = np.array(train_tokens, dtype=np.uint16)
val_arr = np.array(val_tokens, dtype=np.uint16)

train_bin_path = os.path.join(OUT_DIR, 'train.bin')
val_bin_path = os.path.join(OUT_DIR, 'val.bin')
meta_path = os.path.join(OUT_DIR, 'meta.pkl')

train_arr.tofile(train_bin_path)
val_arr.tofile(val_bin_path)

meta = {
    'vocab_size': 50257,
    'tokenizer': 'gpt2',
    'total_tokens': total_tokens,
    'train_tokens': len(train_tokens),
    'val_tokens': len(val_tokens),
}
with open(meta_path, 'wb') as f:
    pickle.dump(meta, f)

print("="*60)
print(" SUTRA-X UNIVERSE v2 BINARY COMPILATION COMPLETE!")
print("="*60)
print(f"Train binary:  {train_bin_path} ({len(train_tokens):,} tokens, {os.path.getsize(train_bin_path)/1024:.1f} KB)")
print(f"Val binary:    {val_bin_path} ({len(val_tokens):,} tokens, {os.path.getsize(val_bin_path)/1024:.1f} KB)")
print(f"Meta details:  {meta_path}")
print("="*60)

