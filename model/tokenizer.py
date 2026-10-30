"""
================================================================================
SUTRA-X v2.0: MASTER BYTE-LEVEL REGEX BPE TOKENIZER (GATEWAY ENGINE)
State-of-the-art 100% Scratch Tokenizer for SUTRA-X Neuro-Symbolic Intelligence
================================================================================
Founder & Sovereign Authority: Akash Ji
Design Standard: GPT-4 / LLaMA-3 Style Regex Byte-Level BPE (Zero External Crates)
Language: Python 3.10+ (Standard Library: re, json, collections)
================================================================================
Key Properties:
1. 100% Lossless Round-Trip Guarantee: decode(encode(x)) == x
2. Zero Out-of-Vocabulary (OOV): Any UTF-8 byte sequence is perfectly represented.
3. Indic & Math Optimized: Dedicated preservation of Devanagari, numbers, and symbols.
4. Autonomous Scratch Training: Learns vocab directly from raw corpus in seconds.
================================================================================
"""

import re
import json
import os
import sys
from collections import Counter
from typing import List, Dict, Tuple, Optional

# Ensure clean UTF-8 console output on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    except Exception:
        pass


# Special Control Token Identifiers
SPECIAL_TOKENS = {
    "<pad>": 0,
    "<s>": 1,
    "</s>": 2,
    "<unk>": 3,
}
NUM_SPECIAL = len(SPECIAL_TOKENS)  # 4 special tokens


# SUTRA-X Master Regex Pre-Tokenizer Pattern (Universal Unicode + Indic + Latin + Leading Space)
# 1. Contractions with optional leading space ('s, 't, etc.)
# 2. Devanagari script words (\u0900-\u097F) with all consonants, matras, viramas, anusvaras unified!
# 3. Numbers in 1-3 digit blocks (\d{1,3}) with optional leading space
# 4. Letters in any language/alphabet (Latin, Greek, Cyrillic, etc.) with attached leading space
# 5. Underscore identifier tokens with optional leading space
# 6. Punctuation and mathematical symbols (!@#$%^&*() etc.) with optional leading space
# 7. Line breaks and whitespace sequences
# 8. Guaranteed lossless fallback for any single non-whitespace character
SPLIT_PATTERN = re.compile(
    r""" ?'s| ?'t| ?'re| ?'ve| ?'m| ?'ll| ?'d"""
    r"""| ?[\u0900-\u097F]+"""
    r"""| ?\d{1,3}"""
    r"""| ?[^\s\d\W_]+"""
    r"""| ?_"""
    r"""| ?[^\s\w]+"""
    r"""|\s*[\r\n]+"""
    r"""|\s+"""
    r"""|\S""",
    re.UNICODE
)


class SutraXTokenizer:
    """
    Sovereign Byte-Level Regex-Grounded BPE Tokenizer for SUTRA-X v2.0.
    100% Scratch-built with zero third-party dependencies.
    """

    def __init__(self, vocab_size: int = 2048):
        self.vocab_size = vocab_size
        self.merges: Dict[Tuple[int, int], int] = {}     # (id_a, id_b) -> new_id
        self.vocab: Dict[int, bytes] = {}                 # id -> raw bytes
        self.special_tokens: Dict[str, int] = SPECIAL_TOKENS.copy()
        self.special_tokens_inv: Dict[int, str] = {v: k for k, v in self.special_tokens.items()}
        self._init_base_vocab()

    def _init_base_vocab(self):
        """Initializes the base vocabulary with 4 special tokens and 256 raw UTF-8 bytes."""
        self.vocab.clear()
        # IDs 0..3: Special tokens
        for name, idx in self.special_tokens.items():
            self.vocab[idx] = name.encode("utf-8")

        # IDs 4..259: 256 raw UTF-8 byte values (0 to 255)
        for b in range(256):
            self.vocab[NUM_SPECIAL + b] = bytes([b])

    @property
    def base_vocab_size(self) -> int:
        """Base vocabulary size before merges: 4 special + 256 bytes = 260."""
        return NUM_SPECIAL + 256

    @property
    def pad_id(self) -> int:
        return self.special_tokens["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.special_tokens["<s>"]

    @property
    def eos_id(self) -> int:
        return self.special_tokens["</s>"]

    @property
    def unk_id(self) -> int:
        return self.special_tokens["<unk>"]

    def train(self, text: str, target_vocab_size: Optional[int] = None, verbose: bool = True):
        """
        Learns BPE merges from raw text corpus autonomously.
        Target vocabulary size defaults to self.vocab_size.
        """
        if target_vocab_size is not None:
            self.vocab_size = target_vocab_size

        assert self.vocab_size >= self.base_vocab_size, (
            f"Target vocab_size ({self.vocab_size}) must be >= base size ({self.base_vocab_size})"
        )

        num_merges = self.vocab_size - self.base_vocab_size
        self._init_base_vocab()
        self.merges.clear()

        if verbose:
            print(f"[*] SUTRA-X Tokenizer Training: Target Vocab = {self.vocab_size} ({num_merges} merges)")

        # Step 1: Pre-tokenize text using the regex pattern into semantic chunks
        chunks = SPLIT_PATTERN.findall(text)
        if not chunks:
            chunks = [text]

        chunk_counts = Counter(chunks)
        # Unique chunk representation: tuple of byte IDs -> frequency
        unique_splits = {
            tuple(NUM_SPECIAL + b for b in ch.encode("utf-8")): freq
            for ch, freq in chunk_counts.items()
        }

        # Step 2: Iteratively find and merge the most frequent adjacent pair
        for step in range(num_merges):
            pair_counts: Counter = Counter()
            for ids, freq in unique_splits.items():
                for i in range(len(ids) - 1):
                    pair_counts[(ids[i], ids[i + 1])] += freq

            if not pair_counts:
                if verbose:
                    print(f"[*] No more mergeable pairs found at step {step}. Training stopped early.")
                break

            best_pair = pair_counts.most_common(1)[0][0]
            if pair_counts[best_pair] < 1:
                break

            new_id = self.base_vocab_size + step
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            # Update unique_splits with the merged pair
            new_splits = {}
            for ids, freq in unique_splits.items():
                new_ids = []
                i = 0
                while i < len(ids):
                    if i < len(ids) - 1 and (ids[i], ids[i + 1]) == best_pair:
                        new_ids.append(new_id)
                        i += 2
                    else:
                        new_ids.append(ids[i])
                        i += 1
                new_splits[tuple(new_ids)] = freq
            unique_splits = new_splits

            if verbose and (step + 1) % max(1, (num_merges // 5)) == 0:
                print(f"    -> Step {step + 1}/{num_merges} merged: {best_pair} => ID {new_id} "
                      f"(Frequency: {pair_counts[best_pair]})")

        if verbose:
            print(f"[SUCCESS] Tokenizer trained successfully! Final Vocab Size: {len(self.vocab)}")

    def _encode_chunk(self, chunk_bytes: bytes) -> List[int]:
        """Encodes a single regex chunk into token IDs using learned BPE merges."""
        ids = [NUM_SPECIAL + b for b in chunk_bytes]
        if len(ids) < 2:
            return ids

        while len(ids) >= 2:
            # Find all available pairs in current sequence that exist in learned merges
            pairs = [(ids[i], ids[i + 1]) for i in range(len(ids) - 1)]
            # Find the pair with the earliest/highest-priority learned merge index
            eligible = [p for p in pairs if p in self.merges]
            if not eligible:
                break

            best_pair = min(eligible, key=lambda p: self.merges[p])
            new_id = self.merges[best_pair]

            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) == best_pair:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids

        return ids

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        """
        Converts natural human language text into a sequence of token IDs.
        Guarantees 100% loss-free representation of any UTF-8 input.
        """
        if not text:
            return []

        chunks = SPLIT_PATTERN.findall(text)
        if not chunks:
            chunks = [text]

        tokens: List[int] = []
        if add_special_tokens:
            tokens.append(self.special_tokens["<s>"])

        for ch in chunks:
            raw_bytes = ch.encode("utf-8")
            tokens.extend(self._encode_chunk(raw_bytes))

        if add_special_tokens:
            tokens.append(self.special_tokens["</s>"])

        return tokens

    def encode_batch(
        self,
        texts: List[str],
        max_len: Optional[int] = None,
        pad_to_max: bool = False,
        add_special_tokens: bool = False
    ) -> List[List[int]]:
        """
        Encodes a list of natural texts into token ID sequences with optional padding.
        """
        batch = [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]
        if max_len is not None:
            batch = [seq[:max_len] for seq in batch]
        if pad_to_max:
            target_len = max_len if max_len is not None else max((len(s) for s in batch), default=0)
            pad_val = self.pad_id
            batch = [seq + [pad_val] * (target_len - len(seq)) for seq in batch]
        return batch

    def token_to_bytes(self, tid: int, skip_special_tokens: bool = True) -> bytes:
        """Returns the raw byte representation of a single token ID."""
        if tid in self.special_tokens_inv:
            return b"" if skip_special_tokens else self.vocab.get(tid, b"")
        if tid in self.vocab:
            return self.vocab[tid]
        if NUM_SPECIAL <= tid < NUM_SPECIAL + 256:
            return bytes([tid - NUM_SPECIAL])
        return b""

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Converts token IDs back into natural human text.
        Guarantees exact byte-level reconstruction: decode(encode(x)) == x.
        """
        if not token_ids:
            return ""

        byte_parts = [self.token_to_bytes(tid, skip_special_tokens=skip_special_tokens) for tid in token_ids]
        full_bytes = b"".join(byte_parts)
        return full_bytes.decode("utf-8", errors="replace")

    def save(self, filepath: str):
        """Serializes tokenizer vocabulary and BPE merges to a clean JSON file."""
        data = {
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens,
            "merges": [
                {"pair": list(pair), "id": idx}
                for pair, idx in self.merges.items()
            ],
            "vocab": {
                str(idx): list(b_val)
                for idx, b_val in self.vocab.items()
            }
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"[*] Tokenizer serialized cleanly to {filepath}")

    def load(self, filepath: str):
        """Loads vocabulary and BPE merges from a saved JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.vocab_size = data["vocab_size"]
        self.special_tokens = data["special_tokens"]
        self.special_tokens_inv = {v: k for k, v in self.special_tokens.items()}

        self.merges = {
            tuple(item["pair"]): item["id"]
            for item in data["merges"]
        }
        self.vocab = {
            int(idx): bytes(b_list)
            for idx, b_list in data["vocab"].items()
        }
        print(f"[*] Tokenizer loaded cleanly from {filepath} (Vocab: {len(self.vocab)})")
