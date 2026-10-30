"""
================================================================================
SUTRA-X v2.0: STANDALONE REAL-TIME GENERATION ENGINE (MODEL/GENERATOR.PY)
Autoregressive Token Streaming, System-2 Reasoning & Multi-Byte UTF-8 Decoding
================================================================================
Founder & Sovereign Authority: Akash Ji
Reference Documents: sutra_x_master_equations.md & sutra_x_v2_clean.txt
================================================================================
"""

import os
import sys
import codecs
import time
import argparse
from typing import Optional, List, Dict, Any, Callable
import numpy as np

# Ensure clean UTF-8 console output on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    except Exception:
        pass

from .config import SutraXConfig
from .engine import SutraXEngine
from .tokenizer import SutraXTokenizer

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BEST_WEIGHTS_PATH = os.path.join(PROJECT_ROOT, "knowledge", "sutra_weights_best.npz")
DEFAULT_WEIGHTS_PATH = BEST_WEIGHTS_PATH if os.path.exists(BEST_WEIGHTS_PATH) else os.path.join(PROJECT_ROOT, "knowledge", "sutra_weights.npz")
DEFAULT_TOKENIZER_PATH = os.path.join(PROJECT_ROOT, "knowledge", "sutra_tokenizer.json")


class SutraXGenerator:
    """
    Dedicated Standalone Generation Engine for SUTRA-X v2.0.
    Executes live forward cognitive cycles with real-time token streaming.
    """

    def __init__(
        self,
        weights_path: str = DEFAULT_WEIGHTS_PATH,
        tokenizer_path: str = DEFAULT_TOKENIZER_PATH,
        k_rec: int = 4
    ):
        self.weights_path = weights_path
        self.tokenizer_path = tokenizer_path
        self.k_rec = k_rec

        self._load_engine()

    def _load_engine(self) -> None:
        """Loads BPE tokenizer and restores model weights from checkpoint."""
        if not os.path.exists(self.tokenizer_path):
            raise FileNotFoundError(
                f"Tokenizer dictionary not found at {self.tokenizer_path}! Run training first."
            )
        if not os.path.exists(self.weights_path):
            raise FileNotFoundError(
                f"Weights checkpoint not found at {self.weights_path}! Run training first."
            )

        print("[*] Initializing SUTRA-X v2.0 Generator Engine...")
        self.tokenizer = SutraXTokenizer()
        self.tokenizer.load(self.tokenizer_path)

        # Detect layer count from checkpoint
        data_dict = np.load(self.weights_path, allow_pickle=True)
        layer_indices = [int(k.split("_")[1]) for k in data_dict.keys() if k.startswith("l_") and k.endswith("_W_in")]
        detected_layers = max(layer_indices) + 1 if layer_indices else 4

        # Configure model matching tokenizer vocabulary and checkpoint layers
        self.cfg = SutraXConfig(
            dim=128,
            n_layers=detected_layers,
            vocab_size=self.tokenizer.vocab_size,
            k_rec=self.k_rec
        )
        self.model = SutraXEngine(self.cfg)
        step_restored = self.model.load_from_npz(self.weights_path)

        print(f"[SUCCESS] SUTRA-X Cognitive Engine fully loaded into memory!")
        print(f"          - Vocabulary: {self.tokenizer.vocab_size} tokens")
        print(f"          - Active Knowledge Bank: {len(self.model.rules)} Sutras")
        print(f"          - Restored Checkpoint Step: {step_restored}")

    def sample_next_token(
        self,
        logits: np.ndarray,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        generated_tokens: Optional[List[int]] = None
    ) -> int:
        """
        Applies temperature scaling, repetition penalty, top-k, and top-p sampling.
        """
        l = logits.copy().astype(np.float64)

        # Repetition penalty:
        if repetition_penalty != 1.0 and generated_tokens:
            counts = {}
            for tok in generated_tokens:
                counts[tok] = counts.get(tok, 0) + 1
            for tok, count in counts.items():
                if tok < len(l):
                    if l[tok] < 0:
                        l[tok] *= (repetition_penalty ** count)
                    else:
                        l[tok] /= (repetition_penalty ** count)

        # Greedy argmax
        if temperature <= 1e-4:
            return int(np.argmax(l))

        l_scaled = l / temperature

        # Top-K filtering
        if top_k > 0 and top_k < len(l_scaled):
            top_indices = np.argpartition(l_scaled, -top_k)[-top_k:]
            mask = np.full_like(l_scaled, -1e9)
            mask[top_indices] = l_scaled[top_indices]
            l_scaled = mask

        # Softmax probabilities
        exp_l = np.exp(l_scaled - np.max(l_scaled))
        probs = exp_l / np.sum(exp_l)

        # Top-P (nucleus) filtering
        if 0.0 < top_p < 1.0:
            sorted_indices = np.argsort(probs)[::-1]
            sorted_probs = probs[sorted_indices]
            cumulative_probs = np.cumsum(sorted_probs)
            cutoff = np.searchsorted(cumulative_probs, top_p) + 1
            valid_indices = sorted_indices[:cutoff]

            filtered_probs = np.zeros_like(probs)
            filtered_probs[valid_indices] = probs[valid_indices]
            prob_sum = np.sum(filtered_probs)
            if prob_sum > 0:
                probs = filtered_probs / prob_sum

        return int(np.random.choice(len(probs), p=probs))

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        stream: bool = False,
        callback: Optional[Callable[[str], None]] = None
    ) -> str:
        """
        Executes autoregressive generation for prompt with optional live streaming:
        """
        prompt_ids = self.tokenizer.encode(prompt)
        if not prompt_ids:
            prompt_ids = [self.tokenizer.special_tokens.get("<s>", 1)]

        generated_ids = list(prompt_ids)
        states = self.model.init_model_state(1)

        # Multi-byte UTF-8 incremental streaming decoder
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        newly_generated_chars = []

        if stream:
            print(prompt, end="", flush=True)

        # Warm up hidden states through prompt
        for pid in prompt_ids[:-1]:
            _, states, _ = self.model.forward_step(pid, states, apply_badha=False)

        curr_token = prompt_ids[-1]

        for _ in range(max_new_tokens):
            logits, states, _ = self.model.forward_step(curr_token, states, apply_badha=True)
            l = logits[0]

            next_token = self.sample_next_token(
                logits=l,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                generated_tokens=generated_ids
            )

            generated_ids.append(next_token)
            curr_token = next_token

            # Stream character decoding
            tok_bytes = self.tokenizer.vocab.get(next_token, b"")
            chunk = decoder.decode(tok_bytes, final=False)
            if chunk:
                newly_generated_chars.append(chunk)
                if stream:
                    print(chunk, end="", flush=True)
                if callback:
                    callback(chunk)

            # Check for EOS token
            if next_token == self.tokenizer.special_tokens.get("</s>", 2):
                break

        final_chunk = decoder.decode(b"", final=True)
        if final_chunk:
            newly_generated_chars.append(final_chunk)
            if stream:
                print(final_chunk, end="", flush=True)

        if stream:
            print()

        return "".join(newly_generated_chars)

    def interactive_session(self) -> None:
        """Launches interactive terminal conversation session."""
        print("\n" + "=" * 70)
        print("  SUTRA-X v2.0: INTERACTIVE REASONING CONSOLE")
        print("  Type 'exit', 'quit', or 'q' to end session.")
        print("=" * 70 + "\n")

        while True:
            try:
                user_input = input("\n[Akash Ji] >> ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ["exit", "quit", "q"]:
                    print("[*] Exiting SUTRA-X session. Dhanyawad!")
                    break

                print("\n[SUTRA-X] >> ", end="", flush=True)
                self.generate(
                    prompt=user_input,
                    max_new_tokens=64,
                    temperature=0.7,
                    top_k=40,
                    top_p=0.9,
                    stream=True
                )
            except KeyboardInterrupt:
                print("\n[*] Interrupted by user. Exiting.")
                break
            except Exception as e:
                print(f"\n[ERROR] Generation failed: {e}")

