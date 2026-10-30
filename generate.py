"""
================================================================================
SUTRA-X v2.0: MODULE 12 — DEDICATED STANDALONE INFERENCE & GENERATOR (GENERATE.PY)
Real-Time Autoregressive Generation with Continuous Liquid ODE & System-2 Thinking
================================================================================
Founder & Sovereign Authority: Akash Ji
Theoretical Reference: sutra_x_v2_clean.txt (Modules 1 through 6)
================================================================================
CLI Usage:
    Single Prompt Mode:
        python generate.py --prompt "पर्वतो वह्निमान्"
        python generate.py --prompt "Euler's identity in mathematics is"

    Interactive Session:
        python generate.py --interactive

    Advanced Options:
        --max-tokens 64     : Maximum new tokens to generate
        --temperature 0.7   : Sampling temperature (0.0 for greedy argmax)
        --top-k 40          : Top-K candidate filtering
        --thinking-steps 4  : System-2 recursive attractor reasoning cycles
        --weights path      : Custom weights checkpoint path
================================================================================
"""

import sys
import os
import codecs
import argparse
import time
from typing import Optional, List, Dict, Any

# Ensure clean UTF-8 console output on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    except Exception:
        pass

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

from config import SutraXConfig
from tokenizer import SutraXTokenizer
from model import SutraXModelNumPy
from trainer import SutraXTrainerNumPy

BEST_WEIGHTS_PATH = os.path.join(PROJECT_ROOT, "sutra_weights_best.npz")
DEFAULT_WEIGHTS_PATH = BEST_WEIGHTS_PATH if os.path.exists(BEST_WEIGHTS_PATH) else os.path.join(PROJECT_ROOT, "sutra_weights.npz")
DEFAULT_TOKENIZER_PATH = os.path.join(PROJECT_ROOT, "data", "sutra_tokenizer.json")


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

    def _load_engine(self):
        """Loads BPE tokenizer and restores model weights from checkpoint."""
        if not os.path.exists(self.tokenizer_path):
            raise FileNotFoundError(
                f"Tokenizer dictionary not found at {self.tokenizer_path}! Run 'python main.py --train' first."
            )
        if not os.path.exists(self.weights_path):
            raise FileNotFoundError(
                f"Weights checkpoint not found at {self.weights_path}! Run 'python main.py --train' first."
            )

        print("[*] Initializing SUTRA-X v2.0 Generator Engine...")
        self.tokenizer = SutraXTokenizer()
        self.tokenizer.load(self.tokenizer_path)

        # Configure model matching tokenizer vocabulary
        self.cfg = SutraXConfig(
            dim=128,
            n_layers=4,
            vocab_size=self.tokenizer.vocab_size,
            k_rec=self.k_rec
        )
        self.model = SutraXModelNumPy(self.cfg)
        self.model.load_from_npz(self.weights_path)
        print(f"[SUCCESS] SUTRA-X Cognitive Engine fully loaded into memory!")
        print(f"          - Vocabulary: {self.tokenizer.vocab_size} tokens")
        print(f"          - Active Knowledge Bank: {len(self.model.nyaya.rules)} Sutras")

        self.use_cuda = False
        try:
            import torch
            if torch.cuda.is_available():
                from model import SutraXModelPyTorch
                self.device = torch.device("cuda")
                self.cuda_model = SutraXModelPyTorch(self.cfg).to(self.device)
                self.cuda_model.load_from_npz(self.weights_path)
                self.use_cuda = True
                print(f"[*] Accelerated GPU Inference active on {torch.cuda.get_device_name(0)}")
        except Exception:
            self.use_cuda = False

    def sample_next_token(
        self,
        logits: np.ndarray,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        recent_tokens: Optional[List[int]] = None,
        repetition_penalty: float = 1.15
    ) -> int:
        """
        Samples the next token ID from unnormalized vocabulary logits.
        Supports greedy argmax (temp=0.0), temperature scaling, Top-K, Top-P,
        and repetition penalty against degenerate token repetition.
        """
        l_scaled = logits.copy()

        # Apply repetition penalty to recently generated tokens
        if recent_tokens and repetition_penalty > 1.0:
            for tok_id in set(recent_tokens):
                if 0 <= tok_id < len(l_scaled):
                    if l_scaled[tok_id] > 0:
                        l_scaled[tok_id] /= repetition_penalty
                    else:
                        l_scaled[tok_id] *= repetition_penalty

        # Mask out unprintable control bytes (0-31 except tab/newline/cr) and DEL (127) on base byte vocabulary
        # Note: Bytes 128-191 are valid UTF-8 continuation bytes required for Devanagari and must NOT be masked!
        if len(l_scaled) >= 260:
            for b in range(32):
                if b not in (9, 10, 13):
                    tid = 4 + b
                    if 0 <= tid < len(l_scaled):
                        l_scaled[tid] = -1e9
            # Also mask 127 (DEL)
            tid_del = 4 + 127
            if 0 <= tid_del < len(l_scaled):
                l_scaled[tid_del] = -1e9

        if temperature <= 1e-4:
            return int(np.argmax(l_scaled))

        # Temperature scaling
        l_scaled = l_scaled / temperature

        # Top-K filtering
        if top_k > 0 and top_k < len(l_scaled):
            top_k_indices = np.argpartition(l_scaled, -top_k)[-top_k:]
            mask = np.full_like(l_scaled, -1e9)
            mask[top_k_indices] = l_scaled[top_k_indices]
            l_scaled = mask

        # Softmax probabilities
        exp_l = np.exp(l_scaled - np.max(l_scaled))
        probs = exp_l / np.sum(exp_l)

        # Top-P (Nucleus) filtering
        if top_p < 1.0:
            sorted_indices = np.argsort(probs)[::-1]
            sorted_probs = probs[sorted_indices]
            cumulative_probs = np.cumsum(sorted_probs)

            # Remove tokens with cumulative probability above threshold
            sorted_indices_to_remove = cumulative_probs > top_p
            # Keep at least the top-1 token
            sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1]
            sorted_indices_to_remove[0] = False

            indices_to_remove = sorted_indices[sorted_indices_to_remove]
            probs[indices_to_remove] = 0.0
            probs_sum = np.sum(probs)
            if probs_sum > 0:
                probs /= probs_sum
            else:
                return int(np.argmax(l_scaled))

        # Categorical sampling
        return int(np.random.choice(len(probs), p=probs))

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 48,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        stream: bool = True,
        echo_prompt: bool = True
    ) -> str:
        """
        Autoregressively generates text continuation from a human natural prompt.
        Streams each newly generated token in real time to stdout.
        """
        prompt_tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        if not prompt_tokens:
            prompt_tokens = [self.tokenizer.bos_id]

        if stream and echo_prompt:
            print(prompt, end="", flush=True)

        if self.use_cuda:
            import torch
            states = self.cuda_model.init_model_state(1, device=self.device)
            # Step 1: Prompt Warm-Up Phase on CUDA
            for token_id in prompt_tokens[:-1]:
                t_in = torch.tensor([token_id], device=self.device, dtype=torch.long)
                _, states, _ = self.cuda_model.forward_step(t_in, states, apply_badha=False)
        else:
            states = self.model.init_model_state(batch_size=1)
            # Step 1: Prompt Warm-Up Phase on CPU NumPy
            for token_id in prompt_tokens[:-1]:
                _, states, _ = self.model.forward_step(token_id, states, apply_badha=False)

        generated_token_ids = []
        curr_token = prompt_tokens[-1]
        accumulated_text = ""
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        stop_markers = ["\nUser:", "\n[Akash Ji]", "\n[", "\nSUTRA-X:"]
        max_marker_len = max(len(m) for m in stop_markers)
        stream_buffer = ""
        hit_stop = False

        # Step 2: Autoregressive Generation Loop with Real-Time Streaming
        for _ in range(max_new_tokens):
            if self.use_cuda:
                import torch
                t_in = torch.tensor([curr_token], device=self.device, dtype=torch.long)
                logits, states, _ = self.cuda_model.forward_step(t_in, states, apply_badha=True)
                step_logits = logits[0].detach().cpu().numpy()
            else:
                logits, states, _ = self.model.forward_step(curr_token, states, apply_badha=True)
                step_logits = logits[0].copy()

            # Sample next token: apply repetition penalty strictly to recently generated tokens (never penalize prompt context)
            recent = generated_token_ids[-16:]
            next_token_id = self.sample_next_token(
                step_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                recent_tokens=recent,
                repetition_penalty=repetition_penalty
            )

            # Stop condition on </s> EOS token
            if next_token_id == self.tokenizer.eos_id:
                break

            generated_token_ids.append(next_token_id)
            curr_token = next_token_id

            # Decode token increment cleanly using incremental UTF-8 decoder
            token_bytes = self.tokenizer.token_to_bytes(next_token_id, skip_special_tokens=True)
            chunk = decoder.decode(token_bytes, final=False)
            if chunk:
                accumulated_text += chunk
                stream_buffer += chunk

            # Check if any stop marker has appeared in accumulated_text
            for marker in stop_markers:
                if marker in accumulated_text:
                    hit_stop = True
                    break
            if hit_stop:
                break

            # Safe streaming: only flush characters beyond the stop marker lookahead horizon
            if stream and len(stream_buffer) > max_marker_len:
                safe_len = len(stream_buffer) - max_marker_len
                print(stream_buffer[:safe_len], end="", flush=True)
                stream_buffer = stream_buffer[safe_len:]

        final_chunk = decoder.decode(b"", final=True)
        if final_chunk:
            accumulated_text += final_chunk
            stream_buffer += final_chunk

        # Clean trailing stop markers from accumulated output
        for marker in stop_markers:
            if marker in accumulated_text:
                accumulated_text = accumulated_text.split(marker)[0]

        # Flush remainder of stream buffer excluding stop markers
        if stream:
            remainder = stream_buffer
            for marker in stop_markers:
                if marker in remainder:
                    remainder = remainder.split(marker)[0]
            if remainder:
                print(remainder, end="", flush=True)
            print()  # Final newline

        return accumulated_text


def format_conversational_prompt(prompt: str) -> str:
    """
    Wraps user questions into conversational format expected by SUTRA-X:
        'User: <prompt>\\nSUTRA-X: '
    Preserves raw completions if prompt is an open sentence (e.g. 'Akash Gautam is').
    """
    p = prompt.strip()
    if not p:
        return p
    if "SUTRA-X:" in p:
        if not p.endswith("SUTRA-X:"):
            return p
        return p + " "
    if p.startswith("User:"):
        return f"{p}\nSUTRA-X: "

    # Check for question cues to distinguish chat questions from raw text completions
    question_cues = ["?", "who", "what", "where", "when", "why", "how", "क्या", "कौन", "कहाँ", "कब", "क्यों", "कैसे", "बताओ", "बताइए", "हैं?", "है?"]
    p_lower = p.lower()
    if any(cue in p_lower for cue in question_cues):
        return f"User: {p}\nSUTRA-X: "
    return p


def interactive_session(
    generator: SutraXGenerator,
    temperature: float = 0.25,
    top_k: int = 25,
    top_p: float = 0.85,
    max_tokens: int = 48,
    repetition_penalty: float = 1.25
):
    """
    Starts an interactive terminal conversation session with SUTRA-X v2.0.
    """
    print("\n" + "=" * 70)
    print("  SUTRA-X v2.0: SOVEREIGN INTERACTIVE REASONING SESSION")
    print("  Type your prompt and press Enter. Type 'exit' or 'quit' to end.")
    print("=" * 70 + "\n")

    while True:
        try:
            user_input = input("\n[Akash Ji] > ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                print("\n[*] Exiting SUTRA-X session. Dhanyawad Akash Ji!")
                break

            # Format matching master conversation dataset pattern
            formatted_prompt = f"User: {user_input}\nSUTRA-X: "
            print("[SUTRA-X]  > ", end="", flush=True)
            generator.generate(
                prompt=formatted_prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                stream=True,
                echo_prompt=False
            )
        except (KeyboardInterrupt, EOFError):
            print("\n[*] Session terminated.")
            break


def main():
    parser = argparse.ArgumentParser(
        description="SUTRA-X v2.0 Standalone Inference & Generator Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument("--prompt", type=str, default="", help="Input prompt text for completion")
    parser.add_argument("--raw", action="store_true", help="Generate raw text continuation without conversational wrapping")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive chat session")
    parser.add_argument("--max-tokens", "--max_tokens", type=int, default=48, help="Maximum new tokens to generate")
    parser.add_argument("--temperature", "--temp", type=float, default=0.25, help="Sampling temperature (0.0 for argmax)")
    parser.add_argument("--top-k", type=int, default=25, help="Top-K candidate filtering")
    parser.add_argument("--top-p", type=float, default=0.85, help="Top-P nucleus filtering")
    parser.add_argument("--thinking-steps", type=int, default=4, help="System-2 recursive thinking cycles")
    parser.add_argument("--repetition-penalty", type=float, default=1.25, help="Repetition penalty factor")
    parser.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS_PATH, help="Path to weights checkpoint")
    parser.add_argument("--tokenizer", type=str, default=DEFAULT_TOKENIZER_PATH, help="Path to tokenizer dictionary")

    args = parser.parse_args()

    # Initialize generator engine
    generator = SutraXGenerator(
        weights_path=args.weights,
        tokenizer_path=args.tokenizer,
        k_rec=args.thinking_steps
    )

    if args.interactive:
        interactive_session(
            generator,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            repetition_penalty=args.repetition_penalty
        )
        sys.exit(0)

    if args.prompt:
        formatted = args.prompt if args.raw else format_conversational_prompt(args.prompt)
        print("\n" + "-" * 70)
        generator.generate(
            prompt=formatted,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            stream=True,
            echo_prompt=True
        )
        print("-" * 70 + "\n")
        sys.exit(0)

    # If no prompt or interactive flag provided, show quick demonstration
    demo_prompt = format_conversational_prompt("श्रीनिवास रामानुजन कौन थे?")
    print(f"\n[*] No prompt specified. Running demonstration with: '{demo_prompt.strip()}'")
    print("-" * 70)
    generator.generate(
        prompt=demo_prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        stream=True,
        echo_prompt=True
    )
    print("-" * 70 + "\n")


if __name__ == "__main__":
    main()
