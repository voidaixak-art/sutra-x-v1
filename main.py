"""
================================================================================
SUTRA-X v2.0: MASTER PIPELINE ORCHESTRATOR & EXECUTIVE CLI (MAIN.PY)
Automating Sovereign Scratch Training, Model Evaluation, and Architectural Audits
================================================================================
Founder & Sovereign Authority: Akash Ji
Design Standard: Zero Chat Monolith Clutter (Training & Audit Only)
================================================================================
CLI Subcommands & Flags:
    --train       : Executes full from-scratch tokenizer and model training.
    --eval        : Evaluates trained checkpoint on benchmark dataset.
    --test        : Executes complete automated verification audit across all tests/.
    --data        : Path to corpus dataset (defaults to data/sutra_benchmark.txt).
    --weights     : Path to model weights checkpoint (defaults to sutra_weights.npz).
    --epochs      : Number of training epochs (default: 5).
    --lr          : Learning rate (default: 0.001).
    --vocab-size  : Target BPE vocabulary size (default: 384).
================================================================================
"""

import sys
import os
import argparse
import time
import math
import subprocess
from typing import Optional, List, Dict, Any
import numpy as np

# Ensure clean UTF-8 console output on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    except Exception:
        pass

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

from config import SutraXConfig
from tokenizer import SutraXTokenizer
from model import SutraXModelNumPy, HAS_TORCH
from trainer import SutraXDataset, SutraXTrainerNumPy, create_trainer

if HAS_TORCH:
    import torch
    from model import SutraXModelPyTorch
    from trainer import SutraXTrainerPyTorch

DEFAULT_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "sutra_benchmark.txt")
DEFAULT_WEIGHTS_PATH = os.path.join(PROJECT_ROOT, "sutra_weights.npz")
DEFAULT_TOKENIZER_PATH = os.path.join(PROJECT_ROOT, "data", "sutra_tokenizer.json")


def run_tests() -> bool:
    """
    Executes all 10 dedicated test suites in tests/ and produces an executive audit report.
    """
    print("\n" + "=" * 70)
    print("  SUTRA-X v2.0: COMPLETE ARCHITECTURAL VERIFICATION AUDIT")
    print("=" * 70)

    test_files = [
        ("test_config.py", "Configuration Invariants & Dimensional Integrity"),
        ("test_tokenizer.py", "Byte-Level Regex BPE 100% Lossless Round-Trip"),
        ("test_liquid_ode.py", "Module 1: Pratibha Liquid ODE Semi-Implicit Euler"),
        ("test_system2_attractor.py", "Module 2: System-2 Latent Predictive Attractor"),
        ("test_ramanujan_memory.py", "Module 3: Madhava-Ramanujan Holographic Memory"),
        ("test_nyaya_logic.py", "Module 4: Navya-Nyaya Delimiters & Badha Gate"),
        ("test_active_inference.py", "Module 5: Active Inference Free Energy (F_t)"),
        ("test_paninian_svd.py", "Module 6: Paninian SVD Synaptogenesis Engine"),
        ("test_model.py", "Unified SUTRA-X Cognitive Neural Engine Stack"),
        ("test_trainer.py", "Sovereign Scratch Training & Lossless Checkpoint"),
        ("test_generator.py", "Module 12: Standalone Inference & Generator Engine")
    ]

    all_passed = True
    start_all = time.time()
    n_tests = len(test_files)

    for idx, (filename, description) in enumerate(test_files, 1):
        test_path = os.path.join(PROJECT_ROOT, "tests", filename)
        if not os.path.exists(test_path):
            print(f"[{idx:02d}/{n_tests:02d}] [MISSING] {filename} - {description}")
            all_passed = False
            continue

        cmd = [sys.executable, "-u", test_path]
        t0 = time.time()
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60
            )
            elapsed = time.time() - t0
            if result.returncode == 0:
                print(f"[{idx:02d}/{n_tests:02d}] [PASSED] ({elapsed:.2f}s) {filename} - {description}")
            else:
                print(f"[{idx:02d}/{n_tests:02d}] [FAILED] ({elapsed:.2f}s) {filename} - {description}")
                print(f"         Error Output:\n{result.stderr.strip()[:300]}")
                all_passed = False
        except subprocess.TimeoutExpired:
            print(f"[{idx:02d}/{n_tests:02d}] [TIMEOUT] {filename} exceeded 60s limit")
            all_passed = False
        except Exception as e:
            print(f"[{idx:02d}/{n_tests:02d}] [ERROR] {filename}: {e}")
            all_passed = False

    total_time = time.time() - start_all
    print("-" * 70)
    if all_passed:
        print(f"[EXECUTIVE SUMMARY] ALL {n_tests} ARCHITECTURAL AUDITS PASSED CLEANLY! ({total_time:.2f}s)")
    else:
        print(f"[EXECUTIVE SUMMARY] SOME AUDITS FAILED! Review logs above.")
    print("=" * 70 + "\n")
    return all_passed


def train_pipeline(
    data_path: str = DEFAULT_DATA_PATH,
    weights_path: str = DEFAULT_WEIGHTS_PATH,
    tokenizer_path: str = DEFAULT_TOKENIZER_PATH,
    vocab_size: int = 1024,
    epochs: int = 5,
    learning_rate: float = 1e-3,
    seq_len: int = 64,
    batch_size: int = 4,
    max_steps_per_epoch: Optional[int] = None,
    resume: bool = False,
    device: str = "auto"
):
    """
    Executes the end-to-end training pipeline:
    1. Ingests raw text corpus.
    2. Builds sovereign BPE tokenizer from scratch.
    3. Trains SUTRA-X v2.0 neural engine minimizing Free Energy F_t.
    4. Triggers autonomous Paninian Synaptogenesis.
    5. Serializes final weights and tokenizer to disk.
    """
    print("\n" + "=" * 70)
    print("  SUTRA-X v2.0: SOVEREIGN SCRATCH TRAINING PIPELINE")
    print("=" * 70)

    if not os.path.exists(data_path):
        print(f"[ERROR] Corpus file not found at {data_path}!")
        sys.exit(1)

    with open(data_path, "r", encoding="utf-8") as f:
        corpus = f.read()

    print(f"[*] Ingested Corpus: {data_path} ({len(corpus)} characters)")

    # Clean slate if from scratch
    if not resume:
        for p in [weights_path, weights_path.replace(".npz", "_best.npz") if weights_path.endswith(".npz") else weights_path + "_best.npz"]:
            if os.path.exists(p):
                try:
                    os.remove(p)
                    print(f"[*] Clean slate: Purged old checkpoint {os.path.basename(p)}")
                except Exception:
                    pass

    # Step 1: Autonomous Scratch BPE Tokenizer Training / Loading
    tokenizer = SutraXTokenizer(vocab_size=vocab_size)
    if resume and os.path.exists(tokenizer_path):
        print(f"[*] Preserving and loading existing tokenizer dictionary: {tokenizer_path}")
        tokenizer.load(tokenizer_path)
    else:
        print(f"[*] Training Byte-Level Regex BPE Tokenizer (Vocab Target: {vocab_size})...")
        tokenizer.train(corpus, verbose=False)
        tokenizer.save(tokenizer_path)

    # Step 2: Initialize Sovereign SUTRA-X Model
    resolved_vocab_size = tokenizer.vocab_size
    cfg = SutraXConfig(
        dim=128,
        n_layers=4,
        vocab_size=resolved_vocab_size,
        learning_rate=learning_rate
    )

    resolved_device = "cpu"
    if device in ("cuda", "auto"):
        if HAS_TORCH and torch.cuda.is_available():
            resolved_device = "cuda"
        elif device == "cuda":
            print("[WARNING] CUDA requested but not available. Falling back to CPU.")
            resolved_device = "cpu"

    if resolved_device == "cuda" and HAS_TORCH:
        model = SutraXModelPyTorch(cfg)
        trainer = SutraXTrainerPyTorch(model, learning_rate=learning_rate, device="cuda")
        print(f"[*] Initialized SUTRA-X v2.0 PyTorch Engine on CUDA GPU (Tesla T4)")
    else:
        model = SutraXModelNumPy(cfg)
        trainer = SutraXTrainerNumPy(model, learning_rate=learning_rate)
        print(f"[*] Initialized SUTRA-X v2.0 Sovereign NumPy Engine on CPU")

    print(f"    Architecture: d={cfg.dim}, Layers={cfg.n_layers}, Vocab={cfg.vocab_size}, Device={resolved_device}")

    # Step 3: Dataset Chunking
    dataset = SutraXDataset(corpus, tokenizer=tokenizer, seq_len=seq_len, batch_size=batch_size)
    print(f"[*] Prepared Dataset: {dataset.num_samples} sequences, {len(dataset)} batches per epoch.")

    # Step 4: Training Engine Execution
    if resume:
        best_candidate = weights_path.replace(".npz", "_best.npz") if weights_path.endswith(".npz") else weights_path + "_best.npz"
        load_path = best_candidate if os.path.exists(best_candidate) else weights_path
        if os.path.exists(load_path):
            print(f"[*] Resuming optimization from peak optimum checkpoint: {load_path}")
            trainer.load_checkpoint(load_path)
        else:
            print(f"[!] Resume requested but checkpoint not found at {load_path}. Starting fresh.")

    trainer.fit(
        dataset,
        epochs=epochs,
        max_steps_per_epoch=max_steps_per_epoch,
        verbose=True,
        checkpoint_path=weights_path,
        is_resume=resume
    )

    # Step 5: Save Weights Checkpoint (Ensures master checkpoint matches peak locked optimum)
    trainer.save_checkpoint(weights_path)

    print("-" * 70)
    print(f"[SUCCESS] SUTRA-X v2.0 successfully trained from scratch!")
    print(f"          - Tokenizer Dictionary : {tokenizer_path}")
    print(f"          - Master Brain Weights : {weights_path}")
    print("=" * 70 + "\n")


def eval_pipeline(
    data_path: str = DEFAULT_DATA_PATH,
    weights_path: str = DEFAULT_WEIGHTS_PATH,
    tokenizer_path: str = DEFAULT_TOKENIZER_PATH,
    seq_len: int = 64,
    batch_size: int = 4
):
    """
    Evaluates a saved checkpoint on the benchmark corpus.
    """
    print("\n" + "=" * 70)
    print("  SUTRA-X v2.0: MODEL EVALUATION BENCHMARK")
    print("=" * 70)

    if not os.path.exists(weights_path):
        print(f"[ERROR] Weights checkpoint not found at {weights_path}! Run --train first.")
        sys.exit(1)

    if not os.path.exists(tokenizer_path):
        print(f"[ERROR] Tokenizer dictionary not found at {tokenizer_path}! Run --train first.")
        sys.exit(1)

    # Load Tokenizer
    tokenizer = SutraXTokenizer()
    tokenizer.load(tokenizer_path)

    # Load Model
    cfg = SutraXConfig(dim=128, n_layers=4, vocab_size=tokenizer.vocab_size)
    model = SutraXModelNumPy(cfg)
    trainer = SutraXTrainerNumPy(model)
    trainer.load_checkpoint(weights_path)

    with open(data_path, "r", encoding="utf-8") as f:
        corpus = f.read()

    dataset = SutraXDataset(corpus, tokenizer=tokenizer, seq_len=seq_len, batch_size=batch_size)

    total_nll = 0.0
    total_dkl = 0.0
    num_batches = 0

    print(f"[*] Evaluating on {dataset.num_samples} sequences...")
    for x_b, y_b in dataset.iterate_batches(shuffle=False):
        all_logits, states = model.forward(x_b, apply_badha=False)
        flat_logits = all_logits.reshape(-1, cfg.vocab_size)
        flat_targets = y_b.reshape(-1)

        max_l = np.max(flat_logits, axis=-1, keepdims=True)
        exp_l = np.exp(flat_logits - max_l)
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
        N = flat_targets.shape[0]
        nll = -float(np.mean(np.log(probs[np.arange(N), flat_targets] + 1e-12)))

        final_l_state = states[-1]
        h_rec = final_l_state["h_prev"]
        S_rec = final_l_state["mrhc_history"][0]
        q_final = h_rec @ model.layers[-1].attractor.W_Q
        mu_p = np.einsum("bij,bj->bi", S_rec, q_final)
        mu_q = h_rec @ model.layers[-1].attractor.W_mu_q + model.layers[-1].attractor.b_mu_q
        log_sig = np.zeros_like(mu_q)
        d_kl = model.active_inf.gaussian_kl_divergence(mu_q, log_sig, mu_p, log_sig)

        total_nll += nll
        total_dkl += d_kl
        num_batches += 1
        if num_batches >= 20:
            break

    avg_nll = total_nll / max(1, num_batches)
    avg_dkl = total_dkl / max(1, num_batches)
    ppl = math.exp(min(20.0, avg_nll))

    print("-" * 70)
    print(f"[*] Evaluation Results:")
    print(f"    - NLL Observation Loss : {avg_nll:.4f}")
    print(f"    - Perplexity (PPL)     : {ppl:.2f}")
    print(f"    - Epistemic Surprise   : {avg_dkl:.4f}")
    print(f"    - Active Nyaya Rules   : {len(model.nyaya.rules)} Sutras")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="SUTRA-X v2.0 Master Pipeline Orchestrator (Founder & Sovereign Authority: Akash Ji)",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument("--train", action="store_true", help="Execute sovereign from-scratch training pipeline")
    parser.add_argument("--eval", action="store_true", help="Evaluate trained checkpoint on benchmark dataset")
    parser.add_argument("--test", action="store_true", help="Execute complete automated verification audit across tests/")

    parser.add_argument("--data", type=str, default=DEFAULT_DATA_PATH, help="Path to text corpus dataset")
    parser.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS_PATH, help="Path to weights checkpoint (.npz)")
    parser.add_argument("--tokenizer", type=str, default=DEFAULT_TOKENIZER_PATH, help="Path to tokenizer JSON file")

    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Optimization learning rate")
    parser.add_argument("--vocab-size", type=int, default=1024, help="Target vocabulary capacity")
    parser.add_argument("--seq-len", type=int, default=64, help="Sequence context length")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--max-steps", type=int, default=None, help="Maximum training steps per epoch")
    parser.add_argument("--resume", action="store_true", help="Resume optimization from existing checkpoint")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Hardware substrate: auto, cuda, or cpu")

    args = parser.parse_args()

    if args.test:
        success = run_tests()
        sys.exit(0 if success else 1)

    if args.train:
        train_pipeline(
            data_path=args.data,
            weights_path=args.weights,
            tokenizer_path=args.tokenizer,
            vocab_size=args.vocab_size,
            epochs=args.epochs,
            learning_rate=args.lr,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            max_steps_per_epoch=args.max_steps,
            resume=args.resume,
            device=args.device
        )
        sys.exit(0)

    if args.eval:
        eval_pipeline(
            data_path=args.data,
            weights_path=args.weights,
            tokenizer_path=args.tokenizer,
            seq_len=args.seq_len,
            batch_size=args.batch_size
        )
        sys.exit(0)

    # If no flags provided, display help and quick options
    parser.print_help()


if __name__ == "__main__":
    main()
