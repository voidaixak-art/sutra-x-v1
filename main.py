"""
================================================================================
SUTRA-X v2.0: MASTER PIPELINE ORCHESTRATOR & EXECUTIVE CLI (MAIN.PY)
Automating Sovereign Scratch Training, Model Evaluation, and Architectural Audits
================================================================================
Founder & Sovereign Authority: Akash Ji
Design Standard: Zero Chat Monolith Clutter | Single Orchestrator Control
================================================================================
CLI Subcommands & Flags:
    --train       : Executes full from-scratch tokenizer and model training.
    --eval        : Evaluates trained checkpoint on corpus/benchmark.
    --generate    : Generates continuation for prompt provided via --prompt.
    --interactive : Launches interactive terminal reasoning session.
    --test        : Executes complete automated verification audit across all tests/.
    --data        : Path to corpus dataset (defaults to data/sutra_master_corpus.txt).
    --weights     : Path to model weights checkpoint (defaults to knowledge/sutra_weights.npz).
    --epochs      : Number of training epochs (default: 5).
    --lr          : Peak learning rate (default: 0.0003).
    --vocab-size  : Target BPE vocabulary size (default: 512).
    --batch-size  : Batch size for training (default: 4).
    --seq-len     : Context sequence window length (default: 64).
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

from model.config import SutraXConfig
from model.tokenizer import SutraXTokenizer
from model.cell import SutraXCell
from model.engine import SutraXEngine
from model.trainer import SutraXDataset, SutraXTrainer, create_trainer
from model.generator import SutraXGenerator

DEFAULT_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "sutra_master_corpus.txt")
DEFAULT_WEIGHTS_PATH = os.path.join(PROJECT_ROOT, "knowledge", "sutra_weights.npz")
DEFAULT_BEST_WEIGHTS_PATH = os.path.join(PROJECT_ROOT, "knowledge", "sutra_weights_best.npz")
DEFAULT_TOKENIZER_PATH = os.path.join(PROJECT_ROOT, "knowledge", "sutra_tokenizer.json")


def run_tests() -> bool:
    """
    Executes all dedicated architectural test suites in tests/ and produces an executive report.
    """
    print("\n" + "=" * 70)
    print("  SUTRA-X v2.0: COMPLETE ARCHITECTURAL VERIFICATION AUDIT")
    print("=" * 70)

    test_files = [
        ("test_config.py", "Configuration Invariants & Dimensional Boundary Guardrails"),
        ("test_cell.py", "Master Cognitive Cell: Liquid ODE, Ramanujan Memory & Badha Gate"),
        ("test_engine.py", "Cognitive Stack, Active Inference & Paninian SVD Synaptogenesis"),
        ("test_trainer.py", "Sovereign Scratch Trainer, Exact BPTT & 2-Phase Warmup"),
        ("test_generator.py", "Sampling Strategies, UTF-8 Streaming & Generation Runtime")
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
    vocab_size: int = 512,
    epochs: int = 5,
    learning_rate: float = 3e-4,
    seq_len: int = 64,
    batch_size: int = 4,
    n_layers: int = 6
) -> None:
    """
    Executes the end-to-end sovereign training pipeline:
    1. Ingests raw text corpus.
    2. Builds/loads sovereign BPE tokenizer.
    3. Initializes SUTRA-X Master Cognitive Stack.
    4. Trains neural engine minimizing Free Energy F_t with 2-Phase synaptogenesis.
    5. Serializes weights to knowledge/ directory.
    """
    print("\n" + "=" * 70)
    print("  SUTRA-X v2.0: SOVEREIGN SCRATCH TRAINING PIPELINE")
    print("=" * 70)

    # Fallback to benchmark dataset if master corpus path does not exist
    if not os.path.exists(data_path):
        benchmark_path = os.path.join(PROJECT_ROOT, "data", "sutra_benchmark.txt")
        if os.path.exists(benchmark_path):
            print(f"[*] Primary corpus not found at {data_path}. Falling back to benchmark: {benchmark_path}")
            data_path = benchmark_path
        else:
            raise FileNotFoundError(f"Corpus dataset not found at {data_path}!")

    print(f"[*] Ingesting training corpus from: {data_path}")
    with open(data_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    print(f"    -> Raw Corpus Size: {len(raw_text):,} characters ({len(raw_text.encode('utf-8')):,} bytes)")

    # 1. Sovereign BPE Tokenizer
    tokenizer = SutraXTokenizer()
    if os.path.exists(tokenizer_path):
        print(f"[*] Loading existing tokenizer from {tokenizer_path}...")
        tokenizer.load(tokenizer_path)
    else:
        print(f"[*] Building fresh BPE tokenizer with vocabulary size = {vocab_size}...")
        tokenizer.train_from_text(raw_text, target_vocab_size=vocab_size)
        tokenizer.save(tokenizer_path)
        print(f"[SUCCESS] Tokenizer trained and saved to {tokenizer_path}!")

    print(f"[*] Tokenizing corpus...")
    token_ids = np.array(tokenizer.encode(raw_text), dtype=np.int32)
    print(f"    -> Total Encoded Tokens: {len(token_ids):,}")

    # 2. Configure and Instantiate SUTRA-X Engine
    cfg = SutraXConfig(
        dim=128,
        n_layers=n_layers,
        vocab_size=tokenizer.vocab_size,
        lr=learning_rate
    )
    print(f"[*] Initializing SUTRA-X Engine with {n_layers} Deep Master Cognitive Layers...")
    model = SutraXEngine(cfg)

    # Check if existing weights should be resumed
    if os.path.exists(weights_path):
        print(f"[*] Resuming from existing weights checkpoint at {weights_path}...")
        step = model.load_from_npz(weights_path)
        print(f"    -> Restored Step Count: {step}")

    # 3. Instantiate Trainer
    trainer = create_trainer(
        cfg=cfg,
        model=model,
        tokenizer=tokenizer,
        lr=learning_rate
    )

    # 4. Train Model
    checkpoint_dir = os.path.dirname(os.path.abspath(weights_path))
    checkpoint_name = os.path.basename(weights_path)

    trainer.fit(
        token_ids=token_ids,
        epochs=epochs,
        seq_len=seq_len,
        batch_size=batch_size,
        checkpoint_dir=checkpoint_dir,
        checkpoint_name=checkpoint_name
    )


def eval_pipeline(
    data_path: str = DEFAULT_DATA_PATH,
    weights_path: str = DEFAULT_WEIGHTS_PATH,
    tokenizer_path: str = DEFAULT_TOKENIZER_PATH
) -> None:
    """Evaluates trained model perplexity and Free Energy on benchmark dataset."""
    print("\n" + "=" * 70)
    print("  SUTRA-X v2.0: MODEL EVALUATION & PERPLEXITY BENCHMARK")
    print("=" * 70)

    if not os.path.exists(weights_path):
        if os.path.exists(DEFAULT_BEST_WEIGHTS_PATH):
            weights_path = DEFAULT_BEST_WEIGHTS_PATH
        else:
            raise FileNotFoundError(f"Weights checkpoint not found at {weights_path}! Train first.")

    tokenizer = SutraXTokenizer()
    tokenizer.load(tokenizer_path)

    data_dict = np.load(weights_path, allow_pickle=True)
    layer_indices = [int(k.split("_")[1]) for k in data_dict.keys() if k.startswith("l_") and k.endswith("_W_in")]
    detected_layers = max(layer_indices) + 1 if layer_indices else 4
    print(f"[*] Detected {detected_layers} Cognitive Layers from checkpoint.")

    cfg = SutraXConfig(dim=128, n_layers=detected_layers, vocab_size=tokenizer.vocab_size)
    model = SutraXEngine(cfg)
    step = model.load_from_npz(weights_path)
    print(f"[*] Restored model checkpoint from {weights_path} (Trained Steps: {step})")

    with open(data_path, "r", encoding="utf-8") as f:
        eval_text = f.read()

    tokens = np.array(tokenizer.encode(eval_text), dtype=np.int32)
    dataset = SutraXDataset(tokens, seq_len=64, batch_size=4)

    losses = []
    dkls = []
    print(f"[*] Evaluating over {len(dataset)} context batches...")

    for b in range(len(dataset)):
        x, y = dataset.get_batch(b)
        f_total, breakdown, _ = model.evaluate_active_inference(x, y)
        losses.append(breakdown["loss_ce"])
        dkls.append(breakdown["d_kl"])

    mean_loss = float(np.mean(losses))
    mean_ppl = float(math.exp(min(mean_loss, 10.0)))
    mean_dkl = float(np.mean(dkls))

    print("-" * 70)
    print(f"  [BENCHMARK RESULTS]")
    print(f"  Cross-Entropy NLL Loss : {mean_loss:.4f}")
    print(f"  Perplexity (PPL)       : {mean_ppl:.2f}")
    print(f"  Epistemic Surprise D_KL: {mean_dkl:.4f}")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="SUTRA-X v2.0 Sovereign AI CLI Orchestrator")
    parser.add_argument("--test", action="store_true", help="Run automated architectural test suites")
    parser.add_argument("--train", action="store_true", help="Run end-to-end scratch training pipeline")
    parser.add_argument("--eval", action="store_true", help="Evaluate model perplexity on benchmark")
    parser.add_argument("--generate", action="store_true", help="Generate continuation for prompt")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive terminal session")

    parser.add_argument("--prompt", type=str, default="Who is Akash Gautam?", help="Prompt for generation")
    parser.add_argument("--data", type=str, default=DEFAULT_DATA_PATH, help="Path to corpus text file")
    parser.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS_PATH, help="Path to checkpoint weights")
    parser.add_argument("--tokenizer", type=str, default=DEFAULT_TOKENIZER_PATH, help="Path to tokenizer json")

    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--layers", "--n-layers", dest="n_layers", type=int, default=6, help="Number of cognitive layers (default: 6)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate")
    parser.add_argument("--vocab-size", type=int, default=512, help="BPE vocabulary size")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--seq-len", type=int, default=64, help="Context sequence length")
    parser.add_argument("--max-tokens", type=int, default=48, help="Max new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")

    args = parser.parse_args()

    if args.test:
        success = run_tests()
        sys.exit(0 if success else 1)

    elif args.train:
        train_pipeline(
            data_path=args.data,
            weights_path=args.weights,
            tokenizer_path=args.tokenizer,
            vocab_size=args.vocab_size,
            epochs=args.epochs,
            learning_rate=args.lr,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            n_layers=args.n_layers
        )

    elif args.eval:
        eval_pipeline(
            data_path=args.data,
            weights_path=args.weights,
            tokenizer_path=args.tokenizer
        )

    elif args.generate:
        generator = SutraXGenerator(
            weights_path=args.weights if os.path.exists(args.weights) else DEFAULT_BEST_WEIGHTS_PATH,
            tokenizer_path=args.tokenizer
        )
        print(f"\n[*] Prompt: {args.prompt}")
        output = generator.generate(
            prompt=args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            stream=True
        )

    elif args.interactive:
        generator = SutraXGenerator(
            weights_path=args.weights if os.path.exists(args.weights) else DEFAULT_BEST_WEIGHTS_PATH,
            tokenizer_path=args.tokenizer
        )
        generator.interactive_session()

    else:
        # Default: if no flag given, run tests
        run_tests()


if __name__ == "__main__":
    main()

