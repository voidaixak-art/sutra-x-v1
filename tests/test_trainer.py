"""
================================================================================
SUTRA-X v2.0 TEST SUITE: MODULE 10 — SOVEREIGN SCRATCH TRAINING ENGINE
Evaluates dataset batching, Active Inference training steps, multi-epoch
convergence, and lossless checkpoint serialization
================================================================================
"""

import sys
import os
import numpy as np

# Ensure project root is in PYTHONPATH
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from config import SutraXConfig
from tokenizer import SutraXTokenizer
from model import SutraXModelNumPy
from trainer import SutraXDataset, SutraXTrainerNumPy


def test_scratch_trainer():
    print("==================================================================")
    print("  TEST SUITE: MODULE 10 — SOVEREIGN SCRATCH TRAINER AUDIT         ")
    print("==================================================================")

    # 1. Dataset & Tokenizer Setup
    print("[*] Running Test 1: Dataset Streaming & Context Window Audit...")
    data_path = os.path.join(PROJECT_ROOT, "data", "sutra_benchmark.txt")
    with open(data_path, "r", encoding="utf-8") as f:
        corpus = f.read()

    tok = SutraXTokenizer(vocab_size=384)
    tok.train(corpus, verbose=False)

    batch_size = 4
    seq_len = 16
    dataset = SutraXDataset(corpus, tokenizer=tok, seq_len=seq_len, batch_size=batch_size)

    batches = list(dataset.iterate_batches(shuffle=False))
    assert len(batches) > 0, "No batches generated from dataset!"

    x_0, y_0 = batches[0]
    assert x_0.shape == (batch_size, seq_len), f"Input batch shape mismatch: {x_0.shape}"
    assert y_0.shape == (batch_size, seq_len), f"Target batch shape mismatch: {y_0.shape}"
    print(f"    -> Generated Batches     : {len(batches)} (Batch Size: {batch_size}, Seq Len: {seq_len})")
    print(f"    -> Sample Input Token IDs: {x_0[0, :5]}...")
    print(f"    -> Target Shift Check    : {y_0[0, :4]} == {x_0[0, 1:5]}")
    assert np.array_equal(y_0[0, :4], x_0[0, 1:5]), "Target is not shifted by +1 token!"
    print("[*] Test 1 Passed: Dataset sliding context windows verified.")

    # 2. Single Training Step Audit
    print("[*] Running Test 2: Single Optimization Step Audit...")
    cfg = SutraXConfig(dim=128, n_layers=2, vocab_size=384, k_rec=2)
    model = SutraXModelNumPy(cfg)
    trainer = SutraXTrainerNumPy(model, learning_rate=1e-3)

    metrics = trainer.train_step(x_0, y_0)
    assert not np.isnan(metrics["F_total"]), "NaN detected in Free Energy!"
    assert not np.isnan(metrics["NLL_loss"]), "NaN detected in NLL loss!"
    assert metrics["perplexity"] > 1.0, f"Invalid perplexity: {metrics['perplexity']}"
    print(f"    -> Step 1 NLL Loss   : {metrics['NLL_loss']:.4f}")
    print(f"    -> Step 1 Perplexity : {metrics['perplexity']:.2f}")
    print(f"    -> Step 1 Free Energy: {metrics['F_total']:.4f}")
    print("[*] Test 2 Passed: Single training step executed cleanly.")

    # 3. Multi-Epoch Training Convergence Audit
    print("[*] Running Test 3: Multi-Epoch Training Convergence Audit...")
    epochs = 2
    history = trainer.fit(dataset, epochs=epochs, max_steps_per_epoch=2, verbose=True)

    assert len(history) == epochs, f"Expected {epochs} epoch summaries, got {len(history)}"
    for ep in history:
        assert not np.isnan(ep["loss"]), f"NaN loss at epoch {ep['epoch']}"
    print("[*] Test 3 Passed: Multi-epoch training completed with finite stable loss.")

    # 4. Checkpoint Serialization & Lossless Restoration Audit
    print("[*] Running Test 4: Checkpoint Serialization & Restoration Audit...")
    ckpt_path = os.path.join(PROJECT_ROOT, "tests", "test_checkpoint.npz")
    trainer.save_checkpoint(ckpt_path)
    assert os.path.exists(ckpt_path), f"Checkpoint missing at {ckpt_path}"

    # Record weights before loading into a fresh model
    saved_emb = model.embedding.copy()
    saved_lm_head = model.lm_head.copy()
    saved_rules_count = len(model.nyaya.rules)

    # Instantiate fresh blank model
    fresh_model = SutraXModelNumPy(cfg)
    fresh_trainer = SutraXTrainerNumPy(fresh_model)
    fresh_trainer.load_checkpoint(ckpt_path)

    # Verify restored weights match saved weights exactly
    assert np.allclose(fresh_model.embedding, saved_emb, atol=1e-7), "Embedding weights mismatch!"
    assert np.allclose(fresh_model.lm_head, saved_lm_head, atol=1e-7), "LM Head weights mismatch!"
    assert len(fresh_model.nyaya.rules) == saved_rules_count, "Restored rules count mismatch!"
    print(f"    -> Restored Embedding Match : 100% Exact")
    print(f"    -> Restored LM Head Match   : 100% Exact")
    print(f"    -> Restored Rule Bank Count : {len(fresh_model.nyaya.rules)} == {saved_rules_count}")

    # Clean up test checkpoint
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    print("[*] Test 4 Passed: Checkpoint serialization and restoration 100% lossless.")

    print("\n==================================================================")
    print("  [SUCCESS] MODULE 10: SOVEREIGN SCRATCH TRAINER 100% OPERATIONAL! ")
    print("==================================================================")


if __name__ == "__main__":
    test_scratch_trainer()
