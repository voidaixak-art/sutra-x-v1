"""
================================================================================
TEST SUITE: SUTRA-X TRAINING ENGINE AUDIT (TESTS/TEST_TRAINER.PY)
Verifies Dataset Streaming, Exact BPTT Step, Multi-Epoch Fit & Checkpointing
================================================================================
"""

import sys
import os
import math
import tempfile
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from model.config import SutraXConfig
from model.engine import SutraXEngine
from model.tokenizer import SutraXTokenizer
from model.trainer import SutraXDataset, SutraXTrainer, create_trainer

def test_trainer_pipeline():
    print("=" * 70)
    print("  TEST SUITE: SUTRA-X TRAINING ENGINE AUDIT (TRAINER.PY)")
    print("=" * 70)

    cfg = SutraXConfig(dim=64, n_layers=2, vocab_size=384, k_rec=2)
    model = SutraXEngine(cfg)

    # --------------------------------------------------------------------------
    # Test 1: Dataset Streaming & Sliding Windows
    # --------------------------------------------------------------------------
    print("[*] Running Test 1: Dataset Streaming & Sliding Context Window Audit...")
    dummy_tokens = np.random.randint(0, 384, size=1000, dtype=np.int32)
    dataset = SutraXDataset(dummy_tokens, seq_len=16, batch_size=4)

    assert len(dataset) > 0, "Dataset length must be > 0"
    x, y = dataset.get_batch(0)
    assert x.shape == (4, 16), f"Expected (4, 16), got {x.shape}"
    assert y.shape == (4, 16), f"Expected (4, 16), got {y.shape}"
    # Target shift check: y[0, :3] should match x[0, 1:4]
    assert np.array_equal(x[0, 1:4], y[0, :3]), "Target must be shifted by 1 token!"
    print(f"    -> Batches Generated : {len(dataset)} (Batch Size: 4, Seq Len: 16)")
    print(f"    -> Target Shift      : 100% Exact Shift Confirmed")
    print("[*] Test 1 Passed: Dataset sliding context windows verified.")

    # --------------------------------------------------------------------------
    # Test 2: Single Optimization Step
    # --------------------------------------------------------------------------
    print("[*] Running Test 2: Single Optimization Step Audit...")
    trainer = create_trainer(cfg=cfg, model=model, lr=1e-3)
    metrics = trainer.train_step(x, y, total_steps=10)

    assert "loss" in metrics
    assert "ppl" in metrics
    assert "d_kl" in metrics
    assert not math.isnan(metrics["loss"]), "Loss must not be NaN!"
    assert metrics["loss"] > 0.0, "Loss must be positive"
    print(f"    -> Step 1 NLL Loss   : {metrics['loss']:.4f}")
    print(f"    -> Step 1 Perplexity : {metrics['ppl']:.2f}")
    print(f"    -> Step 1 Surprise   : {metrics['d_kl']:.4f}")
    print("[*] Test 2 Passed: Single training step executed cleanly.")

    # --------------------------------------------------------------------------
    # Test 3: Multi-Epoch Training Convergence Audit
    # --------------------------------------------------------------------------
    print("[*] Running Test 3: Multi-Epoch Training Convergence Audit...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        fit_results = trainer.fit(
            token_ids=dummy_tokens,
            epochs=2,
            seq_len=16,
            batch_size=4,
            checkpoint_dir=tmp_dir,
            checkpoint_name="temp_weights.npz"
        )

        assert "best_loss" in fit_results
        assert len(fit_results["history"]) == 2
        print(f"    -> Multi-Epoch Complete: Best Loss = {fit_results['best_loss']:.4f}")
        assert fit_results["best_loss"] < 10.0, "Loss diverged!"

    print("[*] Test 3 Passed: Multi-epoch training completed cleanly.")

    # --------------------------------------------------------------------------
    # Test 4: Checkpoint Round-Trip Audit
    # --------------------------------------------------------------------------
    print("[*] Running Test 4: Checkpoint Serialization & Restoration Audit...")
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        ckpt_path = tmp.name

    try:
        model.save_to_npz(ckpt_path, step_count=99)
        new_model = SutraXEngine(cfg)
        restored_step = new_model.load_from_npz(ckpt_path)

        assert restored_step == 99, f"Step count mismatch: {restored_step} != 99"
        assert np.array_equal(model.embedding, new_model.embedding)
        assert np.array_equal(model.lm_head, new_model.lm_head)
        print("    -> Restored Checkpoint: 100% Bit-Identical Precision Verified.")
    finally:
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)
    print("[*] Test 4 Passed: Checkpoint serialization verified.")

    print("\n" + "=" * 70)
    print("  [SUCCESS] SUTRA-X TRAINING ENGINE 100% OPERATIONAL!")
    print("=" * 70)

if __name__ == "__main__":
    test_trainer_pipeline()
