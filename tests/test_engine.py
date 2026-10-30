"""
================================================================================
TEST SUITE: SUTRA-X MASTER COGNITIVE ENGINE AUDIT (TESTS/TEST_ENGINE.PY)
Verifies Multi-Layer Stacking, Active Inference, Paninian SVD & Checkpointing
================================================================================
"""

import sys
import os
import tempfile
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from model.config import SutraXConfig
from model.engine import SutraXEngine

def test_master_cognitive_engine():
    print("=" * 70)
    print("  TEST SUITE: SUTRA-X MASTER COGNITIVE ENGINE AUDIT (ENGINE.PY)")
    print("=" * 70)

    cfg = SutraXConfig(dim=128, n_layers=4, vocab_size=512, k_rec=4)
    model = SutraXEngine(cfg)

    # --------------------------------------------------------------------------
    # Test 1: Structural Dimensions & Stack Depth
    # --------------------------------------------------------------------------
    print("[*] Running Test 1: Stack Structural & Dimensional Audit...")
    assert model.embedding.shape == (512, 128)
    assert model.lm_head.shape == (128, 512)
    assert len(model.layers) == 4
    assert model.Pi_v.shape == (128, 128)
    assert model.C_Sigma.shape == (128, 128)
    print(f"    -> Embedding Table       : {model.embedding.shape}")
    print(f"    -> Output LM Head        : {model.lm_head.shape}")
    print(f"    -> Cognitive Stack Depth : {len(model.layers)} Layers")
    print(f"    -> Initial Rule Count    : {len(model.rules)} Sutra")
    print("[*] Test 1 Passed: Structural dimensions verified.")

    # --------------------------------------------------------------------------
    # Test 2: Single-Step Forward Pass Across All 4 Layers
    # --------------------------------------------------------------------------
    print("[*] Running Test 2: Single-Step Forward Cognitive Pass Audit...")
    B = 2
    token_ids = np.array([10, 42], dtype=np.int32)
    states = model.init_model_state(B)

    logits, next_states, caches = model.forward_step(token_ids, states, apply_badha=True)
    assert logits.shape == (B, 512), f"Expected ({B}, 512), got {logits.shape}"
    assert not np.isnan(logits).any(), "NaN in logits!"
    assert not np.isinf(logits).any(), "Inf in logits!"
    assert len(next_states) == 4
    print(f"    -> Single-Step Logits Shape: {logits.shape} (Finite & Stable)")
    print("[*] Test 2 Passed: Single-step forward pass executed cleanly.")

    # --------------------------------------------------------------------------
    # Test 3: Multi-Token Sequence Rollout
    # --------------------------------------------------------------------------
    print("[*] Running Test 3: Multi-Token Sequence Rollout Audit...")
    T = 8
    seq_tokens = np.random.randint(0, 512, size=(B, T), dtype=np.int32)
    all_logits, final_states = model.forward(seq_tokens, apply_badha=True)

    assert all_logits.shape == (B, T, 512), f"Expected ({B}, {T}, 512), got {all_logits.shape}"
    assert not np.isnan(all_logits).any(), "NaN in sequence logits!"
    print(f"    -> Multi-Token Rollout Shape: {all_logits.shape} over {T} tokens")
    print("[*] Test 3 Passed: Multi-token sequence rollout verified.")

    # --------------------------------------------------------------------------
    # Test 4: Active Inference Free Energy & Epistemic Surprise
    # --------------------------------------------------------------------------
    print("[*] Running Test 4: Active Inference & Epistemic Surprise Audit...")
    targets = np.random.randint(0, 512, size=(B, T), dtype=np.int32)
    f_total, breakdown, triggered = model.evaluate_active_inference(seq_tokens, targets)

    assert f_total > 0.0, "Free Energy must be strictly positive"
    assert "d_kl" in breakdown
    assert "loss_ce" in breakdown
    print(f"    -> Total Free Energy F_t     : {f_total:.4f}")
    print(f"    -> Task Cross-Entropy Loss   : {breakdown['loss_ce']:.4f}")
    print(f"    -> Epistemic Surprise D_KL   : {breakdown['d_kl']:.4f}")
    print(f"    -> Synaptogenesis Triggered  : {triggered}")
    print("[*] Test 4 Passed: Active inference evaluated cleanly.")

    # --------------------------------------------------------------------------
    # Test 5: Autoregressive Token Generation
    # --------------------------------------------------------------------------
    print("[*] Running Test 5: Autoregressive Generation Audit...")
    prompt = [1, 50, 120]
    generated = model.generate(prompt_ids=prompt, max_new_tokens=16, temperature=0.7)
    assert len(generated) > len(prompt), "No new tokens generated!"
    print(f"    -> Prompt Tokens    : {prompt}")
    print(f"    -> Generated Tokens : {generated} (Total Length: {len(generated)})")
    print("[*] Test 5 Passed: Autoregressive generation executed cleanly.")

    # --------------------------------------------------------------------------
    # Test 6: Lossless Checkpoint Save & Load Round-Trip
    # --------------------------------------------------------------------------
    print("[*] Running Test 6: Lossless Checkpoint Serialization Round-Trip Audit...")
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        ckpt_path = tmp.name

    try:
        model.save_to_npz(ckpt_path, step_count=42)
        model_restored = SutraXEngine(cfg)
        restored_step = model_restored.load_from_npz(ckpt_path)

        assert restored_step == 42, f"Step count mismatch: {restored_step} != 42"
        assert np.array_equal(model.embedding, model_restored.embedding), "Embedding mismatch!"
        assert np.array_equal(model.lm_head, model_restored.lm_head), "LM head mismatch!"
        assert np.array_equal(model.Pi_v, model_restored.Pi_v), "Pi_v mismatch!"
        assert len(model.rules) == len(model_restored.rules), "Rules count mismatch!"
        for l in range(cfg.n_layers):
            assert np.array_equal(model.layers[l].W_Q, model_restored.layers[l].W_Q), f"Layer {l} W_Q mismatch!"
            assert np.array_equal(model.layers[l].W_in, model_restored.layers[l].W_in), f"Layer {l} W_in mismatch!"
        print("    -> Checkpoint Round-Trip: 100% Bit-Identical Precision Verified.")
    finally:
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)
    print("[*] Test 6 Passed: Lossless checkpoint serialization verified.")

    print("\n" + "=" * 70)
    print("  [SUCCESS] SUTRA-X MASTER COGNITIVE ENGINE 100% OPERATIONAL!")
    print("=" * 70)

if __name__ == "__main__":
    test_master_cognitive_engine()

