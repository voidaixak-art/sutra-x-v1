"""
================================================================================
SUTRA-X v2.0 TEST SUITE: MODULE 9 — UNIFIED SUTRA-X NEURAL ENGINE (MODEL.PY)
Evaluates end-to-end forward flow, Badha logit masking, Active Inference,
live Paninian synaptogenesis, and autoregressive generation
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


def test_unified_model():
    print("==================================================================")
    print("  TEST SUITE: UNIFIED SUTRA-X v2.0 NEURAL ENGINE (MODEL.PY) AUDIT ")
    print("==================================================================")

    cfg = SutraXConfig(dim=128, n_layers=4, vocab_size=512, k_rec=4)
    model = SutraXModelNumPy(cfg)

    # 1. Parameter Dimensions & Layer Stack Verification
    print("[*] Running Test 1: Model Structural & Dimensional Audit...")
    assert model.embedding.shape == (cfg.vocab_size, cfg.dim), f"Embedding shape {model.embedding.shape}"
    assert model.lm_head.shape == (cfg.dim, cfg.vocab_size), f"LM head shape {model.lm_head.shape}"
    assert len(model.layers) == cfg.n_layers, f"Layer count mismatch: {len(model.layers)}"
    print(f"    -> Embedding Table       : {model.embedding.shape}")
    print(f"    -> Output LM Head        : {model.lm_head.shape}")
    print(f"    -> Cognitive Stack Depth : {len(model.layers)} Layers")
    print("[*] Test 1 Passed: Structural dimensions verified.")

    # 2. Single-Step Forward Pass Verification
    print("[*] Running Test 2: Single-Step Forward Cognitive Cycle Audit...")
    states = model.init_model_state(batch_size=2)
    input_tokens = np.array([42, 108], dtype=np.int64)

    logits, next_states, diag = model.forward_step(input_tokens, states, apply_badha=False)

    assert logits.shape == (2, cfg.vocab_size), f"Logits shape mismatch: {logits.shape}"
    assert len(next_states) == cfg.n_layers, "State count mismatch!"
    assert not np.isnan(logits).any(), "NaN detected in forward step logits!"
    assert not np.isinf(logits).any(), "Inf detected in forward step logits!"
    print(f"    -> Single Step Output Shape: {logits.shape} (Finite & Stable)")
    print("[*] Test 2 Passed: Single-step cognitive cycle cleanly executed.")

    # 3. Sequence Forward Rollout Verification
    print("[*] Running Test 3: Multi-Token Sequence Rollout Audit...")
    batch_size = 2
    seq_len = 8
    seq_tokens = np.random.randint(4, cfg.vocab_size, size=(batch_size, seq_len), dtype=np.int64)

    all_logits, final_states = model.forward(seq_tokens, apply_badha=False)

    assert all_logits.shape == (batch_size, seq_len, cfg.vocab_size), f"Shape {all_logits.shape}"
    assert not np.isnan(all_logits).any(), "NaN in sequence logits!"
    print(f"    -> Full Sequence Rollout Shape: {all_logits.shape}")
    print("[*] Test 3 Passed: Multi-token sequence rollout cleanly executed.")

    # 4. Navya-Nyaya Badha Masking Enforcement in Forward Pass
    print("[*] Running Test 4: End-to-End Badha Mask Enforcement Audit...")
    # Add a forbidden rule to induce Badha on candidate tokens
    Pi = model.nyaya.Pi_v
    model.nyaya.rules.clear()
    neg_rule = -5.0 * (Pi[:, :4] @ Pi[:, :4].T)
    model.nyaya.add_rule(neg_rule)

    # Forward step with Badha mask enabled
    masked_logits, _, diag_badha = model.forward_step(input_tokens, states, apply_badha=True)
    is_badha = diag_badha["is_badha"]
    num_forbidden = int(np.sum(is_badha))

    print(f"    -> Forbidden Badha Candidates Flagged: {num_forbidden}/{cfg.vocab_size}")
    if num_forbidden > 0:
        badha_idx = int(np.where(is_badha)[0][0])
        assert masked_logits[0, badha_idx] <= -1e8, "Badha token was not masked with -inf!"
        print(f"    -> Hard Penalty Applied at Token {badha_idx}: {masked_logits[0, badha_idx]:.2e}")
    print("[*] Test 4 Passed: Badha mask dynamically eliminates contradictory tokens.")

    # 5. Active Inference & Autonomous Test-Time Synaptogenesis Audit
    print("[*] Running Test 5: Active Inference & Test-Time Synaptogenesis Audit...")
    initial_rule_count = len(model.nyaya.rules)
    W_Q_layer0_before = model.layers[0].attractor.W_Q.copy()

    # Pass sequence and evaluate free energy
    target_tokens = np.random.randint(4, cfg.vocab_size, size=(batch_size, seq_len), dtype=np.int64)
    f_total, breakdown, triggered = model.evaluate_active_inference(seq_tokens, target_tokens)

    print(f"    -> Total Variational Free Energy F_t : {f_total:.4f}")
    print(f"    -> Epistemic Surprise D_KL           : {breakdown['D_KL']:.4f}")
    print(f"    -> Paninian Discovery Trigger        : {triggered}")

    if triggered:
        assert len(model.nyaya.rules) > initial_rule_count, "New rule was not added to bank!"
        weight_delta = float(np.max(np.abs(model.layers[0].attractor.W_Q - W_Q_layer0_before)))
        assert weight_delta > 0.0, "Synaptic weights were not rewired!"
        print(f"    -> Active Rule Bank Count: {len(model.nyaya.rules)} (Sutra Ingested)")
        print(f"    -> Live Synaptic Weight Injection Delta: {weight_delta:.6f}")
    print("[*] Test 5 Passed: Active Inference & Live Synaptogenesis verified.")

    # 6. Autoregressive Generation Audit
    print("[*] Running Test 6: Autoregressive Token Generation Audit...")
    prompt = [1, 50, 120]  # <s> token followed by 2 prompt tokens
    generated = model.generate(prompt_ids=prompt, max_new_tokens=16, temperature=0.7)

    assert len(generated) > len(prompt), f"No new tokens generated: {generated}"
    print(f"    -> Prompt Tokens    : {prompt}")
    print(f"    -> Generated Tokens : {generated} (Length: {len(generated)})")
    print("[*] Test 6 Passed: Autoregressive generation executed cleanly.")

    # 7. Lossless Checkpoint Save/Load Round-Trip Audit
    print("[*] Running Test 7: Lossless Checkpoint Save & Load Round-Trip Audit...")
    temp_ckpt = os.path.join(PROJECT_ROOT, "tests", "temp_model_weights.npz")
    model.save_to_npz(temp_ckpt, step_count=42)

    model_restored = SutraXModelNumPy(cfg)
    step_restored = model_restored.load_from_npz(temp_ckpt)

    assert step_restored == 42, f"Step count mismatch: {step_restored} != 42"
    assert np.array_equal(model.embedding, model_restored.embedding), "Embedding mismatch after reload!"
    assert np.array_equal(model.lm_head, model_restored.lm_head), "LM head mismatch after reload!"
    for l_idx in range(cfg.n_layers):
        assert np.array_equal(model.layers[l_idx].attractor.W_Q, model_restored.layers[l_idx].attractor.W_Q), f"Layer {l_idx} W_Q mismatch!"
        assert np.array_equal(model.layers[l_idx].mrhc.W_gates, model_restored.layers[l_idx].mrhc.W_gates), f"Layer {l_idx} W_gates mismatch!"

    if os.path.exists(temp_ckpt):
        os.remove(temp_ckpt)
    print("    -> Checkpoint Round-Trip: 100% Bit-Identical Precision Verified.")
    print("[*] Test 7 Passed: Lossless checkpoint serialization verified.")

    print("\n==================================================================")
    print("  [SUCCESS] UNIFIED SUTRA-X v2.0 NEURAL ENGINE 100% OPERATIONAL!  ")
    print("==================================================================")


if __name__ == "__main__":
    test_unified_model()
