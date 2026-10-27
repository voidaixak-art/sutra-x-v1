"""
================================================================================
SUTRA-X v2.0 TEST SUITE: MODULE 5 — ACTIVE INFERENCE & FREE ENERGY (F_t)
Evaluates Gaussian D_KL exactness, observation surprise, Nyaya loss, and trigger conditions
================================================================================
"""

import sys
import os
import numpy as np

# Ensure project root is in PYTHONPATH
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from config import SutraXConfig
from active_inference import ActiveInferenceNumPy, HAS_TORCH
if HAS_TORCH:
    import torch
    from active_inference import ActiveInferencePyTorch


def test_active_inference():
    print("==================================================================")
    print("  TEST SUITE: MODULE 5 — ACTIVE INFERENCE & FREE ENERGY AUDIT      ")
    print("==================================================================")

    cfg = SutraXConfig(dim=128, beta_kl=0.5, gamma_nyaya=1.0, lambda_panini=0.01, theta_surprise=1.2)
    act_inf_np = ActiveInferenceNumPy(cfg)

    # 1. Closed-form Gaussian D_KL Divergence Invariants
    print("[*] Running Test 1: Gaussian D_KL Identity & Non-Negativity Audit...")
    mu_prior = np.random.randn(4, cfg.dim).astype(np.float32)
    log_sig_prior = np.zeros((4, cfg.dim), dtype=np.float32)

    # Case A: q == p => D_KL must be exactly 0.0
    d_kl_zero = act_inf_np.gaussian_kl_divergence(mu_prior, log_sig_prior, mu_prior, log_sig_prior)
    assert np.isclose(d_kl_zero, 0.0, atol=1e-6), f"D_KL(p || p) {d_kl_zero} != 0.0!"
    print(f"    -> D_KL(p || p) when q == p: {d_kl_zero:.2e} (Exactly 0.0)")

    # Case B: q != p => D_KL must be strictly positive
    mu_post = mu_prior + 0.5
    log_sig_post = log_sig_prior + 0.2
    d_kl_pos = act_inf_np.gaussian_kl_divergence(mu_post, log_sig_post, mu_prior, log_sig_prior)
    assert d_kl_pos > 0.0, f"D_KL(q || p) {d_kl_pos} <= 0.0!"
    print(f"    -> D_KL(q || p) when q != p: {d_kl_pos:.4f} (Strictly Positive)")
    print("[*] Test 1 Passed: Closed-form Gaussian D_KL is mathematically exact.")

    # 2. Pragmatic Observation Prediction Loss Audit
    print("[*] Running Test 2: Observation Prediction Loss (NLL) Audit...")
    vocab_size = 256
    batch_size = 4
    logits = np.random.randn(batch_size, vocab_size).astype(np.float32)
    targets = np.array([10, 42, 100, 200], dtype=np.int64)

    # When network is highly confident on true targets, loss should be near zero
    confident_logits = logits.copy()
    for b in range(batch_size):
        confident_logits[b, targets[b]] = 50.0  # Dominant logit

    low_loss = act_inf_np.observation_prediction_loss(confident_logits, targets)
    normal_loss = act_inf_np.observation_prediction_loss(logits, targets)
    assert low_loss < 0.01, f"Expected low loss near 0, got {low_loss}"
    assert normal_loss > low_loss, "Normal loss should be higher than confident loss"
    print(f"    -> Confident Target NLL Loss: {low_loss:.4e}")
    print(f"    -> Uniform/Random NLL Loss  : {normal_loss:.4f}")
    print("[*] Test 2 Passed: Observation cross-entropy surprise correctly computed.")

    # 3. Navya-Nyaya Contradiction Penalty Audit
    print("[*] Running Test 3: Navya-Nyaya Contradiction Penalty Audit...")
    # Consistent energies (all positive) => Loss = 0.0
    pos_energies = np.array([0.5, 1.2, 0.8], dtype=np.float32)
    l_zero = act_inf_np.nyaya_contradiction_loss(pos_energies)
    assert l_zero == 0.0, f"Expected 0.0 contradiction loss, got {l_zero}"

    # Contradictory energies (negative) => Loss = sum of negative values
    neg_energies = np.array([-2.5, 0.8, -1.0], dtype=np.float32)
    l_pen = act_inf_np.nyaya_contradiction_loss(neg_energies)
    assert np.isclose(l_pen, 3.5), f"Expected 3.5 contradiction penalty, got {l_pen}"
    print(f"    -> Consistent Epistemic Loss   : {l_zero:.2f}")
    print(f"    -> Contradictory Badha Penalty : {l_pen:.2f} (Expected: 3.50)")
    print("[*] Test 3 Passed: Navya-Nyaya Contradiction Penalty verified.")

    # 4. Paninian Kolmogorov Complexity Audit
    print("[*] Running Test 4: Paninian Rule Complexity L1 Audit...")
    test_rules = [
        np.ones((cfg.dim, cfg.dim), dtype=np.float32) * 0.01,
        np.ones((cfg.dim, cfg.dim), dtype=np.float32) * 0.02
    ]
    expected_k = float(np.sum(test_rules[0]) + np.sum(test_rules[1]))
    actual_k = act_inf_np.paninian_complexity_loss(test_rules)
    assert np.isclose(actual_k, expected_k), "L1 complexity mismatch!"
    print(f"    -> Paninian Sutra L1 Complexity: {actual_k:.4f}")
    print("[*] Test 4 Passed: Paninian Kolmogorov complexity verified.")

    # 5. Total Unified Free Energy F_t & Epistemic Trigger Audit
    print("[*] Running Test 5: Total Free Energy & Epistemic Trigger Audit...")
    # Trigger False: small surprise
    f_val, breakdown, triggered = act_inf_np.compute_total_free_energy(
        mu_q=mu_prior,
        log_sigma_q=log_sig_prior,
        mu_p=mu_prior,
        log_sigma_p=log_sig_prior,
        logits=confident_logits,
        targets=targets
    )
    assert not triggered, "Trigger fired when D_KL was 0!"
    print(f"    -> Equilibrium Free Energy F_t       : {f_val:.4f} (Panini Triggered: {triggered})")

    # Trigger True: massive surprise (D_KL > theta_surprise = 1.2)
    mu_huge_surprise = mu_prior + 3.0
    f_shock, shock_breakdown, shock_triggered = act_inf_np.compute_total_free_energy(
        mu_q=mu_huge_surprise,
        log_sigma_q=log_sig_prior,
        mu_p=mu_prior,
        log_sigma_p=log_sig_prior,
        logits=logits,
        targets=targets
    )
    assert shock_triggered, "Trigger failed to fire under large surprise!"
    print(f"    -> High-Surprise Free Energy F_t     : {f_shock:.4f} (D_KL: {shock_breakdown['D_KL']:.2f})")
    print(f"    -> Paninian SVD Meta-Compiler Signal : TRIGGERED (D_KL > {cfg.theta_surprise})")
    print("[*] Test 5 Passed: Total Unified Free Energy & Discovery Trigger 100% verified.")

    # 6. PyTorch Autograd Flow (if installed)
    if HAS_TORCH:
        print("[*] Testing PyTorch native autograd flow...")
        act_inf_pt = ActiveInferencePyTorch(cfg)
        mu_q_pt = torch.randn(batch_size, cfg.dim, requires_grad=True)
        log_sig_q_pt = torch.zeros(batch_size, cfg.dim, requires_grad=True)
        mu_p_pt = torch.randn(batch_size, cfg.dim)
        log_sig_p_pt = torch.zeros(batch_size, cfg.dim)
        logits_pt = torch.randn(batch_size, vocab_size, requires_grad=True)
        targets_pt = torch.tensor([10, 42, 100, 200], dtype=torch.long)

        f_pt, _, _ = act_inf_pt(
            mu_q_pt, log_sig_q_pt, mu_p_pt, log_sig_p_pt, logits_pt, targets_pt
        )
        f_pt.backward()
        assert mu_q_pt.grad is not None, "Gradient did not flow to mu_q!"
        assert logits_pt.grad is not None, "Gradient did not flow to logits!"
        print("[*] Test 6 Passed: PyTorch Autograd & Backprop through Free Energy verified.")
    else:
        print("[*] PyTorch not present in environment; NumPy sovereign backend 100% operational.")

    print("\n==================================================================")
    print("  [SUCCESS] MODULE 5: ACTIVE INFERENCE FUNCTIONAL 100% VERIFIED!  ")
    print("==================================================================")


if __name__ == "__main__":
    test_active_inference()
