"""
================================================================================
SUTRA-X v2.0 TEST SUITE: MODULE 4 — NAVYA-NYAYA LOGIC GATE & BADHA ENGINE
Evaluates QR idempotent Avacchedaka delimiters, Badha masking, and manifold projection
================================================================================
"""

import sys
import os
import numpy as np

# Ensure project root is in PYTHONPATH
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from config import SutraXConfig
from nyaya_logic import NavyaNyayaLogicNumPy, HAS_TORCH
if HAS_TORCH:
    import torch
    from nyaya_logic import NavyaNyayaLogicPyTorch


def test_nyaya_logic():
    print("==================================================================")
    print("  TEST SUITE: MODULE 4 — NAVYA-NYAYA LOGIC & BADHA ENGINE AUDIT   ")
    print("==================================================================")

    cfg = SutraXConfig(dim=128, rank_v=16, gamma_proj=0.1)
    nyaya_np = NavyaNyayaLogicNumPy(cfg)

    # 1. Avacchedaka Delimiter QR-Idempotence & Symmetry Audit
    print("[*] Running Test 1: Avacchedaka Delimiter Pi_v Invariant Audit...")
    Pi_v = nyaya_np.Pi_v

    # Symmetry test: Pi_v^T == Pi_v
    sym_diff = np.max(np.abs(Pi_v.T - Pi_v))
    assert sym_diff < 1e-6, f"Symmetry violated: max diff {sym_diff}"

    # Idempotence test: Pi_v^2 == Pi_v
    Pi_v_sq = Pi_v @ Pi_v
    idem_diff = np.max(np.abs(Pi_v_sq - Pi_v))
    assert idem_diff < 1e-6, f"Idempotence violated: max diff {idem_diff}"

    # Rank test: rank(Pi_v) == r_v (16)
    rank_pi = np.linalg.matrix_rank(Pi_v)
    assert rank_pi == cfg.rank_v, f"Rank mismatch: expected {cfg.rank_v}, got {rank_pi}"
    print(f"    -> Symmetry max diff   : {sym_diff:.2e} (< 1e-6)")
    print(f"    -> Idempotence max diff: {idem_diff:.2e} (< 1e-6)")
    print(f"    -> Subspace Rank       : {rank_pi} == r_v ({cfg.rank_v})")
    print("[*] Test 1 Passed: Avacchedaka Delimiter is perfectly symmetric & idempotent.")

    # 2. Consistency Tensor C_Sigma Invariance Audit
    print("[*] Running Test 2: Consistency Tensor Invariance Audit...")
    C_Sigma = nyaya_np.C_Sigma
    # Pi_v * C_Sigma * Pi_v^T == C_Sigma
    projected_C = Pi_v @ C_Sigma @ Pi_v.T
    c_diff = np.max(np.abs(projected_C - C_Sigma))
    assert c_diff < 1e-5, f"Consistency tensor outside delimiter subspace: {c_diff}"
    print(f"    -> C_Sigma Subspace Invariance: max diff {c_diff:.2e} (< 1e-5)")
    print("[*] Test 2 Passed: Consistency Tensor strictly conforms to Avacchedaka boundary.")

    # 3. Badha Contradiction Detection & Hard Logit Masking Audit
    print("[*] Running Test 3: Badha Contradiction Detection & Logit Masking Audit...")
    # Add a forbidden rule (representing a refuted/Badha predicate) to induce contradiction
    nyaya_np.rules.clear()
    neg_rule = -2.0 * (Pi_v[:, :4] @ Pi_v[:, :4].T)
    nyaya_np.add_rule(neg_rule)

    vocab_size = 50
    candidates = np.random.randn(vocab_size, cfg.dim).astype(np.float32)
    # Force some candidate tokens into the negative Badha subspace
    candidates[10] = Pi_v[:, 0]
    candidates[20] = Pi_v[:, 1]

    raw_logits = np.zeros(vocab_size, dtype=np.float32)
    masked_logits, is_badha = nyaya_np.apply_badha_mask(candidates, raw_logits, threshold=0.0)

    # Candidates 10 and 20 must be flagged as Badha and masked with -1e9
    assert is_badha[10], "Candidate 10 in forbidden subspace was NOT detected as Badha!"
    assert is_badha[20], "Candidate 20 in forbidden subspace was NOT detected as Badha!"
    assert masked_logits[10] <= -1e8, "Logit was not penalized with -inf!"
    assert masked_logits[20] <= -1e8, "Logit was not penalized with -inf!"
    print(f"    -> Badha Contradictory Tokens Flagged: {int(np.sum(is_badha))}/{vocab_size}")
    print(f"    -> Masked Logit Penalty at index 10  : {masked_logits[10]:.2e}")
    print("[*] Test 3 Passed: Badha Contradictions zeroed out before softmax.")

    # 4. Riemannian Manifold Projection P_Sigma Contraction Audit
    print("[*] Running Test 4: Riemannian Manifold Projection Contraction Audit...")
    h_random = np.random.randn(cfg.dim).astype(np.float32)
    # Out of manifold error distance: || (I_d - Pi_v) h ||
    dist_before = np.linalg.norm(h_random - (h_random @ Pi_v.T))

    h_projected = nyaya_np.riemannian_manifold_projection(h_random)
    dist_after = np.linalg.norm(h_projected - (h_projected @ Pi_v.T))

    expected_ratio = 1.0 - cfg.gamma_proj
    actual_ratio = dist_after / dist_before
    print(f"    -> Distance Before Projection: {dist_before:.4f}")
    print(f"    -> Distance After Projection : {dist_after:.4f}")
    print(f"    -> Contraction Factor        : {actual_ratio:.4f} (Expected: {expected_ratio:.4f})")
    assert np.isclose(actual_ratio, expected_ratio, atol=1e-5), "Projection contraction mismatch!"
    print("[*] Test 4 Passed: Riemannian Manifold Projection smoothly contracts onto ontology.")

    # 5. PyTorch Autograd Flow (if installed)
    if HAS_TORCH:
        print("[*] Testing PyTorch native autograd flow...")
        nyaya_pt = NavyaNyayaLogicPyTorch(cfg)
        h_pt = torch.randn(4, cfg.dim, requires_grad=True)
        h_proj = nyaya_pt.riemannian_manifold_projection(h_pt)
        loss = h_proj.sum()
        loss.backward()
        assert h_pt.grad is not None, "Gradient did not flow through Riemannian projection!"
        print("[*] Test 5 Passed: PyTorch Autograd & Backprop through Nyaya Gate verified.")
    else:
        print("[*] PyTorch not present in environment; NumPy sovereign backend 100% operational.")

    print("\n==================================================================")
    print("  [SUCCESS] MODULE 4: NAVYA-NYAYA LOGIC GATE 100% VERIFIED!      ")
    print("==================================================================")


if __name__ == "__main__":
    test_nyaya_logic()
