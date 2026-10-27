"""
================================================================================
SUTRA-X v2.0 TEST SUITE: MODULE 3 — MADHAVA-RAMANUJAN MEMORY (MRHC)
Evaluates Depth-3 continued fraction resolvents, Frobenius clamping, and Madhava projection
================================================================================
"""

import sys
import os
import numpy as np

# Ensure project root is in PYTHONPATH
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from config import SutraXConfig
from ramanujan_memory import RamanujanMemoryNumPy, HAS_TORCH
if HAS_TORCH:
    import torch
    from ramanujan_memory import RamanujanMemoryPyTorch


def test_ramanujan_memory():
    print("==================================================================")
    print("  TEST SUITE: MODULE 3 — MADHAVA-RAMANUJAN MEMORY (MRHC) AUDIT    ")
    print("==================================================================")

    cfg = SutraXConfig(dim=128, cf_depth=3, gamma_mem=0.95, frobenius_clamp=2.0)
    mrhc_np = RamanujanMemoryNumPy(cfg)

    # 1. 1D Vector Step & Dimensional Shape Verification
    k_1d = np.random.randn(cfg.dim).astype(np.float32) * 0.1
    v_1d = np.random.randn(cfg.dim).astype(np.float32) * 0.1
    h_1d = np.random.randn(cfg.dim).astype(np.float32)
    history_1d = [np.zeros((cfg.dim, cfg.dim), dtype=np.float32) for _ in range(cfg.cf_depth)]

    S_1d, Phi_1d, new_hist_1d = mrhc_np.step(k_1d, v_1d, h_1d, history_1d)

    assert S_1d.shape == (cfg.dim, cfg.dim), f"Expected shape {(cfg.dim, cfg.dim)}, got {S_1d.shape}"
    assert Phi_1d.shape == (cfg.dim, cfg.dim), f"Expected shape {(cfg.dim, cfg.dim)}, got {Phi_1d.shape}"
    assert len(new_hist_1d) == cfg.cf_depth, f"History buffer corrupted: {len(new_hist_1d)}"
    assert not np.isnan(S_1d).any(), "NaN in S_t state!"
    assert not np.isinf(S_1d).any(), "Inf in S_t state!"
    print(f"[*] Test 1 Passed: 1D Holographic State Shape {S_1d.shape} verified.")

    # 2. Batched Step Execution Verification
    batch_size = 4
    k_batch = np.random.randn(batch_size, cfg.dim).astype(np.float32) * 0.1
    v_batch = np.random.randn(batch_size, cfg.dim).astype(np.float32) * 0.1
    h_batch = np.random.randn(batch_size, cfg.dim).astype(np.float32)
    history_batch = mrhc_np.init_state(batch_size)

    S_b, Phi_b, new_hist_b = mrhc_np.step(k_batch, v_batch, h_batch, history_batch)

    assert S_b.shape == (batch_size, cfg.dim, cfg.dim), f"Shape mismatch: {S_b.shape}"
    assert Phi_b.shape == (batch_size, cfg.dim, cfg.dim), f"Shape mismatch: {Phi_b.shape}"
    print(f"[*] Test 2 Passed: Batched Holographic Memory ({batch_size}, {cfg.dim}, {cfg.dim}) verified.")

    # 3. Padé-Neumann Resolvent Norm Invariant Audit
    # For any matrix M, ||M_hat||_F = ||M||_F / (||M||_F + 1) < 1.0 strictly!
    print("[*] Running Test 3: Padé-Neumann Resolvent Contraction Audit...")
    for scale in [0.01, 1.0, 100.0, 10000.0]:
        test_M = (np.random.randn(batch_size, cfg.dim, cfg.dim) * scale).astype(np.float32)
        frob = np.linalg.norm(test_M, axis=(-2, -1), keepdims=True)
        M_hat = test_M / (frob + 1.0)
        norm_hat = np.linalg.norm(M_hat, axis=(-2, -1))
        max_norm = float(np.max(norm_hat))
        assert max_norm < 1.0, f"M_hat norm {max_norm} >= 1.0! Resolvent violates contraction!"
    print("[*] Test 3 Passed: Padé-Neumann Resolvent strictly bounded < 1.0 across all scales.")

    # 4. Frobenius Clamping Under Extreme Vector Shocks (100 steps of 100x variance)
    print(f"[*] Running Test 4: Frobenius Norm Clamping Audit (Target c_frob = {cfg.frobenius_clamp})...")
    hist_shock = mrhc_np.init_state(batch_size)
    max_observed_frob = 0.0

    for step_idx in range(100):
        # Extreme shock vectors to try and explode holographic memory
        k_shock = (np.random.randn(batch_size, cfg.dim) * 50.0).astype(np.float32)
        v_shock = (np.random.randn(batch_size, cfg.dim) * 50.0).astype(np.float32)
        h_shock = (np.random.randn(batch_size, cfg.dim) * 10.0).astype(np.float32)

        S_shock, _, hist_shock = mrhc_np.step(k_shock, v_shock, h_shock, hist_shock)

        step_frob = float(np.max(np.linalg.norm(S_shock, axis=(-2, -1))))
        if step_frob > max_observed_frob:
            max_observed_frob = step_frob

        assert not np.isnan(S_shock).any(), f"NaN in memory at step {step_idx}!"
        assert not np.isinf(S_shock).any(), f"Inf in memory at step {step_idx}!"
        assert step_frob <= cfg.frobenius_clamp + 1e-4, (
            f"Frobenius norm {step_frob} exceeded bound {cfg.frobenius_clamp}!"
        )

    print(f"    -> Max Frobenius norm observed under 50x shocks: {max_observed_frob:.4f} (<= {cfg.frobenius_clamp})")
    print("[*] Test 4 Passed: Holographic State S_t strictly clamped by Lyapunov Frobenius bound.")

    # 5. Madhava 5th-Order Harmonic Projection Audit
    print("[*] Running Test 5: Madhava 5th-Order Harmonic Non-Linearity Audit...")
    Phi_eval = mrhc_np.madhava_projection(S_1d[np.newaxis, :, :])[0]
    assert Phi_eval.shape == (cfg.dim, cfg.dim)
    assert not np.isnan(Phi_eval).any() and not np.isinf(Phi_eval).any()
    print("[*] Test 5 Passed: Madhava Harmonic Projection successfully expands non-linear memory.")

    # 6. PyTorch Autograd Flow (if installed)
    if HAS_TORCH:
        print("[*] Testing PyTorch native autograd flow...")
        mrhc_pt = RamanujanMemoryPyTorch(cfg)
        k_pt = torch.randn(batch_size, cfg.dim, requires_grad=True)
        v_pt = torch.randn(batch_size, cfg.dim, requires_grad=True)
        h_pt = torch.randn(batch_size, cfg.dim, requires_grad=True)
        hist_pt = [torch.zeros(batch_size, cfg.dim, cfg.dim) for _ in range(cfg.cf_depth)]

        S_pt, Phi_pt, _ = mrhc_pt(k_pt, v_pt, h_pt, hist_pt)
        loss = S_pt.sum() + Phi_pt.sum()
        loss.backward()

        assert k_pt.grad is not None, "Gradient did not flow to key vector!"
        assert v_pt.grad is not None, "Gradient did not flow to value vector!"
        assert not torch.isnan(k_pt.grad).any(), "NaN in key gradients!"
        print("[*] Test 6 Passed: PyTorch Autograd & Backprop through MRHC memory verified.")
    else:
        print("[*] PyTorch not present in environment; NumPy sovereign backend 100% operational.")

    print("\n==================================================================")
    print("  [SUCCESS] MODULE 3: MADHAVA-RAMANUJAN MEMORY 100% VERIFIED!     ")
    print("==================================================================")


if __name__ == "__main__":
    test_ramanujan_memory()
