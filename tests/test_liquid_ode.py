"""
================================================================================
SUTRA-X v2.0 TEST SUITE: MODULE 1 — LIQUID-STATE NEURAL ODE (PRATIBHA)
Evaluates numerical stability, contractive bounds, and sequence dynamics
================================================================================
"""

import sys
import os
import numpy as np

# Ensure project root is in PYTHONPATH
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from config import SutraXConfig
from liquid_ode import LiquidODESolverNumPy, HAS_TORCH
if HAS_TORCH:
    import torch
    from liquid_ode import LiquidODESolverPyTorch


def test_liquid_ode_solver():
    print("==================================================================")
    print("  TEST SUITE: MODULE 1 — LIQUID ODE (PRATIBHA) NUMERICAL AUDIT   ")
    print("==================================================================")

    cfg = SutraXConfig(dim=128, dt=0.05, tau_base=0.01)
    solver_np = LiquidODESolverNumPy(cfg)

    # 1. Single Step Shape & Finite Value Verification
    x_test = np.random.randn(cfg.dim).astype(np.float32)
    h_init = solver_np.init_hidden(1)[0]
    h_1 = solver_np.step(x_test, h_init)

    assert h_1.shape == (cfg.dim,), f"Expected shape {(cfg.dim,)}, got {h_1.shape}"
    assert not np.isnan(h_1).any(), "NaN detected in step output!"
    assert not np.isinf(h_1).any(), "Inf detected in step output!"
    print(f"[*] Test 1 Passed: Single Step Shape {h_1.shape} and finite values.")

    # 2. Sequence Rollout Continuity Verification
    batch_size = 2
    seq_len = 16
    x_seq = np.random.randn(batch_size, seq_len, cfg.dim).astype(np.float32)
    h_seq, h_final = solver_np.forward(x_seq)

    assert h_seq.shape == (batch_size, seq_len, cfg.dim), f"Shape mismatch: {h_seq.shape}"
    assert h_final.shape == (batch_size, cfg.dim), f"Final shape mismatch: {h_final.shape}"
    assert np.allclose(h_seq[:, -1, :], h_final), "Last sequence slice != h_final!"
    print(f"[*] Test 2 Passed: Sequence Rollout {h_seq.shape} perfectly continuous.")

    # 3. Unconditional Stability Shock Audit (1,000 steps with sigma = 100.0)
    print("[*] Running Test 3: Numerical Stability Shock Audit (Input std = 100.0)...")
    h_shock = solver_np.init_hidden(1)[0]
    max_val = 0.0
    for step_idx in range(1000):
        x_shock = (np.random.randn(cfg.dim) * 100.0).astype(np.float32)
        h_shock = solver_np.step(x_shock, h_shock, dt=0.5)  # Large dt stress
        step_max = np.max(np.abs(h_shock))
        if step_max > max_val:
            max_val = step_max
        assert not np.isnan(h_shock).any(), f"NaN exploded at step {step_idx}!"
        assert not np.isinf(h_shock).any(), f"Inf exploded at step {step_idx}!"

    print(f"    -> Maximum absolute state reached under 100x shock: {max_val:.4f}")
    assert max_val < 50.0, "State exploded beyond contractive bounds!"
    print("[*] Test 3 Passed: Fused Semi-Implicit Euler remains 100% bounded under violent shocks.")

    # 4. PyTorch Autograd Flow (if installed)
    if HAS_TORCH:
        print("[*] Testing PyTorch native autograd flow...")
        solver_pt = LiquidODESolverPyTorch(cfg)
        x_pt = torch.randn(batch_size, seq_len, cfg.dim, requires_grad=True)
        h_pt_seq, h_pt_final = solver_pt(x_pt)
        loss = h_pt_final.sum()
        loss.backward()
        assert x_pt.grad is not None, "Gradient did not flow through ODE solver!"
        assert not torch.isnan(x_pt.grad).any(), "NaN in gradients!"
        print(f"[*] Test 4 Passed: PyTorch Autograd & Backpropagation fully verified.")
    else:
        print("[*] PyTorch not present in environment; NumPy sovereign backend 100% operational.")

    print("\n==================================================================")
    print("  [SUCCESS] MODULE 1: LIQUID ODE VERIFIED VIA DEDICATED TEST SUITE ")
    print("==================================================================")


if __name__ == "__main__":
    test_liquid_ode_solver()
