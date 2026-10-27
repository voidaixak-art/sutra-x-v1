"""
================================================================================
SUTRA-X v2.0 TEST SUITE: CONFIGURATION INVARIANTS & HARDWARE SPEC
================================================================================
"""

import sys
import os

# Ensure project root is in PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import SutraXConfig


def test_config_invariants():
    print("==================================================================")
    print("  TEST SUITE: CONFIGURATION INVARIANTS & HYPERPARAMETERS          ")
    print("==================================================================")

    cfg = SutraXConfig()

    # Dimension & Head checks
    assert cfg.dim % cfg.n_heads == 0, "Dimension must be divisible by n_heads"
    assert cfg.head_dim == cfg.dim // cfg.n_heads, "Head dimension incorrect"
    assert cfg.rank_v < cfg.dim, "Avacchedaka rank must be less than model dimension"
    assert cfg.dt > 0.0, "ODE step size dt must be strictly positive"
    assert cfg.cf_depth >= 1, "Continued fraction depth must be >= 1"

    print(f"[*] Semantic Dimension (d)           : {cfg.dim}")
    print(f"[*] Attention Heads (H)              : {cfg.n_heads} (Head Dim: {cfg.head_dim})")
    print(f"[*] Cognitive Layers (L)             : {cfg.n_layers}")
    print(f"[*] Learned Vocab Capacity (V)       : {cfg.vocab_size}")
    print(f"[*] Avacchedaka Subspace Rank (r_v)  : {cfg.rank_v} (r_v < d Verified)")
    print(f"[*] System-2 Attractor Cycles (K_rec): {cfg.k_rec}")
    print(f"[*] Continued Fraction Resolvent     : Depth-{cfg.cf_depth}")
    print(f"[*] Target Compute Device            : {cfg.device.upper()}")
    print("------------------------------------------------------------------")
    print("[SUCCESS] All configuration invariants verified cleanly!")
    print("==================================================================")


if __name__ == "__main__":
    test_config_invariants()
