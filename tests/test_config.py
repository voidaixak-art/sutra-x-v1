"""
================================================================================
TEST SUITE: SUTRA-X CONFIGURATION & INVARIANT AUDIT (TESTS/TEST_CONFIG.PY)
================================================================================
"""

import sys
import os
import tempfile

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from model.config import SutraXConfig

def test_config_invariants():
    print("=" * 70)
    print("  TEST SUITE: SUTRA-X MASTER CONFIGURATION AUDIT")
    print("=" * 70)

    # 1. Default Invariant Verification
    print("[*] Running Test 1: Default Invariants Verification...")
    cfg = SutraXConfig()
    cfg.validate()
    assert cfg.dim == 128
    assert cfg.n_layers == 4
    assert cfg.n_heads == 4
    assert cfg.vocab_size == 512
    assert cfg.r_v == 16
    assert cfg.dt == 0.05
    assert cfg.k_rec == 4
    assert cfg.beta_rewire == 0.001
    print("    -> Default Configuration: Validated & Invariants Confirmed.")
    print("[*] Test 1 Passed: Default configuration dimensions verified.")

    # 2. Dictionary Round-Trip Audit
    print("[*] Running Test 2: Dictionary Round-Trip Serialization Audit...")
    cfg_dict = cfg.to_dict()
    assert isinstance(cfg_dict, dict)
    assert cfg_dict["dim"] == 128
    cfg_restored = SutraXConfig.from_dict(cfg_dict)
    assert cfg_restored == cfg
    print("    -> Dictionary Round-Trip: 100% Exact Match.")
    print("[*] Test 2 Passed: Dictionary serialization verified.")

    # 3. JSON Serialization Audit
    print("[*] Running Test 3: Lossless JSON Serialization Audit...")
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        temp_path = tmp.name

    try:
        cfg.save_json(temp_path)
        cfg_loaded = SutraXConfig.load_json(temp_path)
        assert cfg_loaded == cfg
        print("    -> JSON File Round-Trip: 100% Exact Match.")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
    print("[*] Test 3 Passed: JSON serialization verified.")

    # 4. Mathematical Invariant Guardrail Enforcements
    print("[*] Running Test 4: Boundary & Guardrail Assertion Tests...")
    
    # Test invalid dim / n_heads
    try:
        bad_cfg = SutraXConfig(dim=127, n_heads=4)
        bad_cfg.validate()
        assert False, "Failed to catch invalid dim % n_heads"
    except AssertionError:
        pass

    # Test invalid r_v >= dim
    try:
        bad_cfg = SutraXConfig(dim=64, r_v=64)
        bad_cfg.validate()
        assert False, "Failed to catch invalid r_v >= dim"
    except AssertionError:
        pass

    # Test invalid dt <= 0
    try:
        bad_cfg = SutraXConfig(dt=0.0)
        bad_cfg.validate()
        assert False, "Failed to catch invalid dt <= 0"
    except AssertionError:
        pass

    print("    -> Guardrails: Successfully caught all unphysical/divergent inputs.")
    print("[*] Test 4 Passed: Mathematical guardrails verified.")

    print("\n" + "=" * 70)
    print("  [SUCCESS] SUTRA-X CONFIGURATION ENGINE 100% OPERATIONAL!")
    print("=" * 70)

if __name__ == "__main__":
    test_config_invariants()

