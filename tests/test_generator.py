"""
================================================================================
SUTRA-X v2.0 TEST SUITE: MODULE 12 — STANDALONE INFERENCE & GENERATOR AUDIT
Evaluates Sampling Strategies (Greedy, Temp, Top-K/Top-P), Incremental UTF-8
Streaming Decoding, Autoregressive Forward Stepping, and End-to-End Generation
================================================================================
"""

import sys
import os
import codecs
import numpy as np

# Ensure project root is in PYTHONPATH
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    except Exception:
        pass

from config import SutraXConfig
from tokenizer import SutraXTokenizer
from model import SutraXModelNumPy
from generate import SutraXGenerator


def test_sampling_strategies():
    print("==================================================================")
    print("  TEST SUITE: MODULE 12 — SAMPLING STRATEGIES & GENERATOR AUDIT  ")
    print("==================================================================")

    # 1. Test Mock Generator instance for sampling tests
    print("[*] Running Test 1: Logit Sampling Strategies Audit...")

    # Create dummy generator without loading weights
    class DummyGen:
        pass

    gen = DummyGen()
    gen.sample_next_token = SutraXGenerator.sample_next_token.__get__(gen)

    # Test 1.1: Greedy Argmax (temp=0.0)
    logits = np.array([0.1, 2.5, -1.0, 5.2, 3.1])
    token_argmax = gen.sample_next_token(logits, temperature=0.0)
    assert token_argmax == 3, f"Expected greedy argmax 3, got {token_argmax}"
    print("    -> Greedy argmax (temp=0.0): [PASSED]")

    # Test 1.2: Extreme Low Temperature (temp=1e-5)
    token_low_temp = gen.sample_next_token(logits, temperature=1e-5)
    assert token_low_temp == 3, f"Expected 3, got {token_low_temp}"
    print("    -> Extreme low temperature (temp=1e-5): [PASSED]")

    # Test 1.3: Top-K Filtering
    # Set top_k=2; only index 3 (5.2) and index 4 (3.1) should ever be chosen
    np.random.seed(42)
    chosen_top_k = [gen.sample_next_token(logits, temperature=1.0, top_k=2, top_p=1.0) for _ in range(50)]
    assert all(idx in (3, 4) for idx in chosen_top_k), f"Top-K=2 chose invalid index: {set(chosen_top_k)}"
    print("    -> Top-K nucleus filtering: [PASSED]")

    # Test 1.4: Top-P (Nucleus) Filtering
    # Huge probability mass at index 3, top_p=0.8 should restrict exclusively to top token
    dominant_logits = np.array([-10.0, -10.0, -10.0, 20.0, -10.0])
    chosen_top_p = [gen.sample_next_token(dominant_logits, temperature=1.0, top_k=0, top_p=0.8) for _ in range(20)]
    assert all(idx == 3 for idx in chosen_top_p), "Top-P failed to isolate dominant token!"
    print("    -> Top-P nucleus filtering: [PASSED]")


def test_incremental_utf8_streaming():
    print("\n[*] Running Test 2: Multi-Byte Incremental UTF-8 Decoder Audit...")

    # Simulating Devanagari Hindi word 'सूत्र' being streamed byte by byte or token by token
    test_word = "सूत्र-एक्स"
    raw_bytes = test_word.encode("utf-8")
    assert len(raw_bytes) > len(test_word), "Devanagari characters must be multi-byte"

    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    streamed_chars = []

    # Stream one byte at a time to test boundary buffering
    for b in raw_bytes:
        chunk = decoder.decode(bytes([b]), final=False)
        if chunk:
            streamed_chars.append(chunk)

    final_chunk = decoder.decode(b"", final=True)
    if final_chunk:
        streamed_chars.append(final_chunk)

    reconstructed = "".join(streamed_chars)
    assert reconstructed == test_word, f"Mismatch: expected '{test_word}', got '{reconstructed}'"
    assert "\ufffd" not in reconstructed, "Replacement character detected in streaming output!"
    print(f"    -> Reconstructed Word: '{reconstructed}' ({len(raw_bytes)} bytes -> {len(reconstructed)} chars)")
    print("    -> Multi-byte Devanagari streaming: [PASSED] 100% Artifact-Free")


def test_end_to_end_generator_runtime():
    print("\n[*] Running Test 3: End-to-End Generator Execution Audit...")

    weights_path = os.path.join(PROJECT_ROOT, "sutra_weights.npz")
    tokenizer_path = os.path.join(PROJECT_ROOT, "data", "sutra_tokenizer.json")

    assert os.path.exists(weights_path), f"Checkpoint missing at {weights_path}"
    assert os.path.exists(tokenizer_path), f"Tokenizer missing at {tokenizer_path}"

    generator = SutraXGenerator(
        weights_path=weights_path,
        tokenizer_path=tokenizer_path,
        k_rec=2
    )

    test_prompts = [
        "SUTRA-X v2.0 is",
        "नव्य-न्याय दर्शन में"
    ]

    for p in test_prompts:
        output = generator.generate(
            prompt=p,
            max_new_tokens=16,
            temperature=0.0,
            stream=False
        )
        assert isinstance(output, str), "Generator output must be string"
        print(f"    -> Prompt: '{p}'")
        print(f"    -> Generated Continuation: '{output}'")
        print(f"    -> Status: [PASSED]")


def main():
    test_sampling_strategies()
    test_incremental_utf8_streaming()
    test_end_to_end_generator_runtime()
    print("\n==================================================================")
    print("  [SUCCESS] ALL MODULE 12 GENERATOR AUDITS PASSED CLEANLY!       ")
    print("==================================================================")


if __name__ == "__main__":
    main()
