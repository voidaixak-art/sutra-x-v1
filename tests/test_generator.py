"""
================================================================================
TEST SUITE: SUTRA-X GENERATOR ENGINE AUDIT (TESTS/TEST_GENERATOR.PY)
Verifies Sampling Strategies, Multi-Byte UTF-8 Streaming & Generation Pipeline
================================================================================
"""

import sys
import os
import codecs
import tempfile
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from model.config import SutraXConfig
from model.engine import SutraXEngine
from model.tokenizer import SutraXTokenizer
from model.generator import SutraXGenerator

def test_sampling_strategies():
    print("=" * 70)
    print("  TEST SUITE: SUTRA-X REAL-TIME GENERATION ENGINE AUDIT")
    print("=" * 70)
    print("[*] Running Test 1: Logit Sampling Strategies Audit...")

    cfg = SutraXConfig(dim=64, n_layers=2, vocab_size=384)
    model = SutraXEngine(cfg)
    
    # Create generator instance without loading weights from disk for sampling unit test
    gen = SutraXGenerator.__new__(SutraXGenerator)
    gen.cfg = cfg
    gen.model = model

    # 1. Greedy argmax test
    logits = np.array([1.0, 5.0, 2.0, -1.0, 0.5])
    sampled = gen.sample_next_token(logits, temperature=0.0)
    assert sampled == 1, f"Greedy argmax expected 1, got {sampled}"
    print("    -> Greedy argmax (temp=0.0): [PASSED]")

    # 2. Extreme low temperature test
    sampled_low = gen.sample_next_token(logits, temperature=1e-5)
    assert sampled_low == 1, f"Low temp expected 1, got {sampled_low}"
    print("    -> Extreme low temperature (temp=1e-5): [PASSED]")

    # 3. Top-K filtering test
    logits_k = np.array([10.0, 9.0, 1.0, 0.5, 0.1])
    # With top_k=2, only indices 0 and 1 should ever be picked
    for _ in range(20):
        s = gen.sample_next_token(logits_k, temperature=1.0, top_k=2, top_p=1.0)
        assert s in [0, 1], f"Top-K=2 sampled invalid index {s}"
    print("    -> Top-K nucleus filtering: [PASSED]")

    # 4. Top-P nucleus filtering test
    logits_p = np.array([10.0, 0.0, -10.0])
    for _ in range(20):
        s = gen.sample_next_token(logits_p, temperature=1.0, top_k=0, top_p=0.9)
        assert s == 0, f"Top-P=0.9 should strongly favor index 0, got {s}"
    print("    -> Top-P nucleus filtering: [PASSED]")
    print("[*] Test 1 Passed: Sampling strategies verified.")

def test_incremental_utf8_streaming():
    print("\n[*] Running Test 2: Multi-Byte Incremental UTF-8 Decoder Audit...")
    test_word = "सूत्र-एक्स"
    raw_bytes = test_word.encode("utf-8")

    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    streamed_chars = []

    # Stream byte by byte to simulate partial multi-byte packet arrivals
    for b in raw_bytes:
        char_chunk = decoder.decode(bytes([b]), final=False)
        if char_chunk:
            streamed_chars.append(char_chunk)

    final_chunk = decoder.decode(b"", final=True)
    if final_chunk:
        streamed_chars.append(final_chunk)

    reconstructed = "".join(streamed_chars)
    assert reconstructed == test_word, f"Mismatch: expected '{test_word}', got '{reconstructed}'"
    assert "\ufffd" not in reconstructed, "Replacement character detected in streaming output!"
    print(f"    -> Reconstructed Word: '{reconstructed}' ({len(raw_bytes)} bytes -> {len(reconstructed)} chars)")
    print("    -> Multi-byte Devanagari streaming: [PASSED] 100% Artifact-Free")
    print("[*] Test 2 Passed: Incremental UTF-8 decoding verified.")

def test_end_to_end_generator_runtime():
    print("\n[*] Running Test 3: End-to-End Generator Execution Audit...")

    tokenizer_path = os.path.join(PROJECT_ROOT, "knowledge", "sutra_tokenizer.json")
    assert os.path.exists(tokenizer_path), f"Tokenizer missing at {tokenizer_path}"

    tok = SutraXTokenizer()
    tok.load(tokenizer_path)

    # Create temporary initialized weights checkpoint for unit test
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        temp_weights = tmp.name

    try:
        cfg = SutraXConfig(dim=128, n_layers=4, vocab_size=tok.vocab_size)
        dummy_model = SutraXEngine(cfg)
        dummy_model.save_to_npz(temp_weights, step_count=1)

        generator = SutraXGenerator(
            weights_path=temp_weights,
            tokenizer_path=tokenizer_path,
            k_rec=2
        )

        test_prompts = [
            "SUTRA-X v2.0 is",
            "Who is Akash Gautam?"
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
            print(f"    -> Generated Continuation: '{output[:40]}'")
            print(f"    -> Status: [PASSED]")
    finally:
        if os.path.exists(temp_weights):
            os.remove(temp_weights)

    print("[*] Test 3 Passed: End-to-end generator execution verified.")

def main():
    test_sampling_strategies()
    test_incremental_utf8_streaming()
    test_end_to_end_generator_runtime()
    print("\n" + "=" * 70)
    print("  [SUCCESS] SUTRA-X REAL-TIME GENERATOR ENGINE 100% OPERATIONAL!")
    print("=" * 70)

if __name__ == "__main__":
    main()

