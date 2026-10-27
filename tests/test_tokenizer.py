"""
================================================================================
SUTRA-X v2.0 TEST SUITE: MASTER BYTE-LEVEL BPE TOKENIZER
Evaluates lossless round-trip, Indic preservation, and serialization
using official benchmark corpus from data/sutra_benchmark.txt
================================================================================
"""

import sys
import os

# Ensure project root is in PYTHONPATH
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

# Ensure clean UTF-8 console output on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    except Exception:
        pass

from tokenizer import SutraXTokenizer


def test_tokenizer_against_dataset():
    print("==================================================================")
    print("  TEST SUITE: BPE TOKENIZER EVALUATION (DATA/SUTRA_BENCHMARK.TXT) ")
    print("==================================================================")

    data_path = os.path.join(PROJECT_ROOT, "data", "sutra_benchmark.txt")
    assert os.path.exists(data_path), f"Benchmark dataset missing at {data_path}"

    with open(data_path, "r", encoding="utf-8") as f:
        corpus = f.read()

    print(f"[*] Loaded benchmark corpus from {data_path} ({len(corpus)} characters)")

    # Train tokenizer on dataset with target vocabulary
    tok = SutraXTokenizer(vocab_size=384)
    tok.train(corpus, verbose=True)

    # Evaluation Sentences extracted directly from benchmark domains
    test_samples = [
        "SUTRA-X v2.0 is a sovereign neuro-symbolic cognitive architecture.",
        "नव्य-न्याय दर्शन में अनुमिति प्रक्रिया के पाँच प्रमुख पञ्चावयव होते हैं।",
        "व्याप्ति: हेतोः साध्येन सह साहचर्यनियमः व्याप्तिः।",
        "Euler's identity: e^(i * pi) + 1 = 0 and c = 299792458 m/s.",
        "Madhava series: sin(x) = x - x^3 / 3! + x^5 / 5! - x^7 / 7!.",
        "Variational Free Energy: F_t = D_KL(q || p) - E_q[ln p(o_t | s_t)].",
        "Symbols test: α, β, γ, δ, ε, ζ, η, θ, ι, κ, λ, μ, ν, ξ, π, ρ, σ, τ, υ, φ, χ, ψ, ω."
    ]

    print("\n------------------------------------------------------------------")
    print("  EVALUATING 100% LOSSLESS ROUND-TRIP (decode(encode(x)) == x)     ")
    print("------------------------------------------------------------------")

    all_passed = True
    for idx, sample in enumerate(test_samples, 1):
        encoded = tok.encode(sample)
        decoded = tok.decode(encoded)
        match = (sample == decoded)
        compression = len(sample.encode("utf-8")) / len(encoded)

        print(f"[{idx}] Input: \"{sample}\"")
        print(f"    Tokens ({len(encoded)}): {encoded[:8]}... (Compression: {compression:.2f}x)")
        print(f"    Decoded: \"{decoded}\"")
        print(f"    Status : {'[PASSED] PERFECT 100%' if match else '[FAILED]'}")

        if not match:
            all_passed = False
            print("    MISMATCH DETECTED: Original != Decoded")

    print("------------------------------------------------------------------")
    assert all_passed, "Some round-trip tests failed!"

    # Serialization test
    save_path = os.path.join(PROJECT_ROOT, "data", "temp_test_tokenizer.json")
    tok.save(save_path)

    tok2 = SutraXTokenizer()
    tok2.load(save_path)

    eval_prompt = "पाणिनि व्याकरण में नियम-प्राथमिकता: विप्रतिषेधे परं कार्यम्।"
    assert tok.encode(eval_prompt) == tok2.encode(eval_prompt), "Serialization mismatch!"
    assert tok2.decode(tok2.encode(eval_prompt)) == eval_prompt, "Loaded tokenizer failed roundtrip!"
    print(f"[*] Serialization & Deserialization verified from {save_path}.")

    # Special tokens and batch encoding test
    assert tok.pad_id == 0 and tok.bos_id == 1 and tok.eos_id == 2 and tok.unk_id == 3
    batch_in = ["सूत्र", "SUTRA-X v2.0"]
    batch_out = tok.encode_batch(batch_in, max_len=10, pad_to_max=True)
    assert len(batch_out) == 2
    assert len(batch_out[0]) == 10 and len(batch_out[1]) == 10
    assert batch_out[0][-1] == tok.pad_id, "Padding failed!"
    print(f"[*] Special Token IDs & Batch Encoding with Padding verified.")

    # Clean up temporary test artifact
    if os.path.exists(save_path):
        os.remove(save_path)

    print("\n==================================================================")
    print("  [SUCCESS] BPE TOKENIZER FULLY VERIFIED ON REAL BENCHMARK DATA!  ")
    print("==================================================================")


if __name__ == "__main__":
    test_tokenizer_against_dataset()
