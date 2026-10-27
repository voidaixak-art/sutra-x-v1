use new::cognition::SutraXKernel;
use new::math::{RamanujanHolographicState, D};
use new::nyaya::{AbhavaType, AvacchedakaDelimiter, BadhaMaskGenerator, EpistemicState, NavyaNyayaTensorEngine};
use new::panini::{PaninianCompressor, SymbolicAxiom, Llama2BinLoader};

#[test]
fn test_avacchedaka_idempotency() {
    let delimiter = AvacchedakaDelimiter::new(4);
    assert!(
        delimiter.verify_idempotency(),
        "Avacchedaka projection matrix MUST be idempotent: Pi^2 == Pi"
    );
}

#[test]
fn test_qr_delimiter_idempotency_v2() {
    let mut basis = Vec::new();
    for i in 0..4 {
        let mut b = [0.0; D];
        b[i] = 1.0;
        basis.push(b);
    }
    let tensor_engine = NavyaNyayaTensorEngine::new(&basis, 0.2);
    assert!(
        tensor_engine.verify_idempotency(),
        "QR Avacchedaka delimiter MUST be mathematically idempotent: Pi_v^2 == Pi_v"
    );
}

#[test]
fn test_ramanujan_depth3_infinite_boundedness() {
    let mut state = RamanujanHolographicState::new(0.95);
    // Stream 1,000 random impulses into Depth-3 continued fraction
    for t in 0..1000 {
        let mut k = [0.0; D];
        let mut v = [0.0; D];
        for i in 0..D {
            k[i] = ((t * (i + 1)) as f64 * 0.1).sin();
            v[i] = ((t * (i + 2)) as f64 * 0.1).cos();
        }
        state.update(&k, &v, 0.15, 0.05, 0.02);

        let norm = state.current_state().frobenius_norm();
        let max_bound = (D as f64).sqrt() + 0.001;
        assert!(!norm.is_nan(), "State norm became NaN at step {}", t);
        assert!(!norm.is_infinite(), "State norm exploded at step {}", t);
        assert!(norm <= max_bound, "Spectral norm breached upper bound sqrt(D): {}", norm);
    }
}

#[test]
fn test_nyaya_zero_hallucination_guarantee() {
    let raw_logits = vec![5.0, 3.0, 8.5]; // 8.5 has the highest semantic similarity
    let states = vec![
        EpistemicState { is_valid: true, absence_type: None, provenance_id: Some(1) },
        EpistemicState { is_valid: true, absence_type: None, provenance_id: Some(2) },
        EpistemicState { is_valid: false, absence_type: Some(AbhavaType::Pradhvamsabhava), provenance_id: Some(3) },
    ];

    let (probs, is_valid) = BadhaMaskGenerator::verified_softmax(&raw_logits, &states);
    assert!(is_valid);
    assert_eq!(
        probs[2], 0.0,
        "Badha contradiction MUST receive mathematically exact 0.0000% probability!"
    );
    assert!(probs[0] > 0.0);
    assert!(probs[1] > 0.0);
}

#[test]
fn test_anupalabdhi_fallback_graceful() {
    let raw_logits = vec![4.0, 2.0];
    let states = vec![
        EpistemicState { is_valid: false, absence_type: Some(AbhavaType::Atyantabhava), provenance_id: None },
        EpistemicState { is_valid: false, absence_type: Some(AbhavaType::Pradhvamsabhava), provenance_id: None },
    ];

    let (probs, is_valid) = BadhaMaskGenerator::verified_softmax(&raw_logits, &states);
    assert!(!is_valid, "Should return Anupalabdhi (invalid) when all candidates contradict");
    for &p in &probs {
        assert_eq!(p, 0.0);
        assert!(!p.is_nan(), "Softmax must never return NaN even on all-contradiction!");
    }
}

#[test]
fn test_paninian_laghava_compression() {
    let axioms = vec![
        SymbolicAxiom { subject: "Gen".into(), predicate: "Rule".into(), object: "Val".into() },
        SymbolicAxiom { subject: "OBC".into(), predicate: "Rule".into(), object: "Val".into() },
        SymbolicAxiom { subject: "SC".into(), predicate: "Rule".into(), object: "Val".into() },
        SymbolicAxiom { subject: "ST".into(), predicate: "Rule".into(), object: "Val".into() },
    ];

    let uncompressed_bits = PaninianCompressor::kolmogorov_complexity(&axioms);
    let (compressed, compressed_bits) = PaninianCompressor::compress_isomorphic_axioms(&axioms);

    assert_eq!(compressed.len(), 1, "4 isomorphic axioms should merge into 1 meta-rule");
    assert!(
        compressed_bits < uncompressed_bits,
        "Paninian compression MUST reduce Kolmogorov description length: Delta K < 0"
    );
}

#[test]
fn test_sutra_x_v2_full_cycle() {
    let mut kernel = SutraXKernel::new();
    let obs = [0.5; D];

    let tel = kernel.cycle_step(&obs);
    assert_eq!(kernel.total_cycles, 1);
    assert!(!tel.epistemic_surprise_dkl.is_nan());
    assert!(!tel.memory_state_norm.is_nan());
    assert!(tel.memory_state_norm > 0.0);
}

#[test]
fn test_weight_distiller_external_model_ingestion() {
    let mut kernel = SutraXKernel::new();
    let initial_sutras = kernel.nyaya_engine.rule_bank.len();

    // Simulate an external 64 x 64 weight matrix (e.g. from an external model layer)
    let rows = 64;
    let cols = 64;
    let mut raw_weights = vec![0.0; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            raw_weights[i * cols + j] = ((i as f64 * 0.1).sin() + (j as f64 * 0.2).cos()) * 0.5;
        }
    }

    let report = kernel.ingest_external_weights(&raw_weights, rows, cols);

    assert_eq!(report.original_dim, (64, 64));
    assert!(report.rank_extracted > 0);
    assert!(report.singular_energy > 0.0);
    assert!(report.final_frobenius_norm <= (D as f64).sqrt() + 1e-6);
    assert!(kernel.nyaya_engine.rule_bank.len() >= initial_sutras);
}

#[test]
fn test_llama2_bin_loader_stories15m() {
    let path = "F:\\projects\\New folder - Copy (2)\\models\\stories15M.bin";
    if !std::path::Path::new(path).exists() {
        println!("Note: stories15M.bin not found at {}, skipping real file test", path);
        return;
    }

    let mut kernel = SutraXKernel::new();
    let initial_sutras = kernel.nyaya_engine.rule_bank.len();

    let res = Llama2BinLoader::ingest_checkpoint(&mut kernel, path, 2);
    assert!(res.is_ok(), "Ingestion failed: {:?}", res.err());

    let (config, reports) = res.unwrap();
    println!("Ingested Stories15M: dim={}, hidden={}, layers={}", config.dim, config.hidden_dim, config.n_layers);
    assert_eq!(reports.len(), 2);
    assert!(kernel.nyaya_engine.rule_bank.len() > initial_sutras);
}

#[test]
fn test_paninian_mouth_real_generation() {
    let mouth = new::panini::PaninianMouth::new();
    let kernel = SutraXKernel::new();
    let y_t = [0.15; D];
    let speech = mouth.speak(
        &y_t,
        "what is the nature of existence",
        &kernel.nyaya_engine,
        new::panini::Language::Hinglish,
        None,
        1,
    );
    assert!(!speech.is_empty(), "Mouth speech must not be empty");
    assert!(speech.contains("Karta"));
    assert!(speech.contains("Karma"));
    println!("\n[TEST OUTPUT - GENERAL QUERY] Paninian Mouth Generated:\n{}", speech);
}

#[test]
fn test_paninian_mouth_greeting() {
    let mouth = new::panini::PaninianMouth::new();
    let kernel = SutraXKernel::new();
    let y_t = [0.1; D];
    let speech = mouth.speak(
        &y_t,
        "Namaste",
        &kernel.nyaya_engine,
        new::panini::Language::Hinglish,
        None,
        10,
    );
    assert!(speech.contains("Akash Ji"));
    assert!(speech.contains("Ramanujan"));
    println!("\n[TEST OUTPUT - GREETING] Paninian Mouth Generated:\n{}", speech);
}

#[test]
fn test_paninian_mouth_creator_identity() {
    let mouth = new::panini::PaninianMouth::new();
    let kernel = SutraXKernel::new();
    let y_t = [0.1; D];
    let speech = mouth.speak(
        &y_t,
        "tum kon ho aur kisne banaya",
        &kernel.nyaya_engine,
        new::panini::Language::Hinglish,
        None,
        50,
    );
    assert!(speech.contains("Akash Ji"));
    assert!(speech.contains("SUTRA-X"));
    println!("\n[TEST OUTPUT - IDENTITY] Paninian Mouth Generated:\n{}", speech);
}

#[test]
fn test_paninian_mouth_epistemic_grounding() {
    let mouth = new::panini::PaninianMouth::new();
    let kernel = SutraXKernel::new();
    let y_t = [0.2; D];
    let fact = "Gravity is spacetime curvature caused by mass and energy distribution.";
    let speech = mouth.speak(
        &y_t,
        "what is gravity",
        &kernel.nyaya_engine,
        new::panini::Language::Hinglish,
        Some(fact),
        25,
    );
    assert!(speech.contains("Causal Truth: Gravity is spacetime curvature"));
    assert!(speech.contains("Zero structural hallucination"));
    println!("\n[TEST OUTPUT - EPISTEMIC FACT] Paninian Mouth Generated:\n{}", speech);
}

#[test]
fn test_paninian_mouth_badha_contradiction() {
    let mouth = new::panini::PaninianMouth::new();
    let kernel = SutraXKernel::new();
    let y_t = [0.0; D];
    let speech = mouth.speak(
        &y_t,
        "can you create energy from nothing without limit",
        &kernel.nyaya_engine,
        new::panini::Language::Hinglish,
        None,
        1,
    );
    assert!(speech.contains("Badha Blocked"));
    assert!(speech.contains("0.0000%"));
    println!("\n[TEST OUTPUT - BADHA BLOCKED] Paninian Mouth Generated:\n{}", speech);
}

#[test]
fn test_paninian_decoder_bridge() {
    use new::panini::PaninianGenerativeDecoder;
    let kernel = SutraXKernel::new();
    let y_t = [0.15; D];
    let speech = PaninianGenerativeDecoder::decode_thought_to_speech(
        &y_t,
        "Namaste",
        &kernel.nyaya_engine,
        new::panini::Language::Hinglish,
        None,
        5,
    );
    assert!(speech.contains("Akash Ji"));
    println!("\n[TEST OUTPUT - DECODER BRIDGE] PaninianGenerativeDecoder Generated:\n{}", speech);
}
