/// ============================================================================
/// SUTRA-X MASTER COGNITIVE KERNEL: RECURSIVE ASI ENGINE (SUTRA-X v2.0)
/// Coordinates the Unified 6-Stage Closed-Loop Mathematical Execution Cycle:
/// Stage I   : Pratibha Liquid Time-Constant (LTC) Neural ODE
/// Stage II  : System-2 Latent Free-Energy Recursive Attractor Loop
/// Stage III : Depth-3 Madhava-Ramanujan Holographic State Compression (MRHC)
/// Stage IV  : Navya-Nyaya Delimiter, Badha Masking & Manifold Projection
/// Stage V   : Closed-Form Active Inference & Gaussian Epistemic Surprise
/// Stage VI  : Paninian SVD Distillation & Live Synaptogenesis (Gamma_rewire)
/// ============================================================================

use crate::math::{Matrix, D};
use crate::nyaya::tensor_engine::NavyaNyayaTensorEngine;
use crate::panini::svd_compiler::PaninianSvdMetaCompiler;
use super::liquid::LiquidNeuralOdeCore;
use super::free_energy::{ActiveInferenceSurpriseEngine, FreeEnergyHyperparameters};
use crate::math::RamanujanHolographicState;

#[derive(Clone, Debug)]
pub struct SutraXCycleTelemetry {
    pub output_y: [f64; D],
    pub epistemic_surprise_dkl: f64,
    pub unified_free_energy: f64,
    pub synaptogenesis_triggered: bool,
    pub contradictions_blocked: usize,
    pub active_sutras_count: usize,
    pub memory_state_norm: f64,
    pub total_cycles: usize,
    pub total_synaptogenesis_events: usize,
}

pub struct SutraXKernel {
    pub liquid_ode: LiquidNeuralOdeCore,
    pub memory: RamanujanHolographicState,
    pub nyaya_engine: NavyaNyayaTensorEngine,
    pub active_inference: ActiveInferenceSurpriseEngine,
    pub paninian_compiler: PaninianSvdMetaCompiler,
    pub sequence_q: Vec<[f64; D]>,
    pub sequence_k: Vec<[f64; D]>,
    pub sequence_v: Vec<[f64; D]>,
    pub max_sequence_len: usize,
    pub total_cycles: usize,
}

impl SutraXKernel {
    pub fn new() -> Self {
        // Canonical basis for QR Delimiter
        let mut basis = Vec::new();
        for i in 0..(D / 2) {
            let mut b = [0.0; D];
            b[i] = 1.0;
            basis.push(b);
        }

        SutraXKernel {
            liquid_ode: LiquidNeuralOdeCore::new(0.1, 4, 0.15),
            memory: RamanujanHolographicState::new(0.95),
            nyaya_engine: NavyaNyayaTensorEngine::new(&basis, 0.20),
            active_inference: ActiveInferenceSurpriseEngine::new(FreeEnergyHyperparameters::default()),
            paninian_compiler: PaninianSvdMetaCompiler::new(0.05, 0.10, 16),
            sequence_q: Vec::new(),
            sequence_k: Vec::new(),
            sequence_v: Vec::new(),
            max_sequence_len: 32,
            total_cycles: 0,
        }
    }

    /// Master 6-Stage Mathematical Cycle Step:
    /// Takes continuous real observation vector x_t in R^D
    pub fn cycle_step(&mut self, x_t: &[f64; D]) -> SutraXCycleTelemetry {
        self.total_cycles += 1;

        // --- STAGE I: PRATIBHA LIQUID NEURAL ODE (Module 1) ---
        let h_t0 = self.liquid_ode.forward_ode_step(x_t);

        // --- STAGE II: SYSTEM-2 RECURSIVE ATTRACTOR LOOP (Module 2) ---
        let (h_t, q_t, k_t, v_t) = self.liquid_ode.system2_attractor_loop(
            &h_t0,
            self.memory.current_state(),
        );

        // Cache sequence vectors (capped at max_sequence_len for O(1) attention bounds)
        self.sequence_q.push(q_t);
        self.sequence_k.push(k_t);
        self.sequence_v.push(v_t);
        if self.sequence_q.len() > self.max_sequence_len {
            self.sequence_q.remove(0);
            self.sequence_k.remove(0);
            self.sequence_v.remove(0);
        }

        // --- STAGE III: MADHAVA-RAMANUJAN CONTINUED FRACTION UPDATE (Module 3) ---
        // Compute dynamic spectral decay gates: alpha_{m,t} = softplus(w_m . h_t + b_m)
        let alpha1 = (1.0 + (h_t[0] * 0.5).exp()).ln();
        let alpha2 = (1.0 + (h_t[1 % D] * 0.3).exp()).ln();
        let alpha3 = (1.0 + (h_t[2 % D] * 0.2).exp()).ln();

        self.memory.update(&k_t, &v_t, alpha1, alpha2, alpha3);
        let u_holo = self.memory.readout(&q_t);

        // --- STAGE IV: NAVYA-NYAYA DELIMITER, BADHA MASK & MANIFOLD (Module 4) ---
        let (u_attn, l_nyaya, contradictions_blocked) = self.nyaya_engine.verified_attention_step(
            &self.sequence_q,
            &self.sequence_k,
            &self.sequence_v,
        );
        let output_y = self.nyaya_engine.project_manifold(&h_t, &u_holo, &u_attn);

        // --- STAGE V: ACTIVE INFERENCE & EPISTEMIC SURPRISE (Module 5) ---
        let mu_q = q_t;
        let mu_p = u_holo;
        let (d_kl, epsilon_t) = self.active_inference.compute_epistemic_surprise(&mu_q, &mu_p, &h_t);

        let k_panini_baseline = (self.nyaya_engine.rule_bank.len() as f64) * 0.1;
        let unified_free_energy = self.active_inference.compute_unified_free_energy(
            0.0,
            d_kl,
            k_panini_baseline,
            l_nyaya,
        );

        // --- STAGE VI: PANINIAN META-COMPILATION & SYNAPTOGENESIS (Module 6) ---
        let mut synaptogenesis_triggered = false;
        if d_kl > self.active_inference.params.surprise_threshold {
            // Step 6.1: Synthesize candidate Sutra operator
            let r_cand = self.paninian_compiler.synthesize_candidate_sutra(&epsilon_t, &h_t);

            // Step 6.2: Badha orthogonalization
            let c_sigma = self.nyaya_engine.compute_consistency_tensor();
            let r_orth = self.paninian_compiler.orthogonalize_badha(&r_cand, &c_sigma);

            // Step 6.3: Paninian SVD compression
            let (updated_rules, r_star, _) = self.paninian_compiler.compress_rule_bank(
                &self.nyaya_engine.rule_bank,
                &r_orth,
            );
            self.nyaya_engine.rule_bank = updated_rules;

            // Step 6.4: Live Neural Synaptogenesis
            let delta_w = self.paninian_compiler.compute_synaptogenesis_delta(
                &r_star,
                &self.nyaya_engine.delimiter,
            );
            self.liquid_ode.inject_synaptic_rewire(&delta_w);
            synaptogenesis_triggered = true;
        }

        let memory_state_norm = self.memory.current_state().frobenius_norm();

        SutraXCycleTelemetry {
            output_y,
            epistemic_surprise_dkl: d_kl,
            unified_free_energy,
            synaptogenesis_triggered,
            contradictions_blocked,
            active_sutras_count: self.nyaya_engine.rule_bank.len(),
            memory_state_norm,
            total_cycles: self.total_cycles,
            total_synaptogenesis_events: self.paninian_compiler.total_synaptogenesis_events,
        }
    }

    /// Inserts a new symbolic axiom into the active Nyaya invariant rule bank
    pub fn insert_axiom(&mut self, subject: &str, _predicate: &str, object: &str) {
        let v1 = super::embedder::SemanticVectorEmbedder::embed_token(subject, 0);
        let v2 = super::embedder::SemanticVectorEmbedder::embed_token(object, 1);
        let rule_mat = Matrix::from_outer_product(&v1, &v2);
        self.nyaya_engine.insert_rule(rule_mat);
    }

    /// Ingests and distills an external model weight matrix (e.g. from LLaMA, Mistral, GGUF),
    /// compresses it via Truncated SVD down to D x D, cleanses hallucinations via Navya-Nyaya Badha,
    /// inserts the resulting Sutra into the rule bank, and triggers live Synaptogenesis rewiring.
    pub fn ingest_external_weights(
        &mut self,
        weights: &[f64],
        rows: usize,
        cols: usize,
    ) -> crate::panini::DistilledWeightReport {
        let c_sigma = self.nyaya_engine.compute_consistency_tensor();
        let (sutra_rule, report) = crate::panini::WeightDistiller::distill_external_matrix(
            weights,
            rows,
            cols,
            &self.nyaya_engine.delimiter,
            &c_sigma,
        );

        // Step 6.3: Compress into rule bank
        let (updated_rules, r_star, _) = self.paninian_compiler.compress_rule_bank(
            &self.nyaya_engine.rule_bank,
            &sutra_rule,
        );
        self.nyaya_engine.rule_bank = updated_rules;

        // Step 6.4: Live Synaptogenesis injection into neural projections
        let delta_w = self.paninian_compiler.compute_synaptogenesis_delta(
            &r_star,
            &self.nyaya_engine.delimiter,
        );
        self.liquid_ode.inject_synaptic_rewire(&delta_w);

        report
    }
}
