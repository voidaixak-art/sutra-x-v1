/// ============================================================================
/// SUTRA-X COGNITION: VARIATIONAL FREE ENERGY & ACTIVE INFERENCE
/// Implements Karl Friston's Free Energy Principle coupled with Paninian
/// Minimum Description Length and Navya-Nyaya contradiction penalties:
/// F(S_t, W_t, Sigma_t) = D_KL(q || p) + lambda * K_Panini + gamma * L_Nyaya
/// ============================================================================

use crate::panini::{PaninianCompressor, SymbolicAxiom};

#[derive(Clone, Debug)]
pub struct FreeEnergyParameters {
    pub lambda_panini: f64, // Weight of description length
    pub gamma_nyaya: f64,   // Penalty weight of logical contradictions
}

impl Default for FreeEnergyParameters {
    fn default() -> Self {
        FreeEnergyParameters {
            lambda_panini: 0.01,
            gamma_nyaya: 1000.0, // Strict infinite-penalty regime
        }
    }
}

pub struct ActiveInferenceEngine {
    pub params: FreeEnergyParameters,
}

impl ActiveInferenceEngine {
    pub fn new(params: FreeEnergyParameters) -> Self {
        ActiveInferenceEngine { params }
    }

    /// Evaluates Kullback-Leibler Epistemic Surprise:
    /// D_KL(q || p) = sum q(x) * ln(q(x) / p(x))
    pub fn compute_epistemic_surprise(&self, observed: &[f64], predicted: &[f64]) -> f64 {
        let mut d_kl = 0.0;
        let eps = 1e-12;
        for i in 0..observed.len() {
            let o = observed[i].max(eps);
            let p = predicted[i].max(eps);
            d_kl += o * (o / p).ln();
        }
        d_kl.max(0.0)
    }

    /// Computes total Unified Free Energy Functional F:
    pub fn compute_free_energy(
        &self,
        observed: &[f64],
        predicted: &[f64],
        axioms: &[SymbolicAxiom],
        contradictions_count: usize,
    ) -> f64 {
        let surprise = self.compute_epistemic_surprise(observed, predicted);
        let k_bits = PaninianCompressor::kolmogorov_complexity(axioms) as f64;
        let l_nyaya = (contradictions_count as f64) * self.params.gamma_nyaya;

        surprise + (self.params.lambda_panini * k_bits) + l_nyaya
    }
}
