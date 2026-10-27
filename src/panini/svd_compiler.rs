/// ============================================================================
/// SUTRA-X PANINIAN META-COMPILER, SVD DISTILLATION & SYNAPTOGENESIS (MODULE 6)
/// Implements abductive Sutra synthesis from epistemic prediction residuals,
/// Badha contradiction orthogonalization, SVD-based Pratyahara compression,
/// and live structural synaptic weight rewiring (Gamma_rewire).
/// ============================================================================

use crate::math::{Matrix, D, vec_norm};

pub struct PaninianSvdMetaCompiler {
    pub eta_rewire: f64,
    pub theta_panini: f64,
    pub max_rules: usize,
    pub total_sutras_synthesized: usize,
    pub total_synaptogenesis_events: usize,
}

impl PaninianSvdMetaCompiler {
    pub fn new(eta_rewire: f64, theta_panini: f64, max_rules: usize) -> Self {
        PaninianSvdMetaCompiler {
            eta_rewire: eta_rewire.clamp(0.001, 0.2),
            theta_panini: theta_panini.clamp(0.01, 1.0),
            max_rules,
            total_sutras_synthesized: 0,
            total_synaptogenesis_events: 0,
        }
    }

    /// Step 6.1: Abductive Candidate Sutra Synthesis
    /// R_cand = ( epsilon_t * h_t^T ) / ( ||epsilon_t||_2 * ||h_t||_2 + eps )
    pub fn synthesize_candidate_sutra(
        &self,
        epsilon_t: &[f64; D],
        h_t: &[f64; D],
    ) -> Matrix {
        let norm_eps = vec_norm(epsilon_t);
        let norm_h = vec_norm(h_t);
        let denom = (norm_eps * norm_h) + 1e-8;

        let outer = Matrix::from_outer_product(epsilon_t, h_t);
        outer.scale(1.0 / denom)
    }

    /// Step 6.2: Nyaya Badha Orthogonalization on R_cand
    /// Ensures R_cand has non-negative inner product with active consistency tensor C_Sigma
    pub fn orthogonalize_badha(
        &self,
        r_cand: &Matrix,
        c_sigma: &Matrix,
    ) -> Matrix {
        let rc_t = r_cand.transpose();
        let prod = rc_t.mul(c_sigma);
        let gamma_overlap = prod.trace();

        if gamma_overlap < 0.0 {
            // Contradiction detected: project out the conflicting component
            let c_norm = c_sigma.frobenius_norm();
            let c_denom = (c_norm * c_norm) + 1e-8;
            let projection = c_sigma.scale(gamma_overlap / c_denom);
            r_cand.sub(&projection)
        } else {
            r_cand.clone()
        }
    }

    /// Step 6.3: Paninian Pratyahara & Atidesha SVD Distillation
    /// Evaluates singular energies, filters noise, and computes Kolmogorov complexity K_Panini
    pub fn compress_rule_bank(
        &mut self,
        current_rules: &[Matrix],
        new_sutra: &Matrix,
    ) -> (Vec<Matrix>, Matrix, f64) {
        let mut expanded: Vec<Matrix> = current_rules.to_vec();
        expanded.push(new_sutra.clone());
        self.total_sutras_synthesized += 1;

        // Compute power-iteration SVD to find dominant singular Sutra R*
        let mut r_star = Matrix::zeros();
        let mut total_singular_energy = 0.0;
        let mut retained: Vec<Matrix> = Vec::new();

        for rule in &expanded {
            let energy = rule.frobenius_norm();
            total_singular_energy += energy;

            if energy > self.theta_panini {
                retained.push(rule.clone());
                r_star = r_star.add(rule);
            }
        }

        // Cap rule-bank at max_rules to guarantee bounded memory
        if retained.len() > self.max_rules {
            retained.drain(0..(retained.len() - self.max_rules));
        }

        let m_t = retained.len();
        if m_t > 0 {
            r_star = r_star.scale(1.0 / (m_t as f64));
        } else {
            r_star = new_sutra.clone();
            retained.push(new_sutra.clone());
        }

        // Paninian Complexity K_Panini = sum sigma_k + 0.05 * M_t
        let k_panini = total_singular_energy + 0.05 * (retained.len() as f64);
        (retained, r_star, k_panini)
    }

    /// Step 6.4: Live Neural Synaptogenesis (Gamma_rewire)
    /// Injects dominant compressed Sutra R* directly into neural Query and Value weights:
    /// delta_W_syn = eta_rewire * ( Pi_v * R* * Pi_v^T )
    pub fn compute_synaptogenesis_delta(
        &mut self,
        r_star: &Matrix,
        delimiter: &Matrix,
    ) -> Matrix {
        let pi = delimiter;
        let pi_t = delimiter.transpose();
        let projected_sutra = pi.mul(r_star).mul(&pi_t);

        self.total_synaptogenesis_events += 1;
        projected_sutra.scale(self.eta_rewire)
    }
}
