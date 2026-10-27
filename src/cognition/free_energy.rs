/// ============================================================================
/// SUTRA-X ACTIVE INFERENCE & CLOSED-FORM VARIATIONAL FREE ENERGY (MODULE 5)
/// Evaluates exact Gaussian Kullback-Leibler epistemic surprise between
/// Posterior Recognition state q(z | x_t, h_t) and Holographic Prior p(z | S_t).
/// ============================================================================

use crate::math::{Matrix, D};

#[derive(Clone, Debug)]
pub struct FreeEnergyHyperparameters {
    pub beta_kl: f64,
    pub lambda_panini: f64,
    pub gamma_nyaya: f64,
    pub surprise_threshold: f64,
}

impl Default for FreeEnergyHyperparameters {
    fn default() -> Self {
        FreeEnergyHyperparameters {
            beta_kl: 1.0,
            lambda_panini: 0.05,
            gamma_nyaya: 100.0,
            surprise_threshold: 0.15,
        }
    }
}

pub struct ActiveInferenceSurpriseEngine {
    pub params: FreeEnergyHyperparameters,
    pub w_sigma_q: Matrix,
    pub b_sigma_q: [f64; D],
    pub w_sigma_p: Matrix,
    pub b_sigma_p: [f64; D],
}

impl ActiveInferenceSurpriseEngine {
    pub fn new(params: FreeEnergyHyperparameters) -> Self {
        ActiveInferenceSurpriseEngine {
            params,
            w_sigma_q: Matrix::identity().scale(0.5),
            b_sigma_q: [0.1; D],
            w_sigma_p: Matrix::identity().scale(0.5),
            b_sigma_p: [0.1; D],
        }
    }

    /// Step 5.1 & 5.2: Closed-form Gaussian KL Epistemic Surprise
    /// D_KL(q || p) = (1 / 2d) * sum [ ln(var_p / var_q) + (var_q + (mu_q - mu_p)^2) / var_p - 1 ]
    pub fn compute_epistemic_surprise(
        &self,
        mu_q: &[f64; D],
        mu_p: &[f64; D],
        h_t: &[f64; D],
    ) -> (f64, [f64; D]) {
        // Recognition variance var_q = softplus(W_sigma_q * h_t + b_sigma_q) + 1e-4
        let q_drive = self.w_sigma_q.mul_vec(h_t);
        let mut var_q = [0.0; D];
        for i in 0..D {
            let z = q_drive[i] + self.b_sigma_q[i];
            let sp = if z > 20.0 { z } else { (1.0 + z.exp()).ln() };
            var_q[i] = sp + 1e-4;
        }

        // Generative prior variance var_p = softplus(W_sigma_p * mu_p + b_sigma_p) + 1e-4
        let p_drive = self.w_sigma_p.mul_vec(mu_p);
        let mut var_p = [0.0; D];
        for i in 0..D {
            let z = p_drive[i] + self.b_sigma_p[i];
            let sp = if z > 20.0 { z } else { (1.0 + z.exp()).ln() };
            var_p[i] = sp + 1e-4;
        }

        // Closed-form KL evaluation and residual error extraction: epsilon_t = mu_q - mu_p
        let mut d_kl = 0.0;
        let mut epsilon_t = [0.0; D];

        for i in 0..D {
            let diff = mu_q[i] - mu_p[i];
            epsilon_t[i] = diff;

            let term_log = (var_p[i] / var_q[i]).ln();
            let term_ratio = (var_q[i] + diff * diff) / var_p[i];
            d_kl += term_log + term_ratio - 1.0;
        }

        d_kl = (d_kl / (2.0 * (D as f64))).max(0.0);
        (d_kl, epsilon_t)
    }

    /// Step 5.3: Unified Variational Free Energy Functional:
    /// F_t = L_task + beta_kl * D_KL + lambda_panini * K_Panini + gamma_nyaya * L_Nyaya
    pub fn compute_unified_free_energy(
        &self,
        task_loss: f64,
        d_kl: f64,
        k_panini: f64,
        l_nyaya: f64,
    ) -> f64 {
        task_loss
            + self.params.beta_kl * d_kl
            + self.params.lambda_panini * k_panini
            + self.params.gamma_nyaya * l_nyaya
    }
}
