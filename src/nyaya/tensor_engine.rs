/// ============================================================================
/// SUTRA-X NAVYA-NYAYA TENSOR ENGINE (MODULE 4)
/// Implements QR-Orthonormal Idempotent Avacchedaka Delimiters,
/// Dynamic Vyapti Consistency Tensor C_Sigma, Pairwise Badha Attention Masking,
/// and Riemannian Manifold Projection P_Sigma.
/// ============================================================================

use crate::math::{Matrix, D, vec_dot, vec_add, vec_scale};

pub struct NavyaNyayaTensorEngine {
    pub delimiter: Matrix,       // Pi_v = Q_v * Q_v^T (Idempotent: Pi_v^2 = Pi_v)
    pub rule_bank: Vec<Matrix>,  // Active Paninian Sutra Matrices {R^(1), ..., R^(M_t)}
    pub gamma_proj: f64,         // Manifold projection gain
    pub epsilon: f64,
}

impl NavyaNyayaTensorEngine {
    pub fn new(basis: &[[f64; D]], gamma_proj: f64) -> Self {
        let delimiter = Matrix::qr_delimiter(basis);
        NavyaNyayaTensorEngine {
            delimiter,
            rule_bank: Vec::new(),
            gamma_proj: gamma_proj.clamp(0.01, 1.0),
            epsilon: 1e-6,
        }
    }

    /// Step 4.1: Verifies mathematical idempotency Pi_v^2 == Pi_v
    pub fn verify_idempotency(&self) -> bool {
        let pi2 = self.delimiter.mul(&self.delimiter);
        let diff = pi2.sub(&self.delimiter).frobenius_norm();
        diff < 1e-8
    }

    /// Step 4.2: Computes dynamic Vyapti consistency tensor:
    /// C_{Sigma_t} = I_d + (1 / M_t) * sum_{m=1}^{M_t} ( Pi_v * R^{(m)} * Pi_v^T )
    pub fn compute_consistency_tensor(&self) -> Matrix {
        let c_sigma = Matrix::identity();
        if self.rule_bank.is_empty() {
            return c_sigma;
        }

        let m_t = self.rule_bank.len() as f64;
        let pi = &self.delimiter;
        let pi_t = self.delimiter.transpose();

        let mut sum_r = Matrix::zeros();
        for r_m in &self.rule_bank {
            let projected = pi.mul(r_m).mul(&pi_t);
            sum_r = sum_r.add(&projected);
        }

        let avg_r = sum_r.scale(1.0 / m_t);
        c_sigma.add(&avg_r)
    }

    /// Step 4.3: Pairwise Vyapti Verification & Hard Badha Attention Masking
    /// Evaluates sequence tokens, computes V_score, builds M_Nyaya in {0, -Inf},
    /// and performs verified Softmax Attention.
    pub fn verified_attention_step(
        &self,
        q_seq: &[[f64; D]],
        k_seq: &[[f64; D]],
        v_seq: &[[f64; D]],
    ) -> ([f64; D], f64, usize) {
        let n = q_seq.len();
        if n == 0 {
            return ([0.0; D], 0.0, 0);
        }

        let c_sigma = self.compute_consistency_tensor();
        let sqrt_d = (D as f64).sqrt();

        // Delimit Queries and Keys: Q_Nyaya = Q * Pi_v, K_Nyaya = K * Pi_v
        let mut q_delim = Vec::with_capacity(n);
        let mut k_delim = Vec::with_capacity(n);
        for i in 0..n {
            q_delim.push(self.delimiter.mul_vec(&q_seq[i]));
            k_delim.push(self.delimiter.mul_vec(&k_seq[i]));
        }

        // Target token is the latest token (index n - 1)
        let target_idx = n - 1;
        let q_target = &q_delim[target_idx];

        let mut raw_logits = Vec::with_capacity(n);
        let mut badha_masks = Vec::with_capacity(n);
        let mut contradictions_count = 0;
        let mut total_penalty = 0.0;

        for j in 0..n {
            // Standard dot-product attention logit: (q . k) / sqrt(d)
            let dot_raw = vec_dot(&q_seq[target_idx], &k_seq[j]) / sqrt_d;
            raw_logits.push(dot_raw);

            // Vyapti compatibility score: V_score = < Q_Nyaya, C_Sigma * K_Nyaya > / sqrt(d)
            let c_k = c_sigma.mul_vec(&k_delim[j]);
            let v_score = vec_dot(q_target, &c_k) / sqrt_d;

            if v_score < 0.0 {
                // Badha Contradiction Detected! Exact -Infinity mask
                badha_masks.push(f64::NEG_INFINITY);
                contradictions_count += 1;
                total_penalty += -v_score;
            } else {
                badha_masks.push(0.0);
            }
        }

        // Softmax((Q K^T)/sqrt(d) + M_Nyaya)
        let mut masked_logits = Vec::with_capacity(n);
        let mut max_logit = f64::NEG_INFINITY;
        let mut has_valid = false;

        for i in 0..n {
            let l = raw_logits[i] + badha_masks[i];
            masked_logits.push(l);
            if l > max_logit {
                max_logit = l;
                has_valid = true;
            }
        }

        // Fallback protection against complete nihilism / Anupalabdhi
        if !has_valid {
            return ([0.0; D], total_penalty / (n as f64), contradictions_count);
        }

        let mut sum_exp = 0.0;
        let mut exps = Vec::with_capacity(n);
        for i in 0..n {
            if masked_logits[i] == f64::NEG_INFINITY {
                exps.push(0.0);
            } else {
                let e = (masked_logits[i] - max_logit).exp();
                sum_exp += e;
                exps.push(e);
            }
        }

        // Weighted sum across Values: u_attn = sum prob_j * v_j
        let mut u_attn = [0.0; D];
        for j in 0..n {
            let prob = if sum_exp > 0.0 { exps[j] / sum_exp } else { 0.0 };
            for d in 0..D {
                u_attn[d] += prob * v_seq[j][d];
            }
        }

        let l_nyaya = total_penalty / ((n * n) as f64);
        (u_attn, l_nyaya, contradictions_count)
    }

    /// Step 4.4: Symbolic Manifold Projector P_Sigma
    /// Projects fused representation u_raw onto the consistent Nyaya manifold:
    /// P_Sigma(u_raw) = u_raw + gamma_proj * [ (Pi_v * C_Sigma * Pi_v) * u_raw ] / ( ||C_Sigma||_F + eps )
    pub fn project_manifold(
        &self,
        h_t: &[f64; D],
        u_holo: &[f64; D],
        u_attn: &[f64; D],
    ) -> [f64; D] {
        let mut u_raw = [0.0; D];
        for i in 0..D {
            u_raw[i] = h_t[i] + u_holo[i] + u_attn[i];
        }

        let c_sigma = self.compute_consistency_tensor();
        let pi = &self.delimiter;
        let pi_c_pi = pi.mul(&c_sigma).mul(pi);

        let projected_raw = pi_c_pi.mul_vec(&u_raw);
        let c_norm = c_sigma.frobenius_norm();
        let denominator = c_norm + self.epsilon;

        let correction = vec_scale(&projected_raw, self.gamma_proj / denominator);
        vec_add(&u_raw, &correction)
    }

    /// Appends a newly synthesized rule to the active rule bank
    pub fn insert_rule(&mut self, rule: Matrix) {
        self.rule_bank.push(rule);
    }
}
