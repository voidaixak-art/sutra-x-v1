/// ============================================================================
/// SUTRA-X COGNITIVE CORE: PRATIBHA LIQUID TIME-CONSTANT (LTC) NEURAL ODE &
/// SYSTEM-2 RECURSIVE ATTRACTOR (MODULES 1 & 2)
/// Implements fused semi-implicit Euler integration for continuous-time hidden
/// state evolution and test-time iterative predictive-coding attractor loop.
/// ============================================================================

use crate::math::{Matrix, D, vec_sub, vec_scale};

pub struct LiquidNeuralOdeCore {
    pub w_in: Matrix,
    pub w_rec: Matrix,
    pub w_tau: Matrix,
    pub b_g: [f64; D],
    pub b_tau: [f64; D],
    pub a_syn: [f64; D], // Synaptic gain vector
    pub delta_t: f64,
    pub epsilon_tau: f64,
    pub h_prev: [f64; D],
    // System-2 Attractor parameters
    pub w_q: Matrix,
    pub w_k: Matrix,
    pub w_v: Matrix,
    pub w_mu_q: Matrix,
    pub b_mu_q: [f64; D],
    pub k_rec: usize,
    pub gamma_rec: f64,
}

impl LiquidNeuralOdeCore {
    pub fn new(delta_t: f64, k_rec: usize, gamma_rec: f64) -> Self {
        let mut core = LiquidNeuralOdeCore {
            w_in: Matrix::identity(),
            w_rec: Matrix::identity().scale(0.5),
            w_tau: Matrix::identity(),
            b_g: [0.0; D],
            b_tau: [0.1; D],
            a_syn: [1.0; D],
            delta_t: delta_t.clamp(0.01, 1.0),
            epsilon_tau: 1e-4,
            h_prev: [0.0; D],
            w_q: Matrix::identity(),
            w_k: Matrix::identity(),
            w_v: Matrix::identity(),
            w_mu_q: Matrix::identity(),
            b_mu_q: [0.0; D],
            k_rec,
            gamma_rec: gamma_rec.clamp(0.01, 0.5),
        };
        // Initialize synaptic gain
        for i in 0..D {
            core.a_syn[i] = 1.0 + (i as f64) * 0.05;
        }
        core
    }

    /// Module 1: Continuous-Time Liquid Neural Evolution (Pratibha ODE)
    /// Using unconditionally stable fused semi-implicit Euler integration:
    /// h_t^{(0)} = [ h_{t-1} + dt * (g_t ⊙ A_syn) ] / [ 1 + dt * (1/tau_t + |g_t|) ]
    pub fn forward_ode_step(&mut self, x_t: &[f64; D]) -> [f64; D] {
        // Step 1.1: Non-linear synaptic drive g_t = tanh(W_in * x_t + W_rec * h_{t-1} + b_g)
        let in_drive = self.w_in.mul_vec(x_t);
        let rec_drive = self.w_rec.mul_vec(&self.h_prev);
        let mut g_t = [0.0; D];
        for i in 0..D {
            let z = in_drive[i] + rec_drive[i] + self.b_g[i];
            g_t[i] = z.tanh();
        }

        // Step 1.2: Dynamic input-dependent time-constant tau_t = softplus(W_tau * x_t + b_tau) + eps_tau
        let tau_drive = self.w_tau.mul_vec(x_t);
        let mut tau_t = [0.0; D];
        for i in 0..D {
            let z = tau_drive[i] + self.b_tau[i];
            let sp = if z > 20.0 { z } else { (1.0 + z.exp()).ln() };
            tau_t[i] = sp + self.epsilon_tau;
        }

        // Step 1.3: Semi-implicit Euler integration
        let mut h_t0 = [0.0; D];
        for i in 0..D {
            let numerator = self.h_prev[i] + self.delta_t * (g_t[i] * self.a_syn[i]);
            let denominator = 1.0 + self.delta_t * ( (1.0 / tau_t[i]) + g_t[i].abs() );
            h_t0[i] = numerator / denominator;
        }

        h_t0
    }

    /// Module 2: System-2 Recursive Free-Energy Attractor Loop
    /// Iteratively refines the latent intuition h_t against the Holographic Prior S_{t-1}
    /// h_t^{(k+1)} = h_t^{(k)} - gamma_rec * ( mu_q^{(k)} - mu_p^{(k)} )
    pub fn system2_attractor_loop(
        &mut self,
        h_t0: &[f64; D],
        s_prev: &Matrix,
    ) -> ([f64; D], [f64; D], [f64; D], [f64; D]) {
        let mut h_k = *h_t0;

        for _ in 0..self.k_rec {
            // Step 2.1: Internal Query and Prior Readout
            let q_k = self.w_q.mul_vec(&h_k);
            let mu_p_k = s_prev.mul_vec(&q_k); // Expectation from holographic memory

            // Posterior recognition expectation: mu_q = W_mu_q * h_k + b_mu_q
            let mu_q_lin = self.w_mu_q.mul_vec(&h_k);
            let mut mu_q_k = [0.0; D];
            for i in 0..D {
                mu_q_k[i] = mu_q_lin[i] + self.b_mu_q[i];
            }

            // Step 2.2: Contracting predictive-coding descent
            let error = vec_sub(&mu_q_k, &mu_p_k);
            let step = vec_scale(&error, self.gamma_rec);
            h_k = vec_sub(&h_k, &step);
        }

        // Store converged state as prior for next temporal step
        self.h_prev = h_k;

        // Project into final Query, Key, and Value vectors
        let q_t = self.w_q.mul_vec(&h_k);
        let k_t = self.w_k.mul_vec(&h_k);
        let v_t = self.w_v.mul_vec(&h_k);

        (h_k, q_t, k_t, v_t)
    }

    /// Live Synaptogenesis injection (Module 6 Step 6.4):
    /// Injects bounded synaptic adjustment and spectrally clamps projections to sqrt(D)
    pub fn inject_synaptic_rewire(&mut self, delta_w: &Matrix) {
        let delta_norm = delta_w.frobenius_norm();
        if delta_norm.is_nan() || delta_norm == 0.0 {
            return;
        }

        // Bounded learning rate step (max 0.05 update per synaptogenesis event)
        let bounded_delta = if delta_norm > 0.05 {
            delta_w.scale(0.05 / delta_norm)
        } else {
            delta_w.clone()
        };

        self.w_q = self.w_q.add(&bounded_delta);
        self.w_v = self.w_v.add(&bounded_delta);

        // Strict Lyapunov Spectral Clamping: ||W_Q||_F <= sqrt(D), ||W_V||_F <= sqrt(D)
        let max_norm = (D as f64).sqrt();
        let q_norm = self.w_q.frobenius_norm();
        if q_norm > max_norm {
            self.w_q = self.w_q.scale(max_norm / q_norm);
        }
        let v_norm = self.w_v.frobenius_norm();
        if v_norm > max_norm {
            self.w_v = self.w_v.scale(max_norm / v_norm);
        }
    }
}
