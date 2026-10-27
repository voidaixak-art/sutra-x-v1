/// ============================================================================
/// SUTRA-X MATHEMATICAL CORE: RAMANUJAN CONTINUED FRACTIONS (MODULE 3)
/// Implements Depth-3 Matrix Continued Fraction recurrence via Padé-Neumann
/// resolvents and Madhava odd-power harmonic phase readout.
/// Memory complexity: Strictly O(1) bounded (constant 4 * D * D * 8 bytes).
/// ============================================================================

use super::matrix::{Matrix, D};

pub struct RamanujanHolographicState {
    pub s_curr: Matrix,
    pub s_prev1: Matrix,
    pub s_prev2: Matrix,
    pub s_prev3: Matrix,
    pub step: usize,
    pub gamma_mem: f64,
}

impl RamanujanHolographicState {
    pub fn new(gamma_mem: f64) -> Self {
        RamanujanHolographicState {
            s_curr: Matrix::zeros(),
            s_prev1: Matrix::zeros(),
            s_prev2: Matrix::zeros(),
            s_prev3: Matrix::zeros(),
            step: 0,
            gamma_mem: gamma_mem.clamp(0.5, 0.999),
        }
    }

    /// Step 3.1 - 3.4: Depth-3 Matrix Continued Fraction Update
    /// - U_t = k_t * v_t^T
    /// - G_3 = Omega_inv( alpha_3 * S_{t-3} )
    /// - G_2 = Omega_inv( alpha_2 * S_{t-2} * G_3 )
    /// - G_1 = Omega_inv( alpha_1 * S_{t-1} * G_2 )
    /// - S_raw = gamma_mem * S_{t-1} + U_t * G_1
    /// - S_t = S_raw / max(1.0, ||S_raw||_F / sqrt(D))
    pub fn update(
        &mut self,
        k: &[f64; D],
        v: &[f64; D],
        alpha1: f64,
        alpha2: f64,
        alpha3: f64,
    ) {
        let u_t = Matrix::from_outer_product(k, v);

        // Step 3.3: Depth-3 Padé-Neumann Resolvent cascade
        let m3 = self.s_prev3.scale(alpha3.abs());
        let g3 = m3.resolvent_inv();

        let m2 = self.s_prev2.mul(&g3).scale(alpha2.abs());
        let g2 = m2.resolvent_inv();

        let m1 = self.s_prev1.mul(&g2).scale(alpha1.abs());
        let g1 = m1.resolvent_inv();

        // Step 3.4: Holographic state update with memory retention
        let u_g1 = u_t.mul(&g1);
        let s_decay = self.s_prev1.scale(self.gamma_mem);
        let s_raw = s_decay.add(&u_g1);

        // Spectral normalization: ||S_raw||_F / sqrt(D)
        let norm_f = s_raw.frobenius_norm();
        let sqrt_d = (D as f64).sqrt();
        let scale_factor = (norm_f / sqrt_d).max(1.0);
        let s_next = s_raw.scale(1.0 / scale_factor);

        // Cycle history buffers
        self.s_prev3 = self.s_prev2.clone();
        self.s_prev2 = self.s_prev1.clone();
        self.s_prev1 = self.s_curr.clone();
        self.s_curr = s_next;
        self.step += 1;
    }

    /// Step 3.5: Madhava-Gregory Harmonic Odd-Power Series Projection:
    /// Phi(S_t) = S_t - (1/6)*S_t^3 + (1/120)*S_t^5
    pub fn madhava_projection(&self) -> Matrix {
        let s1 = self.s_curr.clone();
        let s2 = s1.mul(&s1);
        let s3 = s2.mul(&s1);
        let s5 = s3.mul(&s2);

        let term1 = s1;
        let term2 = s3.scale(1.0 / 6.0);
        let term3 = s5.scale(1.0 / 120.0);

        term1.sub(&term2).add(&term3)
    }

    /// Step 3.6: O(1) Holographic Readout: u_{holo,t} = Phi(S_t) * q_t
    pub fn readout(&self, query: &[f64; D]) -> [f64; D] {
        let phi = self.madhava_projection();
        phi.mul_vec(query)
    }

    /// Current matrix reference for inspections
    pub fn current_state(&self) -> &Matrix {
        &self.s_curr
    }

    /// Constant memory footprint (4 matrices of DxD f64)
    pub fn state_bytes(&self) -> usize {
        4 * D * D * std::mem::size_of::<f64>()
    }
}
