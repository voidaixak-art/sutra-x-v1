/// ============================================================================
/// SUTRA-X MATHEMATICAL CORE: PARAMETERIZED MATRIX ALGEBRA
/// Provides DxD matrix operations, Woodbury low-rank updates,
/// Neumann/Padé rational approximations, and spectral norm control.
/// ============================================================================

pub const D: usize = 32; // Dimensionality of cognitive state vectors (L1-cache optimal)

#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub data: [[f64; D]; D],
}

impl Matrix {
    /// Zero matrix
    pub fn zeros() -> Self {
        Matrix { data: [[0.0; D]; D] }
    }

    /// Identity matrix I
    pub fn identity() -> Self {
        let mut m = Matrix::zeros();
        for i in 0..D {
            m.data[i][i] = 1.0;
        }
        m
    }

    /// Rank-1 outer product impulse: U = u * v^T
    pub fn from_outer_product(u: &[f64; D], v: &[f64; D]) -> Self {
        let mut m = Matrix::zeros();
        for i in 0..D {
            for j in 0..D {
                m.data[i][j] = u[i] * v[j];
            }
        }
        m
    }

    /// Matrix Addition A + B
    pub fn add(&self, other: &Self) -> Self {
        let mut res = Matrix::zeros();
        for i in 0..D {
            for j in 0..D {
                res.data[i][j] = self.data[i][j] + other.data[i][j];
            }
        }
        res
    }

    /// Matrix Subtraction A - B
    pub fn sub(&self, other: &Self) -> Self {
        let mut res = Matrix::zeros();
        for i in 0..D {
            for j in 0..D {
                res.data[i][j] = self.data[i][j] - other.data[i][j];
            }
        }
        res
    }

    /// Scalar Multiplication: s * A
    pub fn scale(&self, s: f64) -> Self {
        let mut res = Matrix::zeros();
        for i in 0..D {
            for j in 0..D {
                res.data[i][j] = self.data[i][j] * s;
            }
        }
        res
    }

    /// Matrix Multiplication: A * B
    pub fn mul(&self, other: &Self) -> Self {
        let mut res = Matrix::zeros();
        for i in 0..D {
            for k in 0..D {
                let aik = self.data[i][k];
                for j in 0..D {
                    res.data[i][j] += aik * other.data[k][j];
                }
            }
        }
        res
    }

    /// Matrix-Vector Multiplication: A * v
    pub fn mul_vec(&self, v: &[f64; D]) -> [f64; D] {
        let mut res = [0.0; D];
        for i in 0..D {
            for j in 0..D {
                res[i] += self.data[i][j] * v[j];
            }
        }
        res
    }

    /// Transpose A^T
    pub fn transpose(&self) -> Self {
        let mut res = Matrix::zeros();
        for i in 0..D {
            for j in 0..D {
                res.data[j][i] = self.data[i][j];
            }
        }
        res
    }

    /// Frobenius Norm: ||A||_F = sqrt(sum a_ij^2)
    pub fn frobenius_norm(&self) -> f64 {
        let mut sum = 0.0;
        for i in 0..D {
            for j in 0..D {
                sum += self.data[i][j] * self.data[i][j];
            }
        }
        sum.sqrt()
    }

    /// Spectral Regularization: Rescale matrix if norm exceeds upper bound
    pub fn regularize_spectral(&self, max_norm: f64) -> Self {
        let norm = self.frobenius_norm();
        if norm > max_norm && norm > 1e-12 {
            self.scale(max_norm / norm)
        } else {
            self.clone()
        }
    }

    /// Woodbury Matrix Identity rank-1 inverse:
    /// (I + u * v^T)^-1 = I - (u * v^T) / (1 + v^T * u)
    pub fn invert_rank1_update(u: &[f64; D], v: &[f64; D]) -> Option<Self> {
        let mut dot = 0.0;
        for i in 0..D {
            dot += v[i] * u[i];
        }
        let denom = 1.0 + dot;
        if denom.abs() < 1e-9 {
            return None; // Singular/degenerate pole
        }
        let uv = Matrix::from_outer_product(u, v);
        let correction = uv.scale(1.0 / denom);
        Some(Matrix::identity().sub(&correction))
    }

    /// Trace of matrix: sum a_ii
    pub fn trace(&self) -> f64 {
        let mut sum = 0.0;
        for i in 0..D {
            sum += self.data[i][i];
        }
        sum
    }

    /// Hadamard (element-wise) product A ⊙ B
    pub fn hadamard(&self, other: &Self) -> Self {
        let mut res = Matrix::zeros();
        for i in 0..D {
            for j in 0..D {
                res.data[i][j] = self.data[i][j] * other.data[i][j];
            }
        }
        res
    }

    /// Padé-Neumann Rational Resolvent Operator:
    /// M_hat = M / (||M||_F + 1)
    /// Omega_inv(M) = I_d - M_hat + M_hat^2
    pub fn resolvent_inv(&self) -> Self {
        let norm = self.frobenius_norm();
        let m_hat = self.scale(1.0 / (norm + 1.0));
        let m_hat2 = m_hat.mul(&m_hat);
        Matrix::identity().sub(&m_hat).add(&m_hat2)
    }

    /// Construct exact idempotent Avacchedaka Delimiter Pi_v = Q_v * Q_v^T via QR / Gram-Schmidt
    pub fn qr_delimiter(basis: &[[f64; D]]) -> Self {
        let r = basis.len().min(D);
        let mut q_vectors: Vec<[f64; D]> = Vec::with_capacity(r);

        for j in 0..r {
            let mut u = basis[j];
            // Subtract projections onto prior orthonormal vectors
            for q in &q_vectors {
                let dot = vec_dot(&u, q);
                for i in 0..D {
                    u[i] -= dot * q[i];
                }
            }
            let norm = vec_norm(&u);
            if norm > 1e-10 {
                let mut q = [0.0; D];
                for i in 0..D {
                    q[i] = u[i] / norm;
                }
                q_vectors.push(q);
            }
        }

        // Pi_v = sum q_k * q_k^T
        let mut pi = Matrix::zeros();
        for q in &q_vectors {
            let outer = Matrix::from_outer_product(q, q);
            pi = pi.add(&outer);
        }
        pi
    }
}

/// Vector Dot Product <u, v>
pub fn vec_dot(u: &[f64; D], v: &[f64; D]) -> f64 {
    let mut sum = 0.0;
    for i in 0..D {
        sum += u[i] * v[i];
    }
    sum
}

/// Vector L2 Norm ||u||_2
pub fn vec_norm(u: &[f64; D]) -> f64 {
    vec_dot(u, u).sqrt()
}

/// Vector Hadamard Product u ⊙ v
pub fn vec_hadamard(u: &[f64; D], v: &[f64; D]) -> [f64; D] {
    let mut res = [0.0; D];
    for i in 0..D {
        res[i] = u[i] * v[i];
    }
    res
}

/// Vector Addition u + v
pub fn vec_add(u: &[f64; D], v: &[f64; D]) -> [f64; D] {
    let mut res = [0.0; D];
    for i in 0..D {
        res[i] = u[i] + v[i];
    }
    res
}

/// Vector Subtraction u - v
pub fn vec_sub(u: &[f64; D], v: &[f64; D]) -> [f64; D] {
    let mut res = [0.0; D];
    for i in 0..D {
        res[i] = u[i] - v[i];
    }
    res
}

/// Vector Scalar Scale s * u
pub fn vec_scale(u: &[f64; D], s: f64) -> [f64; D] {
    let mut res = [0.0; D];
    for i in 0..D {
        res[i] = u[i] * s;
    }
    res
}
