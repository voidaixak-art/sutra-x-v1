/// ============================================================================
/// NAVYA-NYAYA CORE: AVACCHEDAKA (DELIMITER OPERATOR)
/// Projects high-dimensional concept vectors into bounded invariant subspaces.
/// Mathematically: A_v(u) = Pi_v * u, where Pi_v^2 = Pi_v (Idempotent Projection)
/// ============================================================================

use crate::math::{Matrix, D};

#[derive(Clone, Debug)]
pub struct AvacchedakaDelimiter {
    pub projection_matrix: Matrix,
    pub dimension_rank: usize,
}

impl AvacchedakaDelimiter {
    /// Creates a canonical subspace delimiter projecting onto the first `rank` dimensions
    pub fn new(rank: usize) -> Self {
        let r = rank.min(D);
        let mut p = Matrix::zeros();
        for i in 0..r {
            p.data[i][i] = 1.0;
        }
        AvacchedakaDelimiter {
            projection_matrix: p,
            dimension_rank: r,
        }
    }

    /// Verifies mathematical idempotency: Pi_v^2 == Pi_v
    pub fn verify_idempotency(&self) -> bool {
        let p2 = self.projection_matrix.mul(&self.projection_matrix);
        let diff = p2.sub(&self.projection_matrix).frobenius_norm();
        diff < 1e-9
    }

    /// Delimits vector into its strictly valid logical subspace: u_delim = Pi_v * u
    pub fn delimit(&self, vector: &[f64; D]) -> [f64; D] {
        self.projection_matrix.mul_vec(vector)
    }

    /// Delimits a batch of query / key vectors
    pub fn delimit_batch(&self, vectors: &[[f64; D]]) -> Vec<[f64; D]> {
        vectors.iter().map(|v| self.delimit(v)).collect()
    }
}
