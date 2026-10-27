/// ============================================================================
/// NAVYA-NYAYA CORE: VYAPTI (UNIVERSAL CAUSAL INVARIANCE)
/// Formalizes strict necessary causal pervasion:
/// "Wherever condition A (Hetu) is present, B (Sadhya) necessarily follows"
/// ============================================================================

use crate::math::{Matrix, D};
use super::avacchedaka::AvacchedakaDelimiter;

#[derive(Clone, Debug, PartialEq)]
pub enum VyaptiRelation {
    DirectCausation,     // A -> B necessarily
    NecessaryCondition,  // B requires A
    EquivalentDharma,    // Co-extensive property
    TemporalPrecedence,  // A occurs before B
    ExclusionConstraint, // A strictly excludes B
}

#[derive(Clone, Debug)]
pub struct VyaptiRule {
    pub hetu_id: u64,           // Sign / Reason
    pub sadhya_id: u64,         // Referent / Target
    pub relation: VyaptiRelation,
    pub confidence: f64,        // 1.0 = absolute invariant
}

pub struct VyaptiConsistencyTensor {
    pub metric_tensor: Matrix,
    pub delimiter: AvacchedakaDelimiter,
}

impl VyaptiConsistencyTensor {
    pub fn new(rank: usize) -> Self {
        VyaptiConsistencyTensor {
            metric_tensor: Matrix::identity(),
            delimiter: AvacchedakaDelimiter::new(rank),
        }
    }

    /// Evaluates epistemic inner product: < Pi(q), C_Sigma * Pi(k) >
    pub fn evaluate_alignment(&self, q: &[f64; D], k: &[f64; D]) -> f64 {
        let q_delim = self.delimiter.delimit(q);
        let k_delim = self.delimiter.delimit(k);
        let transformed_k = self.metric_tensor.mul_vec(&k_delim);

        let mut dot = 0.0;
        for i in 0..D {
            dot += q_delim[i] * transformed_k[i];
        }
        dot
    }

    /// Checks if a transition between state q and state k violates causal Vyapti
    pub fn is_causally_consistent(&self, q: &[f64; D], k: &[f64; D], threshold: f64) -> bool {
        self.evaluate_alignment(q, k) >= threshold
    }
}
