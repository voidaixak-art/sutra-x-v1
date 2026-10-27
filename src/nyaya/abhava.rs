/// ============================================================================
/// NAVYA-NYAYA CORE: ABHAVA (TYPED ABSENCE) & BADHA (CONTRADICTION ELIMINATOR)
/// Encodes the 4 classical forms of Non-Existence into Attention Logit Masks:
/// - Pragabhava: Prior Absence (Not yet enacted)
/// - Pradhvamsabhava: Posterior Absence (Destroyed / Repealed / Expired)
/// - Atyantabhava: Absolute Absence (Logically Impossible)
/// - Anyonyabhava: Mutual Difference (Categorical Exclusion)
/// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbhavaType {
    Pragabhava,      // Prior absence (future/unreleased)
    Pradhvamsabhava, // Posterior absence (repealed/invalidated)
    Atyantabhava,    // Absolute absence (impossible transition)
    Anyonyabhava,    // Mutual difference (disjoint categories)
}

#[derive(Clone, Debug)]
pub struct EpistemicState {
    pub is_valid: bool,
    pub absence_type: Option<AbhavaType>,
    pub provenance_id: Option<u64>,
}

pub struct BadhaMaskGenerator;

impl BadhaMaskGenerator {
    /// Computes the exact Nyaya logit mask M_Nyaya for a given candidate:
    /// - Returns 0.0 for causally consistent states
    /// - Returns -Infinity for contradictory / repealed / impossible states (Badha)
    pub fn compute_mask(state: &EpistemicState) -> f64 {
        if !state.is_valid || state.absence_type.is_some() {
            f64::NEG_INFINITY // e^-inf = 0.0000 exactly
        } else {
            0.0
        }
    }

    /// Computes verified softmax with Nyaya Badha masking and fallback protection
    pub fn verified_softmax(raw_logits: &[f64], states: &[EpistemicState]) -> (Vec<f64>, bool) {
        let n = raw_logits.len();
        let mut masked_logits = Vec::with_capacity(n);
        let mut has_at_least_one_valid = false;

        for i in 0..n {
            let mask = Self::compute_mask(&states[i]);
            if mask == 0.0 {
                has_at_least_one_valid = true;
                masked_logits.push(raw_logits[i]);
            } else {
                masked_logits.push(f64::NEG_INFINITY);
            }
        }

        // Fallback protection: If ALL candidates contradict (Anupalabdhi condition)
        // do not divide by zero; return explicit null distribution
        if !has_at_least_one_valid {
            return (vec![0.0; n], false); // Epistemic status: Anupalabdhi (Unfound/All Contradictory)
        }

        let mut max_logit = f64::NEG_INFINITY;
        for &l in &masked_logits {
            if l > max_logit {
                max_logit = l;
            }
        }

        let mut sum_exp = 0.0;
        let mut exp_vals = Vec::with_capacity(n);
        for &l in &masked_logits {
            if l == f64::NEG_INFINITY {
                exp_vals.push(0.0);
            } else {
                let e = (l - max_logit).exp();
                sum_exp += e;
                exp_vals.push(e);
            }
        }

        let probs = exp_vals.iter().map(|&e| e / sum_exp).collect();
        (probs, true)
    }
}
