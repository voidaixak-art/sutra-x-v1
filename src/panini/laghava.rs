/// ============================================================================
/// PANINIAN META-COMPILER: LAGHAVA (ALGORITHMIC COMPRESSION)
/// Implements minimum description length optimization through:
/// - Pratyahara: Span pointer algebraic compression
/// - Atidesha: Structural morphism rule transfer across domains
/// - Paribhasha: Conflict resolution precedence meta-rules
/// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SymbolicAxiom {
    pub subject: String,
    pub predicate: String,
    pub object: String,
}

impl SymbolicAxiom {
    pub fn bit_length(&self) -> usize {
        (self.subject.len() + self.predicate.len() + self.object.len()) * 8
    }
}

pub struct PaninianCompressor;

impl PaninianCompressor {
    /// Computes total Kolmogorov description length K_Panini(Sigma) in bits
    pub fn kolmogorov_complexity(axioms: &[SymbolicAxiom]) -> usize {
        axioms.iter().map(|a| a.bit_length()).sum()
    }

    /// Pratyahara / Atidesha Meta-Compression:
    /// Detects recurring isomorphic patterns (e.g. identical predicate and object
    /// across multiple subjects) and compresses them into a single Meta-Axiom
    pub fn compress_isomorphic_axioms(axioms: &[SymbolicAxiom]) -> (Vec<SymbolicAxiom>, usize) {
        use std::collections::HashMap;

        // Group by (predicate, object)
        let mut groups: HashMap<(String, String), Vec<String>> = HashMap::new();
        for ax in axioms {
            groups
                .entry((ax.predicate.clone(), ax.object.clone()))
                .or_default()
                .push(ax.subject.clone());
        }

        let mut compressed = Vec::new();

        for ((pred, obj), subjects) in groups {
            if subjects.len() >= 3 {
                // Synthesize an Atidesha / Pratyahara Meta-Subject
                let meta_subject = format!("Pratyahara[{}_to_{}]", subjects.first().unwrap(), subjects.last().unwrap());
                compressed.push(SymbolicAxiom {
                    subject: meta_subject,
                    predicate: pred,
                    object: obj,
                });
            } else {
                for s in subjects {
                    compressed.push(SymbolicAxiom {
                        subject: s,
                        predicate: pred.clone(),
                        object: obj.clone(),
                    });
                }
            }
        }

        let compressed_bits = Self::kolmogorov_complexity(&compressed);
        (compressed, compressed_bits)
    }
}
