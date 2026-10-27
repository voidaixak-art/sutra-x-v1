/// ============================================================================
/// SUTRA-X PROOF CORE: PANCAVAYAVA 5-STEP NYAYA SYLLOGISM
/// Builds human-auditable, zero-hallucination logical deduction chains:
/// 1. Pratijna: The Thesis / Claim
/// 2. Hetu: The Causal Ground / Reason
/// 3. Udaharana: The Universal Precedent & Evidence
/// 4. Upanaya: The Subsumptive Application to Current Locus
/// 5. Nigamana: The Final Deductive Conclusion
/// ============================================================================

#[derive(Clone, Debug, PartialEq)]
pub struct PancavayavaProof {
    pub pratijna: String,  // Statement of fact
    pub hetu: String,      // Ground / active cause
    pub udaharana: String, // Rule / precedent / evidence
    pub upanaya: String,   // Verified instantiation
    pub nigamana: String,  // Conclusion
    pub confidence: f64,   // Epistemic certainty [0.0, 1.0]
}

impl PancavayavaProof {
    pub fn new(
        claim: &str,
        reason: &str,
        evidence: &str,
        application: &str,
        conclusion: &str,
        confidence: f64,
    ) -> Self {
        PancavayavaProof {
            pratijna: claim.to_string(),
            hetu: reason.to_string(),
            udaharana: evidence.to_string(),
            upanaya: application.to_string(),
            nigamana: conclusion.to_string(),
            confidence,
        }
    }

    /// Formats the proof as a structured, auditable string
    pub fn display_proof(&self) -> String {
        format!(
            "--------------------------------------------------------------------------------\n\
             [PANCAVAYAVA NYAYA PROOF - CERTAINTY: {:.1}%]\n\
             1. PRATIJNA  (Claim)       : {}\n\
             2. HETU      (Reason)      : {}\n\
             3. UDAHARANA (Precedent)   : {}\n\
             4. UPANAYA   (Application) : {}\n\
             5. NIGAMANA  (Conclusion)  : {}\n\
             --------------------------------------------------------------------------------",
            self.confidence * 100.0,
            self.pratijna,
            self.hetu,
            self.udaharana,
            self.upanaya,
            self.nigamana
        )
    }
}
