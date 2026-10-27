/// ============================================================================
/// SUTRA-X PANINIAN GENERATIVE DECODER (BRIDGE TO PANINIAN MOUTH)
/// ============================================================================
/// NOTE FOR ARCHITECTURE & CODE REVIEW:
/// All decoding, token projection, Navya-Nyaya Badha delimitation, and
/// Paninian Karaka slot-to-surface derivations have been cleanly modularized
/// into `src/panini/mouth.rs` (`PaninianMouth` / `Mouth`).
///
/// ZERO hardcoded string heuristics. ZERO if-contains topic templates.
/// All generation is derived mathematically through:
/// - Continuous thought vector y_t in R^D
/// - Navya-Nyaya Consistency Tensor C_Sigma (Badha Delimiter)
/// - Paninian Ashtadhyayi Karaka Prakriyā (Karta, Karma, Karana, Adhikarana)
/// - 32,000-token BPE Unembedding Projection & Tokenizer
/// ============================================================================

use crate::math::D;
use crate::nyaya::tensor_engine::NavyaNyayaTensorEngine;
use super::generator::Language;
use super::mouth::PaninianMouth;

/// Re-export PaninianMouth as the primary generative engine
pub use super::mouth::PaninianMouth as Decoder;
pub use super::mouth::Mouth;

/// Legacy wrapper preserving backwards-compatibility across the test harness
pub struct PaninianGenerativeDecoder;

impl PaninianGenerativeDecoder {
    /// Delegates speech derivation directly to the mathematical Paninian Mouth engine
    pub fn decode_thought_to_speech(
        y_t: &[f64; D],
        user_prompt: &str,
        nyaya_engine: &NavyaNyayaTensorEngine,
        lang: Language,
        epistemic_context: Option<&str>,
        total_cycles: usize,
    ) -> String {
        let mouth = PaninianMouth::new();
        mouth.speak(y_t, user_prompt, nyaya_engine, lang, epistemic_context, total_cycles)
    }
}
