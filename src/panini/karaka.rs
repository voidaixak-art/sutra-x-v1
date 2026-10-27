/// ============================================================================
/// PANINIAN META-COMPILER: KARAKA SEMANTIC ROLE ENGINE
/// Implements the 6 classical semantic roles of Panini's Ashtadhyayi:
/// 1. Karta (Agent / Svatantrah Karta)
/// 2. Karma (Patient / Target / Karturipsitatamam Karma)
/// 3. Karana (Instrument / Means / Sadhakatamam Karanam)
/// 4. Sampradana (Beneficiary / Karmana Yamabhipraiti Sa Sampradanam)
/// 5. Apadana (Source / Origin / Dhruvamapaye'padanam)
/// 6. Adhikarana (Locus / Substratum / Aadharo'dhikaranam)
/// ============================================================================

use crate::math::D;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KarakaRole {
    Karta,      // Agent (Who acts)
    Karma,      // Target/Patient (Whom/What is acted upon)
    Karana,     // Means/Instrument (By what tool/criterion)
    Sampradana, // Beneficiary (For whose benefit)
    Apadana,    // Source/Origin (From where/from what previous state)
    Adhikarana, // Locus/Substratum (In what domain/time/jurisdiction)
}

#[derive(Clone, Debug, PartialEq)]
pub struct KarakaSlot {
    pub role: KarakaRole,
    pub entity_token: String,
    pub embedding: [f64; D],
    pub confidence: f64,
}

#[derive(Clone, Debug, Default)]
pub struct KarakaFrame {
    pub slots: Vec<KarakaSlot>,
}

impl KarakaFrame {
    pub fn new() -> Self {
        KarakaFrame { slots: Vec::new() }
    }

    pub fn insert_slot(&mut self, role: KarakaRole, token: String, embedding: [f64; D], confidence: f64) {
        self.slots.push(KarakaSlot {
            role,
            entity_token: token,
            embedding,
            confidence,
        });
    }

    pub fn get_slot(&self, role: KarakaRole) -> Option<&KarakaSlot> {
        self.slots.iter().find(|s| s.role == role)
    }

    /// Evaluates structural compositionality: Agent != Patient asymmetry
    pub fn is_structurally_distinct(&self) -> bool {
        let karta = self.get_slot(KarakaRole::Karta);
        let karma = self.get_slot(KarakaRole::Karma);
        match (karta, karma) {
            (Some(k1), Some(k2)) => k1.entity_token != k2.entity_token,
            _ => true,
        }
    }
}
