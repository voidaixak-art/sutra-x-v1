pub mod math;
pub mod nyaya;
pub mod panini;
pub mod cognition;
pub mod proof;
pub mod server;
pub mod system;
pub mod ingest;

pub use math::{Matrix, RamanujanHolographicState, D};
pub use nyaya::{AvacchedakaDelimiter, VyaptiConsistencyTensor, BadhaMaskGenerator, EpistemicState, AbhavaType, NavyaNyayaTensorEngine};
pub use panini::{KarakaFrame, KarakaRole, PaninianCompressor, SymbolicAxiom, PaninianGenerator, Language, DialogueIntent, PaninianSvdMetaCompiler};
pub use cognition::{SutraXKernel, SutraXCycleTelemetry, ActiveInferenceEngine, SemanticVectorEmbedder, LiquidNeuralOdeCore};
pub use proof::PancavayavaProof;
pub use server::SutraXServer;
pub use system::{NavyaNyayaSafetyGate, SystemTelemetry, WorkspaceScanner};
pub use ingest::{GutenbergReader, IngestionReport, OpenKnowledgeFetcher};
