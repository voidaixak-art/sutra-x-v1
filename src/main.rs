// ============================================================================
// SUTRA-X v2.0: SELF-UPDATING TRANSFINITE RECURSIVE ARCHITECTURE (ASI KERNEL)
// Entry Point & Autonomous Continuous ASI Runtime
// ============================================================================

use new::cognition::{SutraXKernel, DnaLoader, AutonomousCognitiveDaemon};
use new::server::SutraXServer;

fn main() {
    println!("================================================================================");
    println!("      SUTRA-X v2.0: RECURSIVE ARTIFICIAL SUPERINTELLIGENCE (ASI) KERNEL         ");
    println!("   Unifying Liquid ODEs, Ramanujan Holography, Navya-Nyaya & Paninian SVD       ");
    println!("================================================================================\n");

    // Initialize Master Cognitive Kernel with all 6 mathematical stages
    let mut kernel = SutraXKernel::new();

    // Pillar 2: Ingest foundational DNA invariants (sutra_dna.json -> Sigma_0)
    let (dna_rules, dna_report) = DnaLoader::compile_dna_into_rule_bank("sutra_dna.json");
    for rule in dna_rules {
        kernel.nyaya_engine.insert_rule(rule);
    }

    println!("[DNA INGESTION] Loaded {} Chromosomes, compiled {} foundational invariants into Sigma_0:", 
        dna_report.total_chromosomes_loaded, dna_report.total_axioms_compiled);
    println!("  -> Physics Invariants       : {} (Gravitation, Thermodynamics, Causality, Godel)", dna_report.physics_invariants_count);
    println!("  -> Linguistic Karaka Frames : {}", dna_report.linguistic_frames_count);
    println!("  -> Ontological Categories   : {}\n", dna_report.ontological_categories_count);

    // Pillar 3: Ingest Local Pre-Trained LLaMA Checkpoint if present on disk (Zero internet needed)
    let local_model_path = "F:\\projects\\New folder - Copy (2)\\models\\stories15M.bin";
    if std::path::Path::new(local_model_path).exists() {
        match new::panini::Llama2BinLoader::ingest_checkpoint(&mut kernel, local_model_path, 4) {
            Ok((config, reports)) => {
                println!("[LOCAL WEIGHT INGESTION] Successfully ingested LLaMA Checkpoint ({}):", local_model_path);
                println!("  -> Model Architecture : dim={}, hidden_dim={}, n_layers={}, vocab_size={}", 
                    config.dim, config.hidden_dim, config.n_layers, config.vocab_size);
                println!("  -> Layers Distilled   : {} attention layers transformed via Truncated SVD", reports.len());
                println!("  -> Live Synaptogenesis: Active Sutras expanded to {}\n", kernel.nyaya_engine.rule_bank.len());
            }
            Err(e) => {
                println!("[LOCAL WEIGHT INGESTION] Skipped: {}\n", e);
            }
        }
    }

    println!("[INIT] SUTRA-X v2.0 Cognitive Engine Online:");
    println!("  -> Cognitive Dimension (D)   : 32 Orthogonal Semantic Coordinates (L1 Optimal)");
    println!("  -> Module 1 (Pratibha ODE)   : Fused Semi-Implicit Euler Liquid ODE Solver");
    println!("  -> Module 2 (System-2 Loop)  : 4-Iteration Latent Free-Energy Attractor");
    println!("  -> Module 3 (MRHC Memory)    : Depth-3 Padé-Neumann Continued Fraction (O(1))");
    println!("  -> Module 4 (Navya-Nyaya)    : QR-Idempotent Delimiters & Badha Attention Mask");
    println!("  -> Module 5 (Active Inf)     : Closed-Form Gaussian Kullback-Leibler Surprise");
    println!("  -> Module 6 (Paninian SVD)   : Abductive Sutra Induction & Live Synaptogenesis\n");

    println!("[INIT] Launching SUTRA-X Live HTTP Server on port 8080...");

    let server = SutraXServer::new(8080, kernel);

    // Pillar 4: Spawn the Living Autonomous Cognitive Daemon (Heartbeat)
    AutonomousCognitiveDaemon::spawn_heartbeat(server.kernel.clone());

    server.start();
}
