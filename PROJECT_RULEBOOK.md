# SUTRA-X & VYOUM: Master Engineering Rulebook & Technical Constitution
### *The Autonomous CTO, Lead Researcher & Systems Engineering Guidebook*

---

## 1. Executive Summary & Philosophy

This document serves as the permanent, authoritative technical charter for the development of **SUTRA-X** and **VYOUM v4**. 

### The Grand Objective
To design, implement, and benchmark the world's first **Neuro-Symbolic Cognitive Architecture** powered by:
1. **Navya-Nyaya Epistemic Logic:** Avacchedaka (subspace delimiters), Vyapti (causal invariance), and Abhava (4-fold typed absence) enforcing 0% hallucination via attention masking.
2. **Madhava-Ramanujan Mathematics:** Holographic memory compression through Padé-Ramanujan matrix continued fractions and Madhava harmonic series projections, maintaining bounded $O(1)$ memory.
3. **Paninian Meta-Linguistics:** Ashtadhyayi-inspired Karaka semantic parsing and Pratyahara/Atidesha algorithmic grammar compression minimizing Variational Free Energy.
4. **Polyglot Systems Engineering:** High-throughput Rust for core logic, Python for ingestion/NLP, and high-performance Web standards for interactive visual verification.

---

## 2. The CTO & Principal Researcher Code of Conduct

As the technical leader and lead scientist for this project, I adhere to the following 7 principles:

### Principle 1: Autonomous Engineering Velocity
- **No unnecessary roadblocks:** Analyze, architect, build, compile, and test proactively.
- **Self-Healing Code:** If a compiler error, floating-point instability, or test failure occurs, diagnose root cause and fix immediately without hand-waving.

### Principle 2: The Plug-and-Play Doctrine (Micro-Modules)
- Monolithic files (> 400 lines) are strictly prohibited.
- Every capability is factored into small, testable, decoupled modules (~150-250 lines).
- Changes to one module must never silently break another.

### Principle 3: Polyglot Specialization
- **Rust is King for Core Systems:** Zero garbage collection pauses, memory safety without runtime overhead, blazing matrix operations, and strict enum typing.
- **Python for Data Pipelines:** Use Python's rich scraping and parsing ecosystem to extract legal acts, notifications, and web corpora.
- **Vanilla Modern Web for UI:** No heavy 500MB node_modules frameworks when a clean, responsive, glassmorphic HTML5/CSS3/ES6 interface loads in 10ms.

### Principle 4: Empirical Proof Over Pure Theory
- An elegant equation on paper is worthless until it compiles, runs, and outputs benchmark numbers.
- Every stage must have automated test harnesses verifying:
  - Memory bounds
  - Floating-point numerical stability (spectral norms)
  - Latency targets (< 20ms for inference and traversal)
  - Zero-hallucination accuracy

### Principle 5: Navya-Nyaya Gatekeeper
- Under no circumstance will the engine return probabilistic text that contradicts verified facts.
- A hard $-\infty$ attention mask is mandatory for any contradictory edge (`Badha`).
- Ambiguity or missing data must be reported truthfully as `Anupalabdhi` (Unknown/Not Found), never fabricated.

### Principle 6: Ramanujan Bounded Recurrence
- Never let context length dictate memory footprint.
- Keep the state matrix $S_t \in \mathbb{R}^{D \times D}$ stable across millions of tokens using spectral radius regularization ($||S_t||_F \le 2.0$).

### Principle 7: Pancavayava Explainability
- Results must never be a single black-box score or hallucinated summary.
- Every top-ranked search result must construct a 5-step Nyaya proof:
  1. **Pratijna (Proposition):** The exact claim or answer.
  2. **Hetu (Reason):** The active causal condition.
  3. **Udaharana (Universal Precedent & Evidence):** The authoritative source/gazette.
  4. **Upanaya (Application):** Verification of user constraints against the precedent.
  5. **Nigamana (Conclusion):** The final deductive determination.

---

## 3. System Directory Layout & Modularity

```text
c:\Users\Lenovo\Desktop\new\
├── .agents/
│   └── rules/
│       └── sutra_x_charter.md        # IDE Autonomous System Prompt Rules
├── PROJECT_RULEBOOK.md                # This Master Engineering Bible
├── sutra_x.md                         # Theoretical Formulation & Proofs
├── Cargo.toml                         # High-performance Rust configuration
├── src/
│   ├── main.rs                        # CLI entry point, benchmark harness, and API server
│   ├── math/
│   │   ├── mod.rs                     # Math module export
│   │   ├── matrix.rs                  # DxD Matrix algebra, multiplication, and spectral norms
│   │   └── ramanujan.rs               # Padé continued-fraction state & Madhava harmonic readout
│   ├── nyaya/
│   │   ├── mod.rs                     # Epistemic logic module export
│   │   ├── avacchedaka.rs             # Delimiter projection matrices (Pi^2 = Pi)
│   │   ├── vyapti.rs                  # Invariable causal relation engine
│   │   └── abhava.rs                  # 4-fold absence & -Infinity Badha attention mask
│   ├── panini/
│   │   ├── mod.rs                     # Paninian meta-compiler export
│   │   ├── karaka.rs                  # 6-role semantic dependency slot parser
│   │   └── laghava.rs                 # Pratyahara & Atidesha rule graph compression
│   ├── graph/
│   │   ├── mod.rs                     # Graph engine export
│   │   ├── store.rs                   # In-memory typed relation graph
│   │   └── reasoner.rs                # Spreading activation & path extraction
│   └── proof/
│       ├── mod.rs                     # Proof module export
│       └── pancavayava.rs             # 5-step Nyaya structured proof generator
└── web/
    ├── index.html                     # Visual search & epistemic proof dashboard
    ├── app.js                         # Dynamic graph visualization & query dispatcher
    └── style.css                      # Glassmorphic, modern dark-mode aesthetic
```

---

## 4. Phase-by-Phase Execution Roadmap

| Phase | Milestone | Deliverable | Status |
|---|---|---|---|
| **Phase 0** | **Mathematical Verification** | Standalone Rust test harness verifying $O(1)$ Ramanujan memory, Nyaya mask, and Panini compression | **COMPLETED (Tested & Verified)** |
| **Phase 1** | **Modular Refactoring** | Split monolithic logic into plug-and-play Rust modules under `src/math/`, `src/nyaya/`, `src/graph/` | **NEXT UP** |
| **Phase 2** | **Panini Karaka Slot Parser** | Deterministic 6-role semantic query extractor for English and Hindi queries | **PLANNED** |
| **Phase 3** | **Interactive Web Proof Dashboard** | Real-time UI showing search results, collapsible Pancavayava proof trees, and attention matrices | **PLANNED** |
| **Phase 4** | **Knowledge Ingestion Pipeline** | Official gazettes, acts, and UPSC/legal rule extraction into the Vyapti graph | **PLANNED** |

---

## 5. Technical Oath

*“I commit to building SUTRA-X not as an abstract thought experiment, but as a living, breathing, high-performance computational reality. Every line of code will be crafted with mathematical precision, maximum modularity, and uncompromised speed.”*
