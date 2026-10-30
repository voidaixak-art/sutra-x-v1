"""
================================================================================
SUTRA-X v2.0: MASTER ARCHITECTURAL CONFIGURATION (MODEL/CONFIG.PY)
Formal Mathematical Invariants & Hyperparameters for the Unified Cognitive Engine
================================================================================
Founder & Sovereign Authority: Akash Ji
Theoretical Reference: sutra_x_v2_clean.txt & sutra_x_master_equation_proof.md
================================================================================
"""

import os
import json
from dataclasses import dataclass, asdict, field
from typing import Dict, Any, Optional

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


@dataclass
class SutraXConfig:
    """
    Master Configuration & Mathematical Invariants for SUTRA-X v2.0.
    Directly parameterizes the coupled Tri-Level Master State Psi_t = [S_t, W_t, Sigma_t]^T.
    """

    # --------------------------------------------------------------------------
    # 1. Structural Dimensions & Semantic Geometry
    # --------------------------------------------------------------------------
    dim: int = 128                  # d: Orthogonal semantic coordinate dimension
    n_layers: int = 4               # Depth of SUTRA-X continuous cognitive layers
    n_heads: int = 4                # Number of attention heads (d_k = dim // n_heads = 32)
    vocab_size: int = 512           # V: BPE vocabulary size (trained from scratch)
    max_seq_len: int = 512          # Context horizon per processing window

    # --------------------------------------------------------------------------
    # 2. Module 1: Pratibha Liquid ODE Core (Semi-Implicit Euler Integration)
    # --------------------------------------------------------------------------
    dt: float = 0.05                # Delta t: Integration step size (unconditionally stable for all dt > 0)
    tau_base: float = 2.5           # tau_0: Baseline minimum time-constant offset
    eps_tau: float = 1e-4           # epsilon_tau: Minimum positive bound for softplus(W_tau * x + b_tau)

    # --------------------------------------------------------------------------
    # 3. Module 2: System-2 Latent Thinking Attractor
    # --------------------------------------------------------------------------
    k_rec: int = 4                  # K_rec: Internal recursive reasoning cycles per token
    gamma_rec: float = 0.1          # gamma_rec: Contracting predictive-coding attractor step (eta_rec < 2/sigma_max)

    # --------------------------------------------------------------------------
    # 4. Module 3: Madhava-Ramanujan Holographic State Compression (MRHC)
    # --------------------------------------------------------------------------
    depth: int = 3                  # Depth of nested continued fraction Padé resolvent (G_3 -> G_2 -> G_1)
    gamma_mem: float = 0.95         # Memory decay coefficient for S_t update
    safe_eps: float = 1e-6          # Safe Frobenius epsilon preventing 0/0 NaN on empty matrices

    # --------------------------------------------------------------------------
    # 5. Module 4: Navya-Nyaya Epistemic Delimiters & Badha Gate
    # --------------------------------------------------------------------------
    r_v: int = 16                   # Rank of Avacchedaka delimiter basis matrix U_v (r_v < d)
    gamma_nyaya: float = 1.0        # Weight of Navya-Nyaya contradiction loss L_Nyaya
    eta_proj: float = 0.1           # Step size for symbolic manifold projector P_Sigma

    # --------------------------------------------------------------------------
    # 6. Modules 5 & 6: Active Inference, Paninian SVD & Synaptogenesis
    # --------------------------------------------------------------------------
    theta_surprise: float = 0.5     # Discovery threshold for epistemic surprise D_KL(q || p)
    beta_kl: float = 0.1            # Weight of epistemic surprise in Variational Free Energy F_t
    beta_rewire: float = 0.001      # Synaptogenesis injection rate Delta W_syn = beta_rewire * (Pi_v * R* * Pi_v^T)
    tau_panini: float = 0.1         # SVD truncation threshold for Atidesha basis distillation
    max_rules: int = 64             # Maximum capacity of symbolic rule bank Sigma_t
    lambda_panini: float = 0.05     # Nuclear norm complexity weight K_Panini

    # --------------------------------------------------------------------------
    # 7. Sovereign Training & Optimization Dynamics
    # --------------------------------------------------------------------------
    lr: float = 3e-4                # Peak learning rate for AdamW
    min_lr: float = 3e-5            # Minimum cosine annealed learning rate
    weight_decay: float = 0.01      # L2 regularization weight decay
    warmup_ratio: float = 0.8       # Phase 1 Warmup ratio (first 80% steps: discover rules without weight injection)

    def validate(self) -> None:
        """
        Validates mathematical invariants to ensure zero numerical divergence.
        """
        assert self.dim > 0, "dim must be strictly positive"
        assert self.dim % self.n_heads == 0, f"dim ({self.dim}) must be divisible by n_heads ({self.n_heads})"
        assert self.n_layers >= 1, "n_layers must be >= 1"
        assert self.vocab_size >= 256, "vocab_size must be >= 256 for byte-level completeness"
        assert self.dt > 0.0, "dt must be strictly positive for semi-implicit Euler flow"
        assert self.tau_base > 0.0, "tau_base must be strictly positive"
        assert self.k_rec >= 1, "k_rec must be >= 1"
        assert 0.0 < self.gamma_rec < 1.0, "gamma_rec must be in (0, 1) for contractive attractor mapping"
        assert 0.0 < self.gamma_mem <= 1.0, "gamma_mem must be in (0, 1]"
        assert 0 < self.r_v < self.dim, f"r_v ({self.r_v}) must be strictly less than dim ({self.dim})"
        assert self.beta_rewire > 0.0, "beta_rewire must be strictly positive"
        assert self.theta_surprise > 0.0, "theta_surprise must be strictly positive"

    def to_dict(self) -> Dict[str, Any]:
        """Converts configuration dataclass to pure Python dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SutraXConfig":
        """Instantiates configuration from dictionary, ignoring unknown keys."""
        valid_keys = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        cfg = cls(**filtered)
        cfg.validate()
        return cfg

    def save_json(self, filepath: str) -> None:
        """Serializes configuration to JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, filepath: str) -> "SutraXConfig":
        """Loads and validates configuration from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

