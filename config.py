"""
================================================================================
SUTRA-X v2.0: MASTER ARCHITECTURAL CONFIGURATION
Directly derived from the 6 mathematical modules in sutra_x_v2_clean.txt
================================================================================
Founder & Sovereign Authority: Akash Ji
Architecture: Self-Updating Transfinite Recursive Architecture (SUTRA-X v2.0)
Language: Python 3.10+ with PyTorch
================================================================================
"""

import os
from dataclasses import dataclass, field

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


@dataclass
class SutraXConfig:
    """Master Configuration & Hyperparameters for SUTRA-X v2.0."""

    # --------------------------------------------------------------------------
    # 1. Architectural Dimensions
    # --------------------------------------------------------------------------
    dim: int = 128                  # d: Orthogonal semantic coordinate dimension
    n_layers: int = 4               # Number of SUTRA-X continuous cognitive layers
    n_heads: int = 4                # Number of attention heads (d_k = dim // n_heads = 32)
    vocab_size: int = 2048          # V: Learned BPE vocabulary size (trained from scratch)
    max_seq_len: int = 512          # Context horizon per processing window

    # --------------------------------------------------------------------------
    # 2. Module 1: Liquid Time-Constant Neural Core (Pratibha ODE)
    # --------------------------------------------------------------------------
    dt: float = 0.05                # Delta t: Semi-implicit Euler integration step size
    tau_base: float = 2.5           # tau_0: Minimum input-dependent time constant offset (calibrated for high retention)

    # --------------------------------------------------------------------------
    # 3. Module 2: System-2 Latent Thinking Attractor Loop
    # --------------------------------------------------------------------------
    k_rec: int = 4                  # K_rec: Internal recursive reasoning cycles per token
    gamma_rec: float = 0.1          # gamma_rec: Contracting predictive-coding attractor step

    # --------------------------------------------------------------------------
    # 4. Module 3: Madhava-Ramanujan Holographic State Compression (MRHC)
    # --------------------------------------------------------------------------
    cf_depth: int = 3               # Depth of nested Padé-Neumann continued fraction resolvents
    gamma_mem: float = 0.95         # Memory persistence factor for holographic state S_t
    frobenius_clamp: float = 2.0    # Maximum spectral norm bound (<= sqrt(d)) for stability

    # --------------------------------------------------------------------------
    # 5. Module 4: Navya-Nyaya Tensor Logic, Delimiters & Badha Mask
    # --------------------------------------------------------------------------
    rank_v: int = 16                # r_v: Avacchedaka delimiter subspace rank (r_v < dim)
    max_sutras: int = 32            # M_max: Maximum capacity of active symbolic rule bank
    gamma_proj: float = 0.1         # Riemannian manifold projection rate P_Sigma
    badha_penalty: float = 1e9      # Differentiable training mask penalty scale (-1e9)

    # --------------------------------------------------------------------------
    # 6. Module 5: Active Inference & Variational Free Energy (F_t)
    # --------------------------------------------------------------------------
    beta_kl: float = 0.5            # Weight for epistemic surprise D_KL(q || p)
    lambda_panini: float = 0.01     # Weight for Paninian Kolmogorov rule complexity K_Panini
    gamma_nyaya: float = 1.0        # Weight for Navya-Nyaya contradiction loss L_Nyaya

    # --------------------------------------------------------------------------
    # 7. Module 6: Paninian SVD Meta-Compiler & Synaptogenesis (Gamma_rewire)
    # --------------------------------------------------------------------------
    theta_surprise: float = 1.2     # Discovery threshold: D_KL > theta triggers rule induction
    sigma_panini: float = 0.05      # Singular value truncation cutoff for SVD compression
    gamma_rewire: float = 0.02      # Synaptic weight injection rate into W_Q and W_V

    # --------------------------------------------------------------------------
    # 8. Scratch Training & Optimization Settings
    # --------------------------------------------------------------------------
    learning_rate: float = 1e-3     # eta: Base optimization rate
    weight_decay: float = 0.01      # AdamW L2 regularization
    grad_clip: float = 1.0          # Gradient norm clipping
    device: str = field(default_factory=lambda: "cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu")

    def __post_init__(self):
        """Validates all mathematical and dimensional invariants."""
        assert self.dim % self.n_heads == 0, (
            f"Dimension {self.dim} must be divisible by head count {self.n_heads}"
        )
        assert self.rank_v < self.dim, (
            f"Avacchedaka rank r_v ({self.rank_v}) must be strictly less than dimension {self.dim}"
        )
        assert self.dt > 0, "Time step dt must be positive for Lyapunov stability"
        assert self.cf_depth >= 1, "Continued fraction depth must be at least 1"

    @property
    def head_dim(self) -> int:
        """Dimension per attention head: d_k = d / H."""
        return self.dim // self.n_heads
