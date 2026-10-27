"""
================================================================================
SUTRA-X v2.0: MODULE 2 — TEST-TIME RECURSIVE SYSTEM-2 THINKING ATTRACTOR
Contracting Predictive-Coding Attractor Minimizing Prior-Recognition Latent Gap
================================================================================
Founder & Sovereign Authority: Akash Ji
Theoretical Reference: sutra_x_v2_clean.txt (Section 3, Module 2)
Mathematical Formulation:
    For cycle k = 0, 1, ..., K_rec - 1:
        Step 2.1 (Internal Query & Prior Readout):
            q_t^(k)   = W_Q * h_t^(k)
            mu_p^(k)  = S_{t-1} * q_t^(k)
            mu_q^(k)  = W_{mu_q} * h_t^(k) + b_{mu_q}
        Step 2.2 (Contracting Predictive-Coding Attractor Update):
            h_t^(k+1) = h_t^(k) - eta_rec * ( mu_q^(k) - mu_p^(k) )

    Final Projection (k = K_rec):
        q_t = W_Q * h_t^(K_rec)
        k_t = W_K * h_t^(K_rec)
        v_t = W_V * h_t^(K_rec)
================================================================================
Properties:
1. Test-Time Thinking: Allows test-time computation to align intuitive ODE state
   with holographic long-term memory S_{t-1}.
2. Energy Minimization: Iteratively minimizes epistemic prediction error gap.
3. Dual Backend: High-performance NumPy 2.x and PyTorch native autograd.
================================================================================
"""

import sys
import math
from typing import Optional, Tuple, List, Union

# Ensure clean UTF-8 console output on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    except Exception:
        pass

import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = object
    HAS_TORCH = False

from config import SutraXConfig

DEFAULT_CONFIG = SutraXConfig()


class System2AttractorNumPy:
    """
    High-Performance Pure NumPy Implementation of Module 2: System-2 Attractor.
    Guarantees 100% operational sovereignty in pure Python 3.14+ environments.
    """

    def __init__(self, config: Optional[SutraXConfig] = None):
        self.cfg = config or DEFAULT_CONFIG
        self.d = self.cfg.dim
        self.k_rec = self.cfg.k_rec
        self.eta_rec = self.cfg.gamma_rec

        # Reproducible weight initialization
        rng = np.random.default_rng(42)
        scale = 1.0 / math.sqrt(self.d)

        # Projection weights scaled by 1/sqrt(d)
        self.W_Q = rng.normal(0.0, scale, size=(self.d, self.d)).astype(np.float32)
        self.W_K = rng.normal(0.0, scale, size=(self.d, self.d)).astype(np.float32)
        self.W_V = rng.normal(0.0, scale, size=(self.d, self.d)).astype(np.float32)

        # Recognition prior-matching head initialized near Identity for positive-definite attractor contraction
        self.W_mu_q = (np.eye(self.d, dtype=np.float32) + 0.01 * rng.normal(0.0, scale, size=(self.d, self.d))).astype(np.float32)
        self.b_mu_q = np.zeros(self.d, dtype=np.float32)

    def iterate(
        self,
        h_t: np.ndarray,
        S_prev: np.ndarray,
        k_steps: Optional[int] = None,
        eta: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[float]]:
        """
        Executes K_rec recursive System-2 thinking cycles on latent state h_t.

        Parameters:
            h_t: Input latent state from Liquid ODE in R^{B x d} or R^d
            S_prev: Holographic memory state from MRHC in R^{B x d x d} or R^{d x d}
            k_steps: Optional override for K_rec cycles
            eta: Optional override for attractor step size eta_rec

        Returns:
            h_final: Converged thinking state in R^{B x d}
            q_t: Final Query vector in R^{B x d}
            k_t: Final Key vector in R^{B x d}
            v_t: Final Value vector in R^{B x d}
            energy_history: List of prediction error energies across cycles
        """
        cycles = k_steps if k_steps is not None else self.k_rec
        step_eta = eta if eta is not None else self.eta_rec

        is_1d = (h_t.ndim == 1)
        if is_1d:
            h_curr = h_t[np.newaxis, :].copy()
            S_mat = S_prev[np.newaxis, :, :] if S_prev.ndim == 2 else S_prev.copy()
        else:
            h_curr = h_t.copy()
            S_mat = S_prev

        B = h_curr.shape[0]
        energy_history: List[float] = []

        # K_rec internal recursive thinking cycles
        for k in range(cycles):
            # Step 2.1: Internal Query & Prior Readout
            # q_t^(k) = W_Q * h_t^(k)  => shape: (B, d)
            q_k = h_curr @ self.W_Q.T

            # mu_p^(k) = S_{t-1} * q_t^(k)
            # Batch matrix-vector multiplication: (B, d, d) @ (B, d, 1) -> (B, d)
            mu_p_k = np.einsum("bij,bj->bi", S_mat, q_k)

            # mu_q^(k) = W_{mu_q} * h_t^(k) + b_{mu_q}  => shape: (B, d)
            mu_q_k = h_curr @ self.W_mu_q.T + self.b_mu_q

            # Prediction error gap & energy tracking
            gap = mu_q_k - mu_p_k
            energy = 0.5 * float(np.mean(np.sum(gap ** 2, axis=-1)))
            energy_history.append(energy)

            # Step 2.2: Contracting Predictive-Coding Attractor Update
            # h_t^(k+1) = h_t^(k) - eta_rec * ( mu_q^(k) - mu_p^(k) )
            h_curr = h_curr - step_eta * gap

        # Final projections after K_rec reasoning cycles
        q_t = h_curr @ self.W_Q.T
        k_t = h_curr @ self.W_K.T
        v_t = h_curr @ self.W_V.T

        if is_1d:
            return h_curr[0], q_t[0], k_t[0], v_t[0], energy_history
        return h_curr, q_t, k_t, v_t, energy_history


if HAS_TORCH:
    class System2AttractorPyTorch(nn.Module):
        """
        PyTorch Native Implementation of Module 2: System-2 Attractor with Autograd.
        """

        def __init__(self, config: Optional[SutraXConfig] = None):
            super().__init__()
            self.cfg = config or DEFAULT_CONFIG
            self.d = self.cfg.dim
            self.k_rec = self.cfg.k_rec
            self.eta_rec = self.cfg.gamma_rec

            # Projections
            self.W_Q = nn.Linear(self.d, self.d, bias=False)
            self.W_K = nn.Linear(self.d, self.d, bias=False)
            self.W_V = nn.Linear(self.d, self.d, bias=False)

            # Recognition head
            self.W_mu_q = nn.Linear(self.d, self.d, bias=True)

            self._init_weights()

        def _init_weights(self):
            nn.init.xavier_uniform_(self.W_Q.weight)
            nn.init.xavier_uniform_(self.W_K.weight)
            nn.init.xavier_uniform_(self.W_V.weight)
            nn.init.eye_(self.W_mu_q.weight)
            nn.init.zeros_(self.W_mu_q.bias)

        def forward(
            self,
            h_t: torch.Tensor,
            S_prev: torch.Tensor,
            k_steps: Optional[int] = None,
            eta: Optional[float] = None
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[float]]:
            cycles = k_steps if k_steps is not None else self.k_rec
            step_eta = eta if eta is not None else self.eta_rec

            h_curr = h_t
            energy_history: List[float] = []

            for k in range(cycles):
                # Step 2.1: Internal Query & Prior Readout
                q_k = self.W_Q(h_curr)
                # S_prev: (B, d, d), q_k: (B, d) => (B, d)
                mu_p_k = torch.bmm(S_prev, q_k.unsqueeze(-1)).squeeze(-1)
                mu_q_k = self.W_mu_q(h_curr)

                gap = mu_q_k - mu_p_k
                energy = 0.5 * torch.mean(torch.sum(gap ** 2, dim=-1)).item()
                energy_history.append(energy)

                # Step 2.2: Contracting Attractor Update
                h_curr = h_curr - step_eta * gap

            q_t = self.W_Q(h_curr)
            k_t = self.W_K(h_curr)
            v_t = self.W_V(h_curr)

            return h_curr, q_t, k_t, v_t, energy_history
