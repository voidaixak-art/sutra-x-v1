"""
================================================================================
SUTRA-X v2.0: MODULE 3 — MADHAVA-RAMANUJAN HOLOGRAPHIC MEMORY (MRHC)
O(1) Context Holographic Matrix Compression via Depth-3 Continued Fractions
================================================================================
Founder & Sovereign Authority: Akash Ji
Theoretical Reference: sutra_x_v2_clean.txt (Section 3, Module 3)
Mathematical Formulation:
    Step 3.1: Rank-1 Associative Impulse
        U_t = k_t * v_t^T  in R^{d x d}
    Step 3.2: Dynamic Spectral Decay Gates (m = 1, 2, 3)
        alpha_{m,t} = softplus( w_m^T * h_t + b_m )
    Step 3.3: Depth-3 Matrix Continued-Fraction Resolvent (Pade-Neumann)
        M_hat = M / ( ||M||_F + 1 )
        Psi_inv(M) = I_d - M_hat + M_hat^2
        G_3 = Psi_inv( alpha_{3,t} * S_{t-3} )
        G_2 = Psi_inv( alpha_{2,t} * S_{t-2} * G_3 )
        G_1 = Psi_inv( alpha_{1,t} * S_{t-1} * G_2 )
    Step 3.4: Holographic State Update & Frobenius Clamping
        S_t^(raw) = gamma_mem * ( G_1 * S_{t-1} ) + U_t
        S_t = S_t^(raw) if ||S_t^(raw)||_F <= c_frob else c_frob * S_t^(raw) / ||S_t^(raw)||_F
    Step 3.5: 5th-Order Madhava Non-Linear Harmonic Projection
        Phi(S_t) = S_t - (1/6) * S_t^3 + (1/120) * S_t^5
================================================================================
Properties:
1. O(1) Memory Footprint: Constant d x d memory replaces O(N^2) KV-cache.
2. Continued Fraction Rational Poles: Captures deep recursive periodicities.
3. Lyapunov Stability: Frobenius clamping guarantees zero spectral explosion.
4. Dual Backend: High-performance NumPy 2.x and PyTorch native autograd.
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
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = object
    F = None
    HAS_TORCH = False

from config import SutraXConfig

DEFAULT_CONFIG = SutraXConfig()


def softplus_np(x: np.ndarray) -> np.ndarray:
    """Numerically stable Softplus for NumPy."""
    return np.where(x > 30.0, x, np.log1p(np.exp(np.clip(x, -50.0, 30.0))))


class RamanujanMemoryNumPy:
    """
    High-Performance Pure NumPy Implementation of Module 3: MRHC Memory.
    Guarantees 100% operational sovereignty in pure Python 3.14+ environments.
    """

    def __init__(self, config: Optional[SutraXConfig] = None):
        self.cfg = config or DEFAULT_CONFIG
        self.d = self.cfg.dim
        self.cf_depth = self.cfg.cf_depth
        self.gamma_mem = self.cfg.gamma_mem
        self.c_frob = self.cfg.frobenius_clamp

        # Gate weights for alpha_{1,t}, alpha_{2,t}, alpha_{3,t}
        rng = np.random.default_rng(42)
        scale = 1.0 / math.sqrt(self.d)

        self.W_gates = rng.normal(0.0, scale, size=(self.cf_depth, self.d)).astype(np.float32)
        self.b_gates = np.zeros(self.cf_depth, dtype=np.float32)

        # Pre-allocated Identity matrix
        self.I_d = np.eye(self.d, dtype=np.float32)

    def init_state(self, batch_size: int = 1) -> List[np.ndarray]:
        """
        Initializes historical buffer of 3 state matrices [S_{t-1}, S_{t-2}, S_{t-3}].
        Each state matrix is R^{B x d x d}.
        """
        return [np.zeros((batch_size, self.d, self.d), dtype=np.float32) for _ in range(self.cf_depth)]

    def pade_neumann_resolvent(self, M: np.ndarray) -> np.ndarray:
        """
        Computes the normalized rational resolvent:
            Psi_inv(M) = I_d - M_hat + M_hat^2
            where M_hat = M / ( ||M||_F + 1 )
        M shape: (B, d, d)
        """
        # Safe Frobenius norm per batch item: shape (B, 1, 1) (Zero-NaN guarantee)
        frob_norm = np.sqrt(np.sum(M * M, axis=(-2, -1), keepdims=True) + 1e-6)
        M_hat = M / (frob_norm + 1.0)

        # M_hat^2 = M_hat @ M_hat
        M_hat_sq = M_hat @ M_hat

        # Psi_inv = I_d - M_hat + M_hat^2
        Psi = self.I_d[np.newaxis, :, :] - M_hat + M_hat_sq
        return Psi

    def madhava_projection(self, S: np.ndarray) -> np.ndarray:
        """
        5th-Order Madhava Non-Linear Harmonic Projection:
            Phi(S) = S - (1/6) * S^3 + (1/120) * S^5
        S shape: (B, d, d)
        """
        S_2 = S @ S
        S_3 = S_2 @ S
        S_5 = S_3 @ S_2
        Phi = S - (1.0 / 6.0) * S_3 + (1.0 / 120.0) * S_5
        return Phi

    def step(
        self,
        k_t: np.ndarray,
        v_t: np.ndarray,
        h_t: np.ndarray,
        history: List[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        """
        Updates the holographic state matrix S_t via Depth-3 Continued Fractions.

        Parameters:
            k_t: Key vector in R^{B x d} or R^d
            v_t: Value vector in R^{B x d} or R^d
            h_t: System-2 latent state in R^{B x d} or R^d
            history: List of 3 previous states [S_{t-1}, S_{t-2}, S_{t-3}]

        Returns:
            S_t: Updated holographic state in R^{B x d x d}
            Phi_S_t: Madhava non-linear harmonic projected memory state in R^{B x d x d}
            new_history: Updated historical buffer [S_t, S_{t-1}, S_{t-2}]
        """
        is_1d = (k_t.ndim == 1)
        if is_1d:
            k_t = k_t[np.newaxis, :]
            v_t = v_t[np.newaxis, :]
            h_t = h_t[np.newaxis, :]
            hist = [s[np.newaxis, :, :] if s.ndim == 2 else s for s in history]
        else:
            hist = history

        B = k_t.shape[0]
        S_prev1, S_prev2, S_prev3 = hist[0], hist[1], hist[2]

        # Step 3.1: Rank-1 Associative Impulse U_t = k_t * v_t^T  => shape: (B, d, d)
        U_t = np.einsum("bi,bj->bij", k_t, v_t)

        # Step 3.2: Dynamic Spectral Decay Gates alpha_{m,t} = softplus( W_gates * h_t + b_gates )
        if self.W_gates.shape == (self.d, self.cf_depth):
            W_g = self.W_gates
        elif self.W_gates.shape == (self.cf_depth, self.d):
            W_g = self.W_gates.T
        elif self.W_gates.shape[0] >= self.d:
            W_g = self.W_gates[:self.d, :self.cf_depth]
        else:
            W_g = self.W_gates.T[:self.d, :self.cf_depth]
        gate_logits = h_t @ W_g + self.b_gates  # (B, 3)
        alpha = softplus_np(gate_logits)                   # (B, 3)

        alpha1 = alpha[:, 0:1, np.newaxis]  # (B, 1, 1)
        alpha2 = alpha[:, 1:2, np.newaxis]  # (B, 1, 1)
        alpha3 = alpha[:, 2:3, np.newaxis]  # (B, 1, 1)

        # Step 3.3: Depth-3 Nested Matrix Continued-Fraction Evaluation (Bottom to Top)
        # G_3 = Psi_inv( alpha_{3,t} * S_{t-3} )
        G_3 = self.pade_neumann_resolvent(alpha3 * S_prev3)

        # G_2 = Psi_inv( alpha_{2,t} * S_{t-2} * G_3 )
        G_2 = self.pade_neumann_resolvent(alpha2 * (S_prev2 @ G_3))

        # G_1 = Psi_inv( alpha_{1,t} * S_{t-1} * G_2 )
        G_1 = self.pade_neumann_resolvent(alpha1 * (S_prev1 @ G_2))

        # Step 3.4: Holographic State Update & Frobenius Clamping (sutra_x_v2_clean.txt Module 3)
        # S_raw = gamma_mem * S_{t-1} + U_t * G_1
        U_filtered = U_t @ G_1
        S_raw = self.gamma_mem * S_prev1 + U_filtered

        # Safe Frobenius norm clamping: ||S_t||_F <= c_frob (Lyapunov spectral stability & Zero-NaN)
        frob = np.sqrt(np.sum(S_raw * S_raw, axis=(-2, -1), keepdims=True) + 1e-6)
        scale_factor = np.where(frob > self.c_frob, self.c_frob / (frob + 1e-8), 1.0)
        S_t = S_raw * scale_factor

        # Step 3.5: 5th-Order Madhava Non-Linear Harmonic Projection
        Phi_S_t = self.madhava_projection(S_t)

        new_history = [S_t, S_prev1, S_prev2]

        if is_1d:
            return S_t[0], Phi_S_t[0], [s[0] for s in new_history]
        return S_t, Phi_S_t, new_history


if HAS_TORCH:
    class RamanujanMemoryPyTorch(nn.Module):
        """
        PyTorch Native Implementation of Module 3: MRHC Memory with Autograd.
        """

        def __init__(self, config: Optional[SutraXConfig] = None):
            super().__init__()
            self.cfg = config or DEFAULT_CONFIG
            self.d = self.cfg.dim
            self.cf_depth = self.cfg.cf_depth
            self.gamma_mem = self.cfg.gamma_mem
            self.c_frob = self.cfg.frobenius_clamp

            self.W_gates = nn.Linear(self.d, self.cf_depth, bias=True)
            self._init_weights()

        def _init_weights(self):
            nn.init.xavier_uniform_(self.W_gates.weight)
            nn.init.zeros_(self.W_gates.bias)

        def pade_neumann_resolvent(self, M: torch.Tensor) -> torch.Tensor:
            B = M.shape[0]
            I_d = torch.eye(self.d, device=M.device, dtype=M.dtype).unsqueeze(0).expand(B, -1, -1)
            # Safe Frobenius norm with epsilon (Zero-NaN Autograd guarantee)
            frob_norm = torch.sqrt(torch.sum(M * M, dim=(-2, -1), keepdim=True) + 1e-6)
            M_hat = M / (frob_norm + 1.0)
            M_hat_sq = torch.bmm(M_hat, M_hat)
            return I_d - M_hat + M_hat_sq

        def madhava_projection(self, S: torch.Tensor) -> torch.Tensor:
            S_2 = torch.bmm(S, S)
            S_3 = torch.bmm(S_2, S)
            S_5 = torch.bmm(S_3, S_2)
            return S - (1.0 / 6.0) * S_3 + (1.0 / 120.0) * S_5

        def forward(
            self,
            k_t: torch.Tensor,
            v_t: torch.Tensor,
            h_t: torch.Tensor,
            history: List[torch.Tensor]
        ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
            S_prev1, S_prev2, S_prev3 = history[0], history[1], history[2]

            # Step 3.1: Rank-1 Associative Impulse U_t = k_t * v_t^T
            U_t = torch.bmm(k_t.unsqueeze(-1), v_t.unsqueeze(1))

            # Step 3.2: Dynamic Spectral Gates
            alpha = F.softplus(self.W_gates(h_t))
            alpha1 = alpha[:, 0:1].unsqueeze(-1)
            alpha2 = alpha[:, 1:2].unsqueeze(-1)
            alpha3 = alpha[:, 2:3].unsqueeze(-1)

            # Step 3.3: Continued Fractions
            G_3 = self.pade_neumann_resolvent(alpha3 * S_prev3)
            G_2 = self.pade_neumann_resolvent(alpha2 * torch.bmm(S_prev2, G_3))
            G_1 = self.pade_neumann_resolvent(alpha1 * torch.bmm(S_prev1, G_2))

            # Step 3.4: Holographic State Update & Frobenius Clamping (sutra_x_v2_clean.txt Module 3)
            # S_raw = gamma_mem * S_{t-1} + U_t * G_1
            U_filtered = torch.bmm(U_t, G_1)
            S_raw = self.gamma_mem * S_prev1 + U_filtered
            # Safe Frobenius norm with epsilon (Zero-NaN Autograd guarantee)
            frob = torch.sqrt(torch.sum(S_raw * S_raw, dim=(-2, -1), keepdim=True) + 1e-6)
            scale_factor = torch.where(frob > self.c_frob, self.c_frob / (frob + 1e-8), torch.ones_like(frob))
            S_t = S_raw * scale_factor

            # Step 3.5: Madhava Projection
            Phi_S_t = self.madhava_projection(S_t)
            new_history = [S_t, S_prev1, S_prev2]

            return S_t, Phi_S_t, new_history
