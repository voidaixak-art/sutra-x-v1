"""
================================================================================
SUTRA-X v2.0: MODULE 1 — LIQUID-STATE NEURAL ODE ENGINE (PRATIBHA)
Continuous-Time Non-Linear Neural State Evolution via Fused Semi-Implicit Euler
================================================================================
Founder & Sovereign Authority: Akash Ji
Theoretical Reference: sutra_x_v2_clean.txt (Section 3, Module 1)
Mathematical Formulation:
    dh(t)/dt = -[ 1 / tau(x_t) + |g(x_t, h(t))| ] * h(t) + g(x_t, h(t)) * A_syn
Unconditionally Stable Fused Semi-Implicit Euler Solver (Step size dt > 0):
    1. g_t   = tanh( W_in * x_t + W_rec * h_{t-1} + b_g )
    2. tau_t = softplus( W_tau * x_t + b_tau ) + tau_0
    3. h_t   = [ h_{t-1} + dt * (g_t * A_syn) ] / [ 1 + dt * (1 / tau_t + |g_t|) ]
================================================================================
Properties:
1. Unconditional L-2 Contraction: Denominator > 1 guarantees zero explosion (no NaN/Inf).
2. Input-Adaptive Fluid Time-Constant: Fast adaptation for surprises, slow decay for memory.
3. Dual Backend: High-performance NumPy 2.x and PyTorch native auto-differentiation.
================================================================================
"""

import sys
import math
from typing import Optional, Tuple, Union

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
    """Numerically stable Softplus for NumPy: log(1 + exp(x))."""
    # For large positive values, softplus(x) -> x to prevent overflow
    return np.where(x > 30.0, x, np.log1p(np.exp(np.clip(x, -50.0, 30.0))))


class LiquidODESolverNumPy:
    """
    High-Performance Pure NumPy Implementation of Module 1: Pratibha Liquid ODE.
    Guarantees 100% operational sovereignty in pure Python 3.14+ environments.
    """

    def __init__(self, config: Optional[SutraXConfig] = None):
        self.cfg = config or DEFAULT_CONFIG
        self.d = self.cfg.dim
        self.dt = self.cfg.dt
        self.tau_0 = self.cfg.tau_base

        # Reproducible weight initialization
        rng = np.random.default_rng(42)
        scale_in = 1.0 / math.sqrt(self.d)
        scale_rec = 0.90 / math.sqrt(self.d)

        self.W_in = rng.normal(0.0, scale_in, size=(self.d, self.d)).astype(np.float32)
        # Orthogonal-like initialization for recurrent matrix to keep spectral radius < 1
        q, _ = np.linalg.qr(rng.normal(0.0, scale_rec, size=(self.d, self.d)))
        self.W_rec = (0.95 * q).astype(np.float32)

        self.b_g = np.zeros(self.d, dtype=np.float32)

        self.W_tau = rng.normal(0.0, scale_in, size=(self.d, self.d)).astype(np.float32)
        self.b_tau = np.zeros(self.d, dtype=np.float32)

        # Conductance vector A_syn (positive coupling)
        self.A_syn = np.ones(self.d, dtype=np.float32)

    def init_hidden(self, batch_size: int = 1) -> np.ndarray:
        """Initializes zero state h_0 in R^{B x d}."""
        return np.zeros((batch_size, self.d), dtype=np.float32)

    def step(
        self,
        x_t: np.ndarray,
        h_prev: np.ndarray,
        dt: Optional[float] = None
    ) -> np.ndarray:
        """
        Executes a single continuous liquid ODE step via fused semi-implicit Euler.

        Parameters:
            x_t: Input embedding vector or batch in R^{B x d} or R^d
            h_prev: Previous hidden state in R^{B x d} or R^d
            dt: Optional time delta override (defaults to config.dt)

        Returns:
            h_t: Updated liquid state in R^{B x d} or R^d
        """
        step_dt = dt if dt is not None else self.dt
        is_1d = (x_t.ndim == 1)
        if is_1d:
            x_t = x_t[np.newaxis, :]
            h_prev = h_prev[np.newaxis, :]

        # Step 1.1: Non-Linear Synaptic Drive g_t = tanh( W_in * x_t + W_rec * h_{t-1} + b_g )
        drive = x_t @ self.W_in.T + h_prev @ self.W_rec.T + self.b_g
        g_t = np.tanh(drive)

        # Step 1.2: Input-Dependent Liquid Time-Constant tau_t = softplus( W_tau * x_t + b_tau ) + tau_0
        tau_logits = x_t @ self.W_tau.T + self.b_tau
        tau_t = softplus_np(tau_logits) + self.tau_0

        # Step 1.3: Fused Semi-Implicit Euler Discrete-Time Update
        # h_t = [ h_{t-1} + dt * (g_t * A_syn) ] / [ 1 + dt * (1 / tau_t + |g_t|) ]
        numerator = h_prev + step_dt * (g_t * self.A_syn)
        denominator = 1.0 + step_dt * ( (1.0 / tau_t) + np.abs(g_t) )
        h_t = numerator / denominator

        if is_1d:
            return h_t[0]
        return h_t

    def forward(
        self,
        x_seq: np.ndarray,
        h_0: Optional[np.ndarray] = None,
        dt: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Processes a sequence of inputs x_seq of shape (Batch, SeqLen, d_model).

        Returns:
            h_seq: Hidden states over all time steps (Batch, SeqLen, d_model)
            h_final: Final hidden state (Batch, d_model)
        """
        if x_seq.ndim == 2:
            x_seq = x_seq[np.newaxis, :, :]

        B, T, D = x_seq.shape
        assert D == self.d, f"Dimension mismatch: expected {self.d}, got {D}"

        if h_0 is None:
            h_curr = self.init_hidden(B)
        else:
            h_curr = h_0

        h_list = []
        for t in range(T):
            x_t = x_seq[:, t, :]
            h_curr = self.step(x_t, h_curr, dt=dt)
            h_list.append(h_curr)

        h_seq = np.stack(h_list, axis=1)
        return h_seq, h_curr


if HAS_TORCH:
    class LiquidODESolverPyTorch(nn.Module):
        """
        PyTorch Native Implementation of Module 1: Pratibha Liquid ODE with Autograd.
        """

        def __init__(self, config: Optional[SutraXConfig] = None):
            super().__init__()
            self.cfg = config or DEFAULT_CONFIG
            self.d = self.cfg.dim
            self.dt = self.cfg.dt
            self.tau_0 = self.cfg.tau_base

            # Weight layers
            self.W_in = nn.Linear(self.d, self.d, bias=False)
            self.W_rec = nn.Linear(self.d, self.d, bias=True)
            self.W_tau = nn.Linear(self.d, self.d, bias=True)
            self.A_syn = nn.Parameter(torch.ones(self.d))

            self._init_weights()

        def _init_weights(self):
            nn.init.orthogonal_(self.W_rec.weight, gain=0.95)
            nn.init.xavier_uniform_(self.W_in.weight)
            nn.init.xavier_uniform_(self.W_tau.weight)
            nn.init.zeros_(self.W_rec.bias)
            nn.init.zeros_(self.W_tau.bias)

        def step(
            self,
            x_t: torch.Tensor,
            h_prev: torch.Tensor,
            dt: Optional[float] = None
        ) -> torch.Tensor:
            step_dt = dt if dt is not None else self.dt

            # Step 1.1: Non-Linear Synaptic Drive
            drive = self.W_in(x_t) + self.W_rec(h_prev)
            g_t = torch.tanh(drive)

            # Step 1.2: Liquid Time Constant
            tau_t = F.softplus(self.W_tau(x_t)) + self.tau_0

            # Step 1.3: Fused Semi-Implicit Euler State Update
            numerator = h_prev + step_dt * (g_t * self.A_syn)
            denominator = 1.0 + step_dt * ((1.0 / tau_t) + torch.abs(g_t))
            h_t = numerator / denominator
            return h_t

        def forward(
            self,
            x_seq: torch.Tensor,
            h_0: Optional[torch.Tensor] = None,
            dt: Optional[float] = None
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            B, T, D = x_seq.shape
            if h_0 is None:
                h_curr = torch.zeros(B, D, device=x_seq.device, dtype=x_seq.dtype)
            else:
                h_curr = h_0

            h_list = []
            for t in range(T):
                x_t = x_seq[:, t, :]
                h_curr = self.step(x_t, h_curr, dt=dt)
                h_list.append(h_curr)

            h_seq = torch.stack(h_list, dim=1)
            return h_seq, h_curr
