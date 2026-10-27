"""
================================================================================
SUTRA-X v2.0: MODULE 6 — PANINIAN SVD META-COMPILER & SYNAPTOGENESIS (GAMMA_REWIRE)
Autonomous Architectural Self-Evolution via Truncated SVD and Live Synaptic Rewiring
================================================================================
Founder & Sovereign Authority: Akash Ji
Theoretical Reference: sutra_x_v2_clean.txt (Section 3, Module 6)
Mathematical Formulation:
    Trigger: When D_KL(q || p) > theta_surprise:
        Step 6.1 (Abductive Rule Hypothesis Generation):
            e_t = mu_q - mu_p  in R^d
            R_cand = e_t * e_t^T  in R^{d x d}
            (or batch accumulation: R_cand = sum_b e_{t,b} * e_{t,b}^T / B)

        Step 6.2 (Paninian Pratyahara Compression via Truncated SVD):
            U, Sigma, V_T = SVD( R_cand )
            Truncate keeping singular values sigma_i > sigma_cutoff:
            Sigma_trunc = diag( { sigma_i | sigma_i > sigma_cutoff } )
            R^* = U[:, :r] * Sigma_trunc * V_T[:r, :]  in R^{d x d}

        Step 6.3 (Delimited Symbolic Sutra Ingestion):
            R_sutra = Pi_v * R^* * Pi_v^T  in R^{d x d}
            Add R_sutra to active symbolic rule bank {R_m}_{m=1}^{M_sutra}

        Step 6.4 (Test-Time Synaptogenesis — Direct Synaptic Rewiring):
            Delta_W_syn = gamma_rewire * R_sutra
            W_Q = W_Q + Delta_W_syn
            W_V = W_V + Delta_W_syn
================================================================================
Properties:
1. Autonomous Self-Evolution: Synthesizes symbolic rules from prediction surprise.
2. Pratyahara Compression: Truncates noise using Paninian minimal description length.
3. Live Synaptogenesis: Directly rewires neural synaptic weights at test-time.
4. Dual Backend: High-performance NumPy 2.x and PyTorch native autograd.
================================================================================
"""

import sys
import math
from typing import Optional, Tuple, List, Dict, Union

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


class PaninianSVDMetaCompilerNumPy:
    """
    High-Performance Pure NumPy Implementation of Module 6: Paninian SVD Meta-Compiler.
    Guarantees 100% operational sovereignty in pure Python 3.14+ environments.
    """

    def __init__(self, config: Optional[SutraXConfig] = None):
        self.cfg = config or DEFAULT_CONFIG
        self.d = self.cfg.dim
        self.sigma_cutoff = self.cfg.sigma_panini
        self.gamma_rewire = self.cfg.gamma_rewire
        self.theta_surprise = self.cfg.theta_surprise

    def synthesize_sutra(
        self,
        residual_error: np.ndarray,
        Pi_v: np.ndarray,
        sigma_cutoff: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray, int, float]:
        """
        Synthesizes a minimal Paninian sutra relation R_sutra from residual prediction error.

        Parameters:
            residual_error: Error vector e_t = mu_q - mu_p in R^{B x d} or R^d
            Pi_v: Idempotent Avacchedaka delimiter matrix in R^{d x d}
            sigma_cutoff: Optional threshold for singular value truncation

        Returns:
            R_sutra: Delimited symbolic sutra matrix in R^{d x d}
            Delta_W_syn: Synaptogenesis weight injection matrix in R^{d x d}
            retained_rank: Number of singular values retained after Pratyahara cutoff
            top_singular_value: Largest singular value of candidate relation
        """
        cutoff = sigma_cutoff if sigma_cutoff is not None else self.sigma_cutoff

        is_1d = (residual_error.ndim == 1)
        e = residual_error[np.newaxis, :] if is_1d else residual_error

        # Step 6.1: Abductive Rule Hypothesis Generation
        # R_cand = (1/B) * sum_b e_b * e_b^T
        B = e.shape[0]
        R_cand = (e.T @ e) / float(B)  # (d, d)

        # Step 6.2: Paninian Pratyahara Compression via Truncated SVD
        U, S, Vt = np.linalg.svd(R_cand, full_matrices=False)

        top_sv = float(S[0]) if len(S) > 0 else 0.0

        # Truncate singular values below cutoff
        retained_mask = (S > cutoff)
        retained_rank = int(np.sum(retained_mask))

        if retained_rank == 0:
            # If no singular value exceeds cutoff, take minimal rank-1 representation
            retained_rank = 1
            retained_mask[0] = True

        U_trunc = U[:, retained_mask]                       # (d, r)
        S_trunc = np.diag(S[retained_mask])                 # (r, r)
        Vt_trunc = Vt[retained_mask, :]                     # (r, d)

        # Reconstructed distilled rule R^*
        R_star = (U_trunc @ S_trunc @ Vt_trunc).astype(np.float32)

        # Step 6.3: Delimited Symbolic Sutra Ingestion (Filter through Avacchedaka)
        # R_sutra = Pi_v * R^* * Pi_v^T
        R_sutra = (Pi_v @ R_star @ Pi_v.T).astype(np.float32)

        # Step 6.4: Test-Time Synaptogenesis Injection Matrix
        # Delta_W_syn = gamma_rewire * R_sutra
        Delta_W_syn = (self.gamma_rewire * R_sutra).astype(np.float32)

        return R_sutra, Delta_W_syn, retained_rank, top_sv

    def rewire_synapses(
        self,
        W_Q: np.ndarray,
        W_V: np.ndarray,
        Delta_W_syn: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Injects distilled symbolic sutra into neural attention matrices:
            W_Q <- W_Q + Delta_W_syn
            W_V <- W_V + Delta_W_syn
        """
        W_Q_new = W_Q + Delta_W_syn
        W_V_new = W_V + Delta_W_syn
        return W_Q_new, W_V_new


if HAS_TORCH:
    class PaninianSVDMetaCompilerPyTorch(nn.Module):
        """
        PyTorch Native Implementation of Module 6: Paninian SVD Meta-Compiler.
        """

        def __init__(self, config: Optional[SutraXConfig] = None):
            super().__init__()
            self.cfg = config or DEFAULT_CONFIG
            self.d = self.cfg.dim
            self.sigma_cutoff = self.cfg.sigma_panini
            self.gamma_rewire = self.cfg.gamma_rewire
            self.theta_surprise = self.cfg.theta_surprise

        def synthesize_sutra(
            self,
            residual_error: torch.Tensor,
            Pi_v: torch.Tensor,
            sigma_cutoff: Optional[float] = None
        ) -> Tuple[torch.Tensor, torch.Tensor, int, float]:
            cutoff = sigma_cutoff if sigma_cutoff is not None else self.sigma_cutoff

            if residual_error.dim() == 1:
                e = residual_error.unsqueeze(0)
            else:
                e = residual_error

            B = e.shape[0]
            R_cand = torch.mm(e.t(), e) / float(B)

            # SVD
            U, S, Vt = torch.linalg.svd(R_cand, full_matrices=False)
            top_sv = S[0].item() if len(S) > 0 else 0.0

            retained_mask = (S > cutoff)
            retained_rank = int(torch.sum(retained_mask).item())

            if retained_rank == 0:
                retained_rank = 1
                retained_mask[0] = True

            U_trunc = U[:, retained_mask]
            S_trunc = torch.diag(S[retained_mask])
            Vt_trunc = Vt[retained_mask, :]

            R_star = torch.mm(torch.mm(U_trunc, S_trunc), Vt_trunc)
            R_sutra = torch.mm(torch.mm(Pi_v, R_star), Pi_v.t())
            Delta_W_syn = self.gamma_rewire * R_sutra

            return R_sutra, Delta_W_syn, retained_rank, top_sv

        def rewire_synapses(
            self,
            W_Q: nn.Parameter,
            W_V: nn.Parameter,
            Delta_W_syn: torch.Tensor
        ):
            with torch.no_grad():
                W_Q.add_(Delta_W_syn)
                W_V.add_(Delta_W_syn)
