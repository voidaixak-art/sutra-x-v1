"""
================================================================================
SUTRA-X v2.0: MASTER COGNITIVE CELL (MODEL/CELL.PY)
Direct Implementation of Master Equation 1 (Unified Forward Cognitive Operator)
================================================================================
Founder & Sovereign Authority: Akash Ji
Reference Document: sutra_x_master_equations.md (Section 2 & 7)
================================================================================
"""

import math
from typing import Dict, Any, Tuple, Optional, List
import numpy as np

from .config import SutraXConfig


class SutraXCell:
    """
    SUTRA-X Master Cognitive Cell.
    Unifies Pratibha Liquid ODE, System-2 Attractor, Madhava-Ramanujan O(1) Memory,
    and Navya-Nyaya Delimiters into a single continuous tensor operator.
    """

    def __init__(self, cfg: SutraXConfig, layer_idx: int = 0):
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.dim = cfg.dim
        self.dt = cfg.dt
        self.tau_base = cfg.tau_base
        self.k_rec = cfg.k_rec
        self.gamma_rec = cfg.gamma_rec
        self.gamma_mem = cfg.gamma_mem
        self.eta_proj = cfg.eta_proj
        self.safe_eps = cfg.safe_eps

        self._init_weights()

    def _init_weights(self) -> None:
        """Initializes orthogonal and scaled normal parameter matrices."""
        scale = 1.0 / math.sqrt(self.dim)

        # 1. Pratibha Liquid ODE Parameters
        self.W_in = np.random.randn(self.dim, self.dim).astype(np.float32) * scale
        self.W_rec = np.random.randn(self.dim, self.dim).astype(np.float32) * (scale * 0.5)
        self.b_g = np.zeros(self.dim, dtype=np.float32)
        self.W_tau = np.random.randn(self.dim, self.dim).astype(np.float32) * (scale * 0.1)
        self.b_tau = np.zeros(self.dim, dtype=np.float32)
        self.A_syn = np.ones(self.dim, dtype=np.float32)

        # 2. Linear Projections & System-2 Attractor
        self.W_Q = np.random.randn(self.dim, self.dim).astype(np.float32) * scale
        self.W_K = np.random.randn(self.dim, self.dim).astype(np.float32) * scale
        self.W_V = np.random.randn(self.dim, self.dim).astype(np.float32) * scale

        self.W_mu_q = np.random.randn(self.dim, self.dim).astype(np.float32) * scale
        self.b_mu_q = np.zeros(self.dim, dtype=np.float32)

        # 3. Madhava-Ramanujan Spectral Decay Gates (alpha_1, alpha_2, alpha_3)
        self.W_gates = np.random.randn(self.dim, 3).astype(np.float32) * (scale * 0.1)
        self.b_gates = np.zeros(3, dtype=np.float32)

        # 4. Output Projection
        self.W_out = np.random.randn(self.dim, self.dim).astype(np.float32) * scale
        self.b_out = np.zeros(self.dim, dtype=np.float32)

    def init_state(self, batch_size: int = 1) -> Dict[str, Any]:
        """
        Initializes zero state for a sequence rollout.
        State holds liquid hidden vector h and depth-3 memory matrix history [S_0, S_{-1}, S_{-2}].
        """
        return {
            "h": np.zeros((batch_size, self.dim), dtype=np.float32),
            "S_history": [
                np.zeros((batch_size, self.dim, self.dim), dtype=np.float32)
                for _ in range(3)
            ]
        }

    @staticmethod
    def _safe_frobenius_norm(M: np.ndarray) -> np.ndarray:
        """
        Computes numerically scaled safe Frobenius norm:
        Prevents float32 square overflow on high-dimensional deep stacks.
        """
        # Safe scale-normalized norm: ||M|| = scale * sqrt(sum((M/scale)^2))
        max_val = np.max(np.abs(M))
        scale = max(float(max_val), 1.0)
        M_scaled = M / scale
        if M.ndim == 2:
            return scale * np.sqrt(np.sum(M_scaled ** 2) + 1e-6)
        return scale * np.sqrt(np.sum(M_scaled ** 2, axis=(-2, -1), keepdims=True) + 1e-6)

    def _pade_resolvent(self, M: np.ndarray) -> np.ndarray:
        """
        Padé-Neumann rational resolvent: Psi_inv(M) = I - M_hat + M_hat^2
        Where M_hat = M / (||M||_F + 1.0).
        Spectral radius rho(M_hat) < 1 strictly guaranteed.
        """
        norm_M = self._safe_frobenius_norm(M)
        M_hat = M / (norm_M + 1.0)
        
        if M.ndim == 2:
            I = np.eye(self.dim, dtype=np.float32)
            M_hat2 = M_hat @ M_hat
            return I - M_hat + M_hat2
        else:
            B = M.shape[0]
            I = np.tile(np.eye(self.dim, dtype=np.float32), (B, 1, 1))
            M_hat2 = np.matmul(M_hat, M_hat)
            return I - M_hat + M_hat2

    def _madhava_wave(self, S: np.ndarray) -> np.ndarray:
        """
        Madhava odd-power harmonic series expansion:
        Phi(S) = S - (1/6) S^3 + (1/120) S^5
        """
        if S.ndim == 2:
            S2 = S @ S
            S3 = S2 @ S
            S5 = S3 @ S2
            return S - (1.0 / 6.0) * S3 + (1.0 / 120.0) * S5
        else:
            S2 = np.matmul(S, S)
            S3 = np.matmul(S2, S)
            S5 = np.matmul(S3, S2)
            return S - (1.0 / 6.0) * S3 + (1.0 / 120.0) * S5

    def forward_step(
        self,
        x_t: np.ndarray,
        state: Dict[str, Any],
        Pi_v: np.ndarray,
        C_Sigma: np.ndarray,
        apply_badha: bool = True
    ) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
        """
        Executes single-step Forward Master Cognitive Cycle:
        Input:
            x_t       : (B, d) input token representation
            state     : dict holding 'h' and 'S_history'
            Pi_v      : (d, d) idempotent Avacchedaka projection matrix
            C_Sigma   : (d, d) dynamic Vyapti consistency tensor
        Returns:
            y_t       : (B, d) verified cognitive representation
            next_state: updated state dict
            cache     : intermediate activations for BPTT
        """
        if x_t.ndim == 1:
            x_t = x_t[np.newaxis, :]
        B, D = x_t.shape

        h_prev = state["h"]
        S_hist = state["S_history"]
        S_prev = S_hist[0]  # S_{t-1}

        # ----------------------------------------------------------------------
        # 1. Pratibha Liquid ODE Flow (Semi-Implicit Euler Integration)
        # ----------------------------------------------------------------------
        g_raw = x_t @ self.W_in + h_prev @ self.W_rec + self.b_g
        g_t = np.tanh(g_raw)

        tau_raw = x_t @ self.W_tau + self.b_tau
        tau_t = np.log1p(np.exp(np.clip(tau_raw, -20.0, 20.0))) + self.cfg.eps_tau + self.tau_base

        # Unconditionally stable semi-implicit discrete update:
        denom = 1.0 + self.dt * (1.0 / tau_t + np.abs(g_t))
        numer = h_prev + self.dt * (g_t * self.A_syn)
        h_t = numer / denom

        # ----------------------------------------------------------------------
        # 2. System-2 Contracting Predictive Attractor Loop
        # ----------------------------------------------------------------------
        h_k = h_t.copy()
        for _ in range(self.k_rec):
            q_k = h_k @ self.W_Q
            mu_p_k = np.einsum("bij,bj->bi", S_prev, q_k)
            mu_q_k = h_k @ self.W_mu_q + self.b_mu_q
            # Contracting descent step:
            h_k = h_k - self.gamma_rec * (mu_q_k - mu_p_k)

        h_star = h_k
        q_t = h_star @ self.W_Q
        k_t = h_star @ self.W_K
        v_t = h_star @ self.W_V

        # ----------------------------------------------------------------------
        # 3. Madhava-Ramanujan O(1) Continued-Fraction Memory Update
        # ----------------------------------------------------------------------
        # Rank-1 associative impulse: U_t = k_t * v_t^T
        U_t = np.einsum("bi,bj->bij", k_t, v_t)

        # Dynamic spectral decay gates:
        gates_raw = h_star @ self.W_gates + self.b_gates
        alpha = np.log1p(np.exp(np.clip(gates_raw, -20.0, 20.0)))  # (B, 3)

        # Depth-3 Padé-Neumann Resolvent evaluation:
        # G_3 = Psi_inv(alpha_3 * S_{t-3})
        G_3 = self._pade_resolvent(alpha[:, 2:3, np.newaxis] * S_hist[2])
        # G_2 = Psi_inv(alpha_2 * S_{t-2} * G_3)
        G_2 = self._pade_resolvent(alpha[:, 1:2, np.newaxis] * np.matmul(S_hist[1], G_3))
        # G_1 = Psi_inv(alpha_1 * S_{t-1} * G_2)
        G_1 = self._pade_resolvent(alpha[:, 0:1, np.newaxis] * np.matmul(S_prev, G_2))

        # Update holographic state S_t:
        S_raw = self.gamma_mem * S_prev + np.matmul(U_t, G_1)
        # Spectral normalization: clamp within Frobenius ball of radius sqrt(d)
        norm_S = self._safe_frobenius_norm(S_raw)
        div = np.maximum(1.0, norm_S / math.sqrt(self.dim))
        S_t = S_raw / div

        # Madhava odd-power wave readout: u_holo = Phi(S_t) * q_t
        Phi_S = self._madhava_wave(S_t)
        u_holo = np.einsum("bij,bj->bi", Phi_S, q_t)

        # ----------------------------------------------------------------------
        # 4. Navya-Nyaya Delimiters, Badha Mask & Manifold Projector
        # ----------------------------------------------------------------------
        q_delim = q_t @ Pi_v
        k_delim = k_t @ Pi_v

        # Bilinear consistency score with C_Sigma:
        V_score = np.sum(q_delim * (k_delim @ C_Sigma.T), axis=-1, keepdims=True) / math.sqrt(self.dim)

        # Badha Mask evaluation:
        if apply_badha:
            badha_penalty = np.where(V_score < 0.0, -1e9, 0.0)
        else:
            badha_penalty = 0.0

        attn_logit = np.sum(q_t * k_t, axis=-1, keepdims=True) / math.sqrt(self.dim) + badha_penalty
        attn_weight = 1.0 / (1.0 + np.exp(-np.clip(attn_logit, -20.0, 20.0)))
        u_attn = attn_weight * v_t

        # ----------------------------------------------------------------------
        # 5. Master Output Fusion & Manifold Projection P_Sigma
        # ----------------------------------------------------------------------
        u_raw = h_star + u_holo + u_attn

        # Project onto consistent Nyaya manifold:
        C_norm = float(np.sqrt(np.sum(C_Sigma ** 2) + 1e-6))
        Pi_C_Pi = Pi_v @ C_Sigma @ Pi_v.T
        manifold_shift = (u_raw @ Pi_C_Pi.T) / (C_norm + 1e-6)
        u_proj = u_raw + self.eta_proj * manifold_shift

        # Final linear projection:
        y_t = u_proj @ self.W_out + self.b_out

        # Prepare next state:
        next_state = {
            "h": h_star,
            "S_history": [S_t, S_hist[0], S_hist[1]]
        }

        cache = {
            "x_t": x_t,
            "h_prev": h_prev,
            "h_star": h_star,
            "S_t": S_t,
            "Phi_S": Phi_S,
            "q_t": q_t,
            "k_t": k_t,
            "v_t": v_t,
            "u_holo": u_holo,
            "u_attn": u_attn,
            "u_raw": u_raw,
            "V_score": V_score
        }

        return y_t, next_state, cache

    def forward_sequence(
        self,
        X: np.ndarray,
        initial_state: Optional[Dict[str, Any]],
        Pi_v: np.ndarray,
        C_Sigma: np.ndarray,
        apply_badha: bool = True
    ) -> Tuple[np.ndarray, Dict[str, Any], List[Dict[str, Any]]]:
        """
        Rolls out the Master Cognitive Cell over a sequence of length T:
        Input:
            X: (B, T, d) sequence tensor
        Returns:
            Y: (B, T, d) output sequence tensor
            final_state: state dict after T steps
            step_caches: list of intermediate step caches
        """
        B, T, D = X.shape
        if initial_state is None:
            state = self.init_state(B)
        else:
            state = initial_state

        outputs = []
        step_caches = []

        for t in range(T):
            x_t = X[:, t, :]
            y_t, state, cache = self.forward_step(
                x_t=x_t,
                state=state,
                Pi_v=Pi_v,
                C_Sigma=C_Sigma,
                apply_badha=apply_badha
            )
            outputs.append(y_t)
            step_caches.append(cache)

        Y = np.stack(outputs, axis=1)  # (B, T, d)
        return Y, state, step_caches

