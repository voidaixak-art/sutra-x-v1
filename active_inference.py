"""
================================================================================
SUTRA-X v2.0: MODULE 5 — ACTIVE INFERENCE & VARIATIONAL FREE ENERGY (F_t)
Epistemic Surprise Minimization via Closed-Form Gaussian Kullback-Leibler Divergence
================================================================================
Founder & Sovereign Authority: Akash Ji
Theoretical Reference: sutra_x_v2_clean.txt (Section 3, Module 5)
Mathematical Formulation:
    Step 5.1: Closed-Form Gaussian Epistemic Surprise Divergence D_KL(q || p)
        q(s_t) = N( mu_q, diag(sigma_q^2) )  [Posterior Recognition State]
        p(s_t) = N( mu_p, diag(sigma_p^2) )  [Holographic Memory Prior]
        D_KL(q || p) = 0.5 * sum_{i=1}^d [
            ( sigma_{q,i} / sigma_{p,i} )^2 +
            ( mu_{p,i} - mu_{q,i} )^2 / sigma_{p,i}^2 - 1 +
            2 * ln( sigma_{p,i} / sigma_{q,i} )
        ]

    Step 5.2: Pragmatic Observation Prediction Surprise
        L_pred = - ln P_theta( x_{t+1} | h_t )  (Cross-Entropy Surprise)

    Step 5.3: Navya-Nyaya Contradiction Penalty
        L_Nyaya = sum_{i in Badha} max( 0, - E_Nyaya(v_i) )

    Step 5.4: Paninian Kolmogorov Complexity Regularization
        K_Panini = sum_{m=1}^{M_sutra} ||R_m||_1

    Step 5.5: Total Unified Variational Free Energy Functional F_t
        F_t = L_pred + beta_KL * D_KL(q || p) + gamma_Nyaya * L_Nyaya + lambda_Panini * K_Panini
================================================================================
Properties:
1. Active Inference Sovereignty: Balances pragmatic accuracy and epistemic exploration.
2. Epistemic Surprise Discovery Trigger: When D_KL > theta_surprise, triggers
   Module 6 Paninian abductive rule synthesis.
3. Dual Backend: High-performance NumPy 2.x and PyTorch native autograd.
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
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = object
    F = None
    HAS_TORCH = False

from config import SutraXConfig

DEFAULT_CONFIG = SutraXConfig()


class ActiveInferenceNumPy:
    """
    High-Performance Pure NumPy Implementation of Module 5: Variational Free Energy.
    Guarantees 100% operational sovereignty in pure Python 3.14+ environments.
    """

    def __init__(self, config: Optional[SutraXConfig] = None):
        self.cfg = config or DEFAULT_CONFIG
        self.d = self.cfg.dim
        self.beta_kl = self.cfg.beta_kl
        self.gamma_nyaya = self.cfg.gamma_nyaya
        self.lambda_panini = self.cfg.lambda_panini
        self.theta_surprise = self.cfg.theta_surprise

    def gaussian_kl_divergence(
        self,
        mu_q: np.ndarray,
        log_sigma_q: np.ndarray,
        mu_p: np.ndarray,
        log_sigma_p: np.ndarray
    ) -> float:
        """
        Step 5.1: Closed-form Gaussian Kullback-Leibler Divergence:
            D_KL( N(mu_q, Sigma_q) || N(mu_p, Sigma_p) )
        Guaranteed D_KL >= 0 (strictly 0 when q == p).
        """
        # (sigma_q / sigma_p)^2
        var_ratio = np.exp(2.0 * (log_sigma_q - log_sigma_p))

        # (mu_p - mu_q)^2 / sigma_p^2
        sq_diff = (mu_p - mu_q) ** 2 * np.exp(-2.0 * log_sigma_p)

        # 2 * ln(sigma_p / sigma_q)
        log_ratio = 2.0 * (log_sigma_p - log_sigma_q)

        # sum over coordinate dimensions
        kl_per_element = 0.5 * (var_ratio + sq_diff - 1.0 + log_ratio)
        d_kl = float(np.mean(np.sum(kl_per_element, axis=-1)))
        return max(0.0, d_kl)

    def observation_prediction_loss(
        self,
        logits: np.ndarray,
        target_token_ids: np.ndarray
    ) -> float:
        """
        Step 5.2: Pragmatic Observation Prediction Surprise:
            L_pred = - ln P( x_{t+1} | h_t )
        Numerically stable log-sum-exp cross entropy.
        """
        is_1d = (logits.ndim == 1)
        L = logits[np.newaxis, :] if is_1d else logits
        targets = np.array([target_token_ids]) if np.isscalar(target_token_ids) else target_token_ids

        # Log-Sum-Exp for numerical stability
        max_logits = np.max(L, axis=-1, keepdims=True)
        exp_logits = np.exp(L - max_logits)
        log_sum_exp = max_logits.squeeze(-1) + np.log(np.sum(exp_logits, axis=-1))

        # Gather target logits
        B = L.shape[0]
        target_logits = L[np.arange(B), targets]

        nll = log_sum_exp - target_logits
        return float(np.mean(nll))

    def nyaya_contradiction_loss(
        self,
        energies: Union[np.ndarray, List[float]],
        threshold: float = 0.0
    ) -> float:
        """
        Step 5.3: Navya-Nyaya Contradiction Penalty:
            L_Nyaya = sum_{i in Badha} max( 0, - E_Nyaya(v_i) )
        """
        e_arr = np.asarray(energies, dtype=np.float32)
        negative_energies = np.maximum(0.0, threshold - e_arr)
        return float(np.sum(negative_energies))

    def paninian_complexity_loss(
        self,
        rules: Union[List[np.ndarray], np.ndarray]
    ) -> float:
        """
        Step 5.4: Paninian Kolmogorov Complexity Regularization:
            K_Panini = sum_{m=1}^{M_sutra} ||R_m||_1
        """
        if rules is None or len(rules) == 0:
            return 0.0
        if isinstance(rules, np.ndarray):
            return float(np.sum(np.abs(rules)))
        total_l1 = sum(float(np.sum(np.abs(R_m))) for R_m in rules)
        return total_l1

    def compute_total_free_energy(
        self,
        mu_q: np.ndarray,
        log_sigma_q: np.ndarray,
        mu_p: np.ndarray,
        log_sigma_p: np.ndarray,
        logits: np.ndarray,
        targets: np.ndarray,
        nyaya_energies: Optional[np.ndarray] = None,
        rules: Optional[List[np.ndarray]] = None
    ) -> Tuple[float, Dict[str, float], bool]:
        """
        Step 5.5: Unified Variational Free Energy Functional:
            F_t = L_pred + beta_KL * D_KL + gamma_Nyaya * L_Nyaya + lambda_Panini * K_Panini

        Returns:
            F_total: Scalar free energy value
            breakdown: Detailed component dictionary
            trigger_panini: Boolean flag indicating if D_KL > theta_surprise
        """
        d_kl = self.gaussian_kl_divergence(mu_q, log_sigma_q, mu_p, log_sigma_p)
        l_pred = self.observation_prediction_loss(logits, targets)

        l_nyaya = 0.0
        if nyaya_energies is not None:
            l_nyaya = self.nyaya_contradiction_loss(nyaya_energies)

        k_panini = 0.0
        if rules is not None:
            k_panini = self.paninian_complexity_loss(rules)

        f_total = (
            l_pred +
            self.beta_kl * d_kl +
            self.gamma_nyaya * l_nyaya +
            self.lambda_panini * k_panini
        )

        trigger_panini = (d_kl > self.theta_surprise)

        breakdown = {
            "F_total": f_total,
            "L_pred": l_pred,
            "D_KL": d_kl,
            "L_Nyaya": l_nyaya,
            "K_Panini": k_panini,
            "theta_surprise": self.theta_surprise,
            "panini_triggered": float(trigger_panini)
        }

        return f_total, breakdown, trigger_panini


if HAS_TORCH:
    class ActiveInferencePyTorch(nn.Module):
        """
        PyTorch Native Implementation of Module 5: Variational Free Energy with Autograd.
        """

        def __init__(self, config: Optional[SutraXConfig] = None):
            super().__init__()
            self.cfg = config or DEFAULT_CONFIG
            self.d = self.cfg.dim
            self.beta_kl = self.cfg.beta_kl
            self.gamma_nyaya = self.cfg.gamma_nyaya
            self.lambda_panini = self.cfg.lambda_panini
            self.theta_surprise = self.cfg.theta_surprise

        def gaussian_kl_divergence(
            self,
            mu_q: torch.Tensor,
            log_sigma_q: torch.Tensor,
            mu_p: torch.Tensor,
            log_sigma_p: torch.Tensor
        ) -> torch.Tensor:
            var_ratio = torch.exp(2.0 * (log_sigma_q - log_sigma_p))
            sq_diff = (mu_p - mu_q) ** 2 * torch.exp(-2.0 * log_sigma_p)
            log_ratio = 2.0 * (log_sigma_p - log_sigma_q)
            kl_elem = 0.5 * (var_ratio + sq_diff - 1.0 + log_ratio)
            return torch.mean(torch.sum(kl_elem, dim=-1))

        def observation_prediction_loss(
            self,
            logits: torch.Tensor,
            targets: torch.Tensor
        ) -> torch.Tensor:
            return F.cross_entropy(logits, targets)

        def nyaya_contradiction_loss(
            self,
            energies: Union[torch.Tensor, List[float]],
            threshold: float = 0.0
        ) -> torch.Tensor:
            if not isinstance(energies, torch.Tensor):
                energies = torch.as_tensor(energies, dtype=torch.float32)
            negative_energies = F.relu(threshold - energies)
            return torch.sum(negative_energies)

        def paninian_complexity_loss(
            self,
            rules: Union[List[torch.Tensor], torch.Tensor]
        ) -> torch.Tensor:
            if rules is None or len(rules) == 0:
                return torch.tensor(0.0)
            if isinstance(rules, torch.Tensor):
                return torch.sum(torch.abs(rules))
            return sum(torch.sum(torch.abs(r)) for r in rules)

        def forward(
            self,
            mu_q: torch.Tensor,
            log_sigma_q: torch.Tensor,
            mu_p: torch.Tensor,
            log_sigma_p: torch.Tensor,
            logits: torch.Tensor,
            targets: torch.Tensor,
            nyaya_energies: Optional[torch.Tensor] = None,
            rules: Optional[List[torch.Tensor]] = None
        ) -> Tuple[torch.Tensor, Dict[str, float], bool]:
            d_kl = self.gaussian_kl_divergence(mu_q, log_sigma_q, mu_p, log_sigma_p)
            l_pred = self.observation_prediction_loss(logits, targets)

            l_nyaya = torch.tensor(0.0, device=logits.device)
            if nyaya_energies is not None:
                l_nyaya = self.nyaya_contradiction_loss(nyaya_energies)

            k_panini = torch.tensor(0.0, device=logits.device)
            if rules is not None:
                k_panini = self.paninian_complexity_loss(rules)

            f_total = (
                l_pred +
                self.beta_kl * d_kl +
                self.gamma_nyaya * l_nyaya +
                self.lambda_panini * k_panini
            )

            d_kl_val = d_kl.item()
            trigger_panini = (d_kl_val > self.theta_surprise)

            breakdown = {
                "F_total": f_total.item(),
                "L_pred": l_pred.item(),
                "D_KL": d_kl_val,
                "L_Nyaya": l_nyaya.item(),
                "K_Panini": k_panini.item(),
                "theta_surprise": self.theta_surprise,
                "panini_triggered": float(trigger_panini)
            }

            return f_total, breakdown, trigger_panini
