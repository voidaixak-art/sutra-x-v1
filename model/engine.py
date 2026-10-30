"""
================================================================================
SUTRA-X v2.0: MASTER COGNITIVE ENGINE (MODEL/ENGINE.PY)
Multi-Layer Stack, Active Inference, Paninian SVD Engine & Lossless Checkpointing
================================================================================
Founder & Sovereign Authority: Akash Ji
Reference Documents: sutra_x_master_equations.md & sutra_x_v2_clean.txt
================================================================================
"""

import os
import math
from typing import Dict, Any, Tuple, Optional, List
import numpy as np

from .config import SutraXConfig
from .cell import SutraXCell


class _ModuleProxy:
    """Lightweight backward-compatible proxy mapping attribute lookups."""
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class SutraXEngine:
    """
    SUTRA-X Master Cognitive Stack.
    Integrates Multi-Layer Master Cognitive Cells, Navya-Nyaya Delimiters,
    Active Inference Free Energy Evaluation, and Paninian SVD Synaptogenesis.
    """

    def __init__(self, cfg: SutraXConfig):
        self.cfg = cfg
        self.dim = cfg.dim
        self.n_layers = cfg.n_layers
        self.vocab_size = cfg.vocab_size
        self.theta_surprise = cfg.theta_surprise
        self.beta_kl = cfg.beta_kl
        self.beta_rewire = cfg.beta_rewire
        self.tau_panini = cfg.tau_panini
        self.max_rules = cfg.max_rules

        self._init_parameters()

    def _init_parameters(self) -> None:
        """Initializes embeddings, cognitive layers, LM head, and symbolic rule bank."""
        scale = 1.0 / math.sqrt(self.dim)

        # 1. Token Embeddings and Output LM Head
        self.embedding = np.random.randn(self.vocab_size, self.dim).astype(np.float32) * scale
        self.lm_head = np.random.randn(self.dim, self.vocab_size).astype(np.float32) * scale

        # 2. Multi-Layer SUTRA-X Cognitive Cells
        self.layers: List[SutraXCell] = [
            SutraXCell(self.cfg, layer_idx=i)
            for i in range(self.n_layers)
        ]

        # Attach backward-compatible proxies to each layer
        for layer in self.layers:
            layer.attractor = _ModuleProxy(W_Q=layer.W_Q, W_K=layer.W_K, W_V=layer.W_V)
            layer.liquid_ode = _ModuleProxy(W_in=layer.W_in, W_rec=layer.W_rec, W_tau=layer.W_tau, b_tau=layer.b_tau)
            layer.mrhc = _ModuleProxy(W_gates=layer.W_gates, b_gates=layer.b_gates)

        # 3. Navya-Nyaya Avacchedaka Subspace Basis (r_v < d)
        U_v = np.random.randn(self.dim, self.cfg.r_v).astype(np.float32)
        Q_v, _ = np.linalg.qr(U_v)
        self.Pi_v = (Q_v @ Q_v.T).astype(np.float32)

        # 4. Active Paninian Rule Bank (Initial identity axiom)
        self.rules: List[np.ndarray] = [
            np.eye(self.dim, dtype=np.float32)
        ]
        self._update_consistency_tensor()

    def _update_consistency_tensor(self) -> None:
        """Computes dynamic Vyapti consistency tensor: C_Sigma = I + (1/M) sum(Pi_v * R * Pi_v^T)"""
        I_d = np.eye(self.dim, dtype=np.float32)
        if not self.rules:
            self.C_Sigma = I_d
            return

        accum = np.zeros((self.dim, self.dim), dtype=np.float32)
        for R in self.rules:
            accum += self.Pi_v @ R @ self.Pi_v.T
        self.C_Sigma = (I_d + (1.0 / len(self.rules)) * accum).astype(np.float32)

    def init_model_state(self, batch_size: int = 1) -> List[Dict[str, Any]]:
        """Initializes state tuples for all layers in the stack."""
        return [layer.init_state(batch_size) for layer in self.layers]

    def forward_step(
        self,
        token_ids: Any,
        states: List[Dict[str, Any]],
        apply_badha: bool = True
    ) -> Tuple[np.ndarray, List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Executes single-token forward pass across all cognitive layers:
        Input:
            token_ids: (B,) integer token indices or scalar int
            states   : list of layer states
        Returns:
            logits   : (B, V) next-token logits
            new_states: updated list of layer states
            step_caches: list of layer step caches
        """
        token_ids = np.atleast_1d(np.asarray(token_ids, dtype=np.int32))
        B = token_ids.shape[0]

        # Token Coordinate Embedding:
        h = self.embedding[token_ids]  # (B, d)

        new_states = []
        step_caches = []

        # Sequential propagation through the continuous cognitive stack:
        for l_idx, layer in enumerate(self.layers):
            layer_in = h
            h, next_st, cache = layer.forward_step(
                x_t=layer_in,
                state=states[l_idx],
                Pi_v=self.Pi_v,
                C_Sigma=self.C_Sigma,
                apply_badha=apply_badha
            )
            new_states.append(next_st)
            step_caches.append(cache)

        # Output LM Head projection:
        logits = h @ self.lm_head  # (B, V)
        return logits, new_states, step_caches

    def forward(
        self,
        token_ids: np.ndarray,
        initial_states: Optional[List[Dict[str, Any]]] = None,
        apply_badha: bool = True,
        return_intermediates: bool = False
    ) -> Any:
        """
        Full sequence rollout over sequence of token IDs:
        Input:
            token_ids: (B, T) token indices
        Returns:
            all_logits: (B, T, V) logits across the sequence
            states    : final layer states
        """
        if token_ids.ndim == 1:
            token_ids = token_ids[np.newaxis, :]
        B, T = token_ids.shape

        if initial_states is None:
            states = self.init_model_state(B)
        else:
            states = initial_states

        step_logits = []
        all_hidden = [[] for _ in range(self.n_layers)]
        all_layer_inputs = [[] for _ in range(self.n_layers)]

        for t in range(T):
            tok_t = token_ids[:, t]
            h = self.embedding[tok_t]

            next_states = []
            for l_idx, layer in enumerate(self.layers):
                layer_in = h
                all_layer_inputs[l_idx].append(layer_in)
                h, next_st, cache = layer.forward_step(
                    x_t=layer_in,
                    state=states[l_idx],
                    Pi_v=self.Pi_v,
                    C_Sigma=self.C_Sigma,
                    apply_badha=apply_badha
                )
                next_states.append(next_st)
                all_hidden[l_idx].append(h)

            states = next_states
            logits_t = h @ self.lm_head
            step_logits.append(logits_t)

        all_logits = np.stack(step_logits, axis=1)  # (B, T, V)

        if return_intermediates:
            stacked_hidden = [np.stack(all_hidden[l], axis=1) for l in range(self.n_layers)]
            stacked_inputs = [np.stack(all_layer_inputs[l], axis=1) for l in range(self.n_layers)]
            return all_logits, states, stacked_hidden, stacked_inputs

        return all_logits, states

    def evaluate_active_inference(
        self,
        token_ids: np.ndarray,
        target_ids: np.ndarray
    ) -> Tuple[float, Dict[str, float], bool]:
        """
        Evaluates Unified Variational Free Energy Functional F_t and triggers
        Paninian SVD Synaptogenesis whenever epistemic surprise D_KL > theta_surprise.
        """
        all_logits, states = self.forward(token_ids)
        B, T, V = all_logits.shape

        flat_logits = all_logits.reshape(-1, V)
        flat_targets = target_ids.reshape(-1)

        # 1. Task Cross-Entropy Loss:
        max_logits = np.max(flat_logits, axis=-1, keepdims=True)
        exp_logits = np.exp(flat_logits - max_logits)
        probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
        correct_probs = probs[np.arange(len(flat_targets)), flat_targets]
        loss_ce = float(-np.mean(np.log(np.clip(correct_probs, 1e-12, 1.0))))

        # 2. Epistemic Surprise (D_KL) between Posterior mu_q and Prior mu_p:
        final_layer = self.layers[-1]
        final_state = states[-1]
        h_final = final_state["h"]
        S_final = final_state["S_history"][0]

        q_final = h_final @ final_layer.W_Q
        mu_p = np.einsum("bij,bj->bi", S_final, q_final)
        mu_q = h_final @ final_layer.W_mu_q + final_layer.b_mu_q

        # Closed-form Gaussian KL divergence (unit variance prior/posterior base):
        d_kl = float(0.5 * np.mean(np.sum((mu_q - mu_p) ** 2, axis=-1) / self.dim))

        # 3. Paninian Rule Complexity:
        k_panini = float(0.05 * len(self.rules))

        # 4. Total Free Energy:
        f_total = loss_ce + self.beta_kl * d_kl + self.cfg.lambda_panini * k_panini

        breakdown = {
            "loss_ce": loss_ce,
            "d_kl": d_kl,
            "k_panini": k_panini,
            "f_total": f_total
        }

        # 5. Autonomous Paninian SVD Synaptogenesis Trigger:
        triggered = False
        if d_kl > self.theta_surprise:
            triggered = True
            residual = (mu_q - mu_p).mean(axis=0)  # (d,)
            h_mean = h_final.mean(axis=0)          # (d,)

            res_norm = float(np.sqrt(np.sum(residual ** 2) + 1e-6))
            h_norm = float(np.sqrt(np.sum(h_mean ** 2) + 1e-6))

            # Step A: Abductive Candidate Sutra:
            R_cand = (np.outer(residual, h_mean) / (res_norm * h_norm + 1e-6)).astype(np.float32)

            # Step B: Navya-Nyaya Badha Orthogonalization:
            omega = float(np.trace(R_cand.T @ self.C_Sigma))
            if omega < 0.0:
                c_norm_sq = float(np.sum(self.C_Sigma ** 2) + 1e-6)
                R_cand = R_cand - (omega / c_norm_sq) * self.C_Sigma

            # Step C: Paninian SVD Basis Distillation:
            augmented = self.rules + [R_cand]
            if len(augmented) > self.max_rules:
                # Truncate oldest rules if exceeding capacity
                augmented = augmented[-self.max_rules:]

            M_stack = np.stack([r.reshape(-1) for r in augmented], axis=0)  # (M, d^2)
            U, S_vals, Vt = np.linalg.svd(M_stack, full_matrices=False)

            # Retain singular components above threshold:
            keep_idx = np.where(S_vals > self.tau_panini)[0]
            if len(keep_idx) == 0:
                keep_idx = np.array([0])

            distilled_matrix = U[:, keep_idx] @ np.diag(S_vals[keep_idx]) @ Vt[keep_idx, :]
            new_rules = [distilled_matrix[i].reshape(self.dim, self.dim).astype(np.float32) for i in range(len(distilled_matrix))]
            self.rules = new_rules
            self._update_consistency_tensor()

            # Step D: Live Neural Synaptogenesis Injection:
            R_star = self.rules[0]  # Dominant distilled Sutra
            delta_W = self.beta_rewire * (self.Pi_v @ R_star @ self.Pi_v.T)

            for layer in self.layers:
                layer.W_Q += delta_W
                layer.W_V += delta_W
                # Sync backward-compatible proxies
                layer.attractor.W_Q = layer.W_Q
                layer.attractor.W_V = layer.W_V

        return f_total, breakdown, triggered

    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
        apply_badha: bool = True
    ) -> List[int]:
        """Autoregressive token generation starting from prompt_ids."""
        if not prompt_ids:
            prompt_ids = [1]  # Default <s> token

        generated = list(prompt_ids)
        states = self.init_model_state(1)

        # Warm up states through the prompt:
        for pid in prompt_ids[:-1]:
            _, states, _ = self.forward_step(pid, states, apply_badha=False)

        curr_token = prompt_ids[-1]
        for _ in range(max_new_tokens):
            logits, states, _ = self.forward_step(curr_token, states, apply_badha=apply_badha)
            l = logits[0]

            if temperature <= 0.0:
                next_tok = int(np.argmax(l))
            else:
                l_scaled = l / temperature
                # Top-K filtering
                if top_k > 0 and top_k < len(l_scaled):
                    top_indices = np.argpartition(l_scaled, -top_k)[-top_k:]
                    mask = np.full_like(l_scaled, -1e9)
                    mask[top_indices] = l_scaled[top_indices]
                    l_scaled = mask

                # Top-P nucleus filtering
                exp_l = np.exp(l_scaled - np.max(l_scaled))
                probs = exp_l / np.sum(exp_l)

                if top_p < 1.0:
                    sorted_indices = np.argsort(probs)[::-1]
                    sorted_probs = probs[sorted_indices]
                    cumulative_probs = np.cumsum(sorted_probs)
                    cutoff_idx = np.searchsorted(cumulative_probs, top_p) + 1
                    cutoff_indices = sorted_indices[:cutoff_idx]
                    filtered_probs = np.zeros_like(probs)
                    filtered_probs[cutoff_indices] = probs[cutoff_indices]
                    probs = filtered_probs / np.sum(filtered_probs)

                next_tok = int(np.random.choice(len(probs), p=probs))

            generated.append(next_tok)
            curr_token = next_tok

            if next_tok == 2:  # </s> EOS token
                break

        return generated

    def save_to_npz(self, filepath: str, step_count: int = 0) -> None:
        """Serializes complete model parameters, embeddings, LM head, rules, and step count."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        weights_dict = {
            "step_count": np.array(step_count, dtype=np.int32),
            "embedding": self.embedding,
            "lm_head": self.lm_head,
            "Pi_v": self.Pi_v,
            "C_Sigma": self.C_Sigma,
            "n_rules": np.array(len(self.rules), dtype=np.int32)
        }
        for i, R in enumerate(self.rules):
            weights_dict[f"rule_{i}"] = R

        for l_idx, layer in enumerate(self.layers):
            weights_dict[f"l_{l_idx}_W_in"] = layer.W_in
            weights_dict[f"l_{l_idx}_W_rec"] = layer.W_rec
            weights_dict[f"l_{l_idx}_b_g"] = layer.b_g
            weights_dict[f"l_{l_idx}_W_tau"] = layer.W_tau
            weights_dict[f"l_{l_idx}_b_tau"] = layer.b_tau
            weights_dict[f"l_{l_idx}_A_syn"] = layer.A_syn
            weights_dict[f"l_{l_idx}_W_Q"] = layer.W_Q
            weights_dict[f"l_{l_idx}_W_K"] = layer.W_K
            weights_dict[f"l_{l_idx}_W_V"] = layer.W_V
            weights_dict[f"l_{l_idx}_W_mu_q"] = layer.W_mu_q
            weights_dict[f"l_{l_idx}_b_mu_q"] = layer.b_mu_q
            weights_dict[f"l_{l_idx}_W_gates"] = layer.W_gates
            weights_dict[f"l_{l_idx}_b_gates"] = layer.b_gates
            weights_dict[f"l_{l_idx}_W_out"] = layer.W_out
            weights_dict[f"l_{l_idx}_b_out"] = layer.b_out

        np.savez_compressed(filepath, **weights_dict)

    def load_from_npz(self, filepath: str) -> int:
        """Restores model parameters from compressed npz checkpoint. Returns step_count."""
        data = np.load(filepath, allow_pickle=True)
        step_count = int(data["step_count"]) if "step_count" in data else 0

        if "embedding" in data:
            self.embedding = data["embedding"].astype(np.float32)
        if "lm_head" in data:
            self.lm_head = data["lm_head"].astype(np.float32)
        if "Pi_v" in data:
            self.Pi_v = data["Pi_v"].astype(np.float32)
        if "C_Sigma" in data:
            self.C_Sigma = data["C_Sigma"].astype(np.float32)

        if "n_rules" in data:
            n_rules = int(data["n_rules"])
            self.rules = [data[f"rule_{i}"].astype(np.float32) for i in range(n_rules) if f"rule_{i}" in data]
            self._update_consistency_tensor()

        for l_idx, layer in enumerate(self.layers):
            keys = [
                "W_in", "W_rec", "b_g", "W_tau", "b_tau", "A_syn",
                "W_Q", "W_K", "W_V", "W_mu_q", "b_mu_q",
                "W_gates", "b_gates", "W_out", "b_out"
            ]
            for k in keys:
                key_name = f"l_{l_idx}_{k}"
                if key_name in data:
                    val = data[key_name].astype(np.float32)
                    setattr(layer, k, val)
                    # Sync proxies
                    if hasattr(layer.attractor, k):
                        setattr(layer.attractor, k, val)
                    if hasattr(layer.liquid_ode, k):
                        setattr(layer.liquid_ode, k, val)
                    if hasattr(layer.mrhc, k):
                        setattr(layer.mrhc, k, val)

        return step_count

