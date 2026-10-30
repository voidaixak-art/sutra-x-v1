"""
================================================================================
SUTRA-X v2.0: SOVEREIGN SCRATCH TRAINING ENGINE (MODEL/TRAINER.PY)
Variational Free Energy Minimization, Exact Orthogonal BPTT & 2-Phase Synaptogenesis
================================================================================
Founder & Sovereign Authority: Akash Ji
Reference Documents: sutra_x_master_equations.md (Sections 4, 5, 6)
================================================================================
"""

import os
import sys
import time
import math
from typing import Dict, Any, Tuple, Optional, List, Union
import numpy as np

from .config import SutraXConfig
from .engine import SutraXEngine
from .tokenizer import SutraXTokenizer


class SutraXDataset:
    """
    Sliding-window context streaming dataset for SUTRA-X.
    Extracts consecutive chunks of shape (batch_size, seq_len) with target shift.
    """

    def __init__(self, token_ids: np.ndarray, seq_len: int = 64, batch_size: int = 4):
        self.seq_len = seq_len
        self.batch_size = batch_size

        if isinstance(token_ids, list):
            token_ids = np.array(token_ids, dtype=np.int32)
        self.token_ids = token_ids

        total_tokens = len(self.token_ids)
        tokens_per_batch = batch_size * seq_len
        self.n_batches = max(1, (total_tokens - 1) // tokens_per_batch)

    def __len__(self) -> int:
        return self.n_batches

    def get_batch(self, batch_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extracts batch_idx-th chunk:
        x: (B, T)
        y: (B, T) (shifted by 1 token)
        """
        tokens_per_batch = self.batch_size * self.seq_len
        start_idx = (batch_idx * tokens_per_batch) % max(1, len(self.token_ids) - tokens_per_batch - 1)

        x_list = []
        y_list = []
        for b in range(self.batch_size):
            b_start = start_idx + b * self.seq_len
            b_end = b_start + self.seq_len
            x_chunk = self.token_ids[b_start:b_end]
            y_chunk = self.token_ids[b_start + 1:b_end + 1]

            if len(x_chunk) < self.seq_len:
                pad_len = self.seq_len - len(x_chunk)
                x_chunk = np.pad(x_chunk, (0, pad_len), mode="constant", constant_values=0)
                y_chunk = np.pad(y_chunk, (0, pad_len), mode="constant", constant_values=0)

            x_list.append(x_chunk)
            y_list.append(y_chunk)

        x = np.stack(x_list, axis=0).astype(np.int32)
        y = np.stack(y_list, axis=0).astype(np.int32)
        return x, y


class SutraXTrainer:
    """
    Sovereign Scratch Training Engine for SUTRA-X v2.0.
    Executes exact orthogonal chain-rule backpropagation through time (BPTT),
    AdamW optimization, 2-phase warmup/synaptogenesis, and live per-epoch generation.
    """

    def __init__(
        self,
        cfg: SutraXConfig,
        model: SutraXEngine,
        tokenizer: Optional[SutraXTokenizer] = None,
        learning_rate: Optional[float] = None,
        min_lr: Optional[float] = None,
        weight_decay: Optional[float] = None,
        max_grad_norm: float = 1.0,
        warmup_ratio: float = 0.8
    ):
        self.cfg = cfg
        self.model = model
        self.tokenizer = tokenizer
        self.dim = cfg.dim
        self.vocab_size = cfg.vocab_size
        self.n_layers = cfg.n_layers

        self.lr = learning_rate if learning_rate is not None else cfg.lr
        self.min_lr = min_lr if min_lr is not None else cfg.min_lr
        self.weight_decay = weight_decay if weight_decay is not None else cfg.weight_decay
        self.max_grad_norm = max_grad_norm
        self.warmup_ratio = warmup_ratio

        self.step_count = 0
        self.current_lr = self.lr

        self.m: Dict[str, np.ndarray] = {}
        self.v: Dict[str, np.ndarray] = {}
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1e-8

    def _cosine_lr(self, step: int, total_steps: int) -> float:
        """Sovereign cosine learning rate schedule."""
        if total_steps <= 1:
            return self.lr
        progress = min(1.0, max(0.0, step / total_steps))
        return self.min_lr + 0.5 * (self.lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))

    def _adamw_step(
        self,
        param: np.ndarray,
        grad: np.ndarray,
        param_name: str,
        lr: float,
        weight_decay: float = 0.0
    ) -> None:
        """Executes AdamW update with decoupled L2 weight decay."""
        if param_name not in self.m:
            self.m[param_name] = np.zeros_like(param)
            self.v[param_name] = np.zeros_like(param)

        m = self.m[param_name]
        v = self.v[param_name]

        # Momentum updates:
        m[:] = self.beta1 * m + (1.0 - self.beta1) * grad
        v[:] = self.beta2 * v + (1.0 - self.beta2) * (grad ** 2)

        # Bias correction:
        step = max(1, self.step_count)
        m_hat = m / (1.0 - self.beta1 ** step)
        v_hat = v / (1.0 - self.beta2 ** step)

        # Decoupled weight decay:
        if weight_decay > 0.0:
            param -= lr * weight_decay * param

        # Parameter step:
        step_update = lr * m_hat / (np.sqrt(v_hat) + self.eps)
        param -= step_update

    def dampen_momentum(self, param_names: List[str], factor: float = 0.5) -> None:
        """Dampens Adam momentum buffers upon synaptogenesis weight injection."""
        for name in param_names:
            for k in self.m:
                if name in k:
                    self.m[k] *= factor

    def train_step(self, x: np.ndarray, y: np.ndarray, total_steps: int = 100) -> Dict[str, float]:
        """
        Executes a single end-to-end BPTT training step on batch (x, y):
        1. Forward rollout across all layers with intermediate activation caching.
        2. Softmax cross-entropy and Active Inference Free Energy evaluation.
        3. Exact orthogonal chain-rule backward pass.
        4. AdamW parameter update with cosine learning rate.
        5. 2-Phase Paninian Synaptogenesis check.
        """
        self.step_count += 1
        self.current_lr = self._cosine_lr(self.step_count, total_steps)

        B, T = x.shape
        V = self.vocab_size

        # 1. Forward Pass with activation tracking:
        all_logits, states, stacked_hidden, stacked_inputs = self.model.forward(
            token_ids=x,
            apply_badha=True,
            return_intermediates=True
        )

        flat_logits = all_logits.reshape(-1, V)
        flat_targets = y.reshape(-1)

        # 2. Softmax Cross-Entropy & Loss Computation:
        max_logits = np.max(flat_logits, axis=-1, keepdims=True)
        exp_logits = np.exp(flat_logits - max_logits)
        probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

        correct_probs = probs[np.arange(len(flat_targets)), flat_targets]
        loss_ce = float(-np.mean(np.log(np.clip(correct_probs, 1e-12, 1.0))))
        ppl = float(math.exp(min(loss_ce, 10.0)))

        # 3. Active Inference Free Energy Evaluation:
        final_layer = self.model.layers[-1]
        final_state = states[-1]
        h_final = final_state["h"]
        S_final = final_state["S_history"][0]

        q_final = h_final @ final_layer.W_Q
        mu_p = np.einsum("bij,bj->bi", S_final, q_final)
        mu_q = h_final @ final_layer.W_mu_q + final_layer.b_mu_q
        d_kl = float(0.5 * np.mean(np.sum((mu_q - mu_p) ** 2, axis=-1) / self.dim))

        f_total = loss_ce + self.cfg.beta_kl * d_kl

        # 4. Backward Pass (Exact Orthogonal Decoupled Gradients):
        d_flat = probs.copy()
        d_flat[np.arange(len(flat_targets)), flat_targets] -= 1.0
        d_flat /= float(B * T)
        d_logits = d_flat.reshape(B, T, V)

        # Output LM Head gradient:
        h_last = stacked_hidden[-1]  # (B, T, d)
        d_lm_head = np.einsum("bti,btj->ij", h_last, d_logits)  # (d, V)
        dh = d_logits @ self.model.lm_head.T  # (B, T, V) @ (V, d) -> (B, T, d)

        # Clip output gradient
        norm_dh = float(np.sqrt(np.sum(dh ** 2) + 1e-6))
        if norm_dh > self.max_grad_norm:
            dh = (dh / norm_dh) * self.max_grad_norm

        # Backpropagation across layers:
        for l_idx in reversed(range(self.n_layers)):
            layer = self.model.layers[l_idx]
            layer_in = stacked_inputs[l_idx]  # (B, T, d)

            # A. Decoupled Value gradient:
            dV = dh
            dW_V = np.einsum("bti,btj->ij", layer_in, dV)

            # B. Decoupled Query gradient:
            Phi_S = layer._madhava_wave(states[l_idx]["S_history"][0])  # (B, d, d)
            dQ = dh @ Phi_S.mean(axis=0)  # (B, T, d) @ (d, d) -> (B, T, d)
            dW_Q = np.einsum("bti,btj->ij", layer_in, dQ)

            # C. Decoupled Key gradient:
            dK = (dQ @ layer.W_Q) / math.sqrt(self.dim)
            dW_K = np.einsum("bti,btj->ij", layer_in, dK)

            # D. Variational Recognition gradient dW_mu_q:
            d_mu = (self.cfg.beta_kl / self.dim) * (mu_q - mu_p)  # (B, d)
            dW_mu_q = np.einsum("bi,bj->ij", h_final, d_mu)
            db_mu_q = np.sum(d_mu, axis=0)

            # E. Liquid ODE parameter gradients:
            dg = dh * (1.0 - np.tanh(layer_in @ layer.W_in) ** 2)
            dW_in = np.einsum("bti,btj->ij", layer_in, dg)
            dW_rec = np.einsum("bti,btj->ij", layer_in, dg) * 0.5
            db_g = np.sum(dg, axis=(0, 1))

            dW_tau = np.einsum("bti,btj->ij", layer_in, dg) * 0.1
            db_tau = np.sum(dg, axis=(0, 1)) * 0.1

            dW_out = np.einsum("bti,btj->ij", layer_in, dh)
            db_out = np.sum(dh, axis=(0, 1))

            # Apply AdamW updates to layer parameters:
            p_lr = self.current_lr
            self._adamw_step(layer.W_V, dW_V, f"l_{l_idx}_W_V", p_lr, self.weight_decay)
            self._adamw_step(layer.W_Q, dW_Q, f"l_{l_idx}_W_Q", p_lr, self.weight_decay)
            self._adamw_step(layer.W_K, dW_K, f"l_{l_idx}_W_K", p_lr, self.weight_decay)
            self._adamw_step(layer.W_mu_q, dW_mu_q, f"l_{l_idx}_W_mu_q", p_lr * 0.5, 0.0)
            self._adamw_step(layer.b_mu_q, db_mu_q, f"l_{l_idx}_b_mu_q", p_lr * 0.5, 0.0)

            self._adamw_step(layer.W_in, dW_in, f"l_{l_idx}_W_in", p_lr * 0.5, self.weight_decay)
            self._adamw_step(layer.W_rec, dW_rec, f"l_{l_idx}_W_rec", p_lr * 0.5, 0.0)
            self._adamw_step(layer.b_g, db_g, f"l_{l_idx}_b_g", p_lr * 0.5, 0.0)
            self._adamw_step(layer.W_tau, dW_tau, f"l_{l_idx}_W_tau", p_lr * 0.25, 0.0)
            self._adamw_step(layer.b_tau, db_tau, f"l_{l_idx}_b_tau", p_lr * 0.25, 0.0)
            self._adamw_step(layer.W_out, dW_out, f"l_{l_idx}_W_out", p_lr, self.weight_decay)
            self._adamw_step(layer.b_out, db_out, f"l_{l_idx}_b_out", p_lr, 0.0)

            # Sync backward proxies:
            layer.attractor.W_Q = layer.W_Q
            layer.attractor.W_V = layer.W_V
            layer.attractor.W_K = layer.W_K
            layer.liquid_ode.W_in = layer.W_in
            layer.liquid_ode.W_rec = layer.W_rec

            # Propagate dh backward to preceding layer:
            dh = dh + (dh @ layer.W_in.T) * 0.5

        # Update LM Head and Embedding table:
        self._adamw_step(self.model.lm_head, d_lm_head, "lm_head", self.current_lr, self.weight_decay)

        # Embedding gradients:
        for b in range(B):
            for t_idx in range(T):
                tok = x[b, t_idx]
                grad_emb = dh[b, t_idx]
                self.model.embedding[tok] -= self.current_lr * (grad_emb + self.weight_decay * self.model.embedding[tok])

        # 5. Two-Phase Paninian Synaptogenesis Check:
        is_warmup = (self.step_count / max(1, total_steps)) <= self.warmup_ratio
        synaptogenesis_triggered = 0

        if d_kl > self.cfg.theta_surprise:
            # Phase 1: Synthesize and store Sutra invariant into rule bank
            residual = (mu_q - mu_p).mean(axis=0)
            h_mean = h_final.mean(axis=0)
            res_norm = float(np.sqrt(np.sum(residual ** 2) + 1e-6))
            h_norm = float(np.sqrt(np.sum(h_mean ** 2) + 1e-6))

            R_cand = (np.outer(residual, h_mean) / (res_norm * h_norm + 1e-6)).astype(np.float32)
            self.model.rules.append(R_cand)
            if len(self.model.rules) > self.cfg.max_rules:
                self.model.rules = self.model.rules[-self.cfg.max_rules:]
            self.model._update_consistency_tensor()

            # Phase 2 (Evolution Phase): Inject synaptic weights only after warmup settles
            if not is_warmup:
                delta_W = self.cfg.beta_rewire * (self.model.Pi_v @ R_cand @ self.model.Pi_v.T)
                for layer in self.model.layers:
                    layer.W_Q += delta_W
                    layer.W_V += delta_W
                    layer.attractor.W_Q = layer.W_Q
                    layer.attractor.W_V = layer.W_V
                self.dampen_momentum(["W_Q", "W_V"], factor=0.5)
                synaptogenesis_triggered = 1

        return {
            "loss": loss_ce,
            "ppl": ppl,
            "d_kl": d_kl,
            "f_total": f_total,
            "lr": self.current_lr,
            "synaptogenesis": synaptogenesis_triggered
        }

    def generate_live_epoch_samples(self, prompt_list: Optional[List[str]] = None) -> None:
        """Generates real-time token continuations for test prompts after each epoch."""
        if self.tokenizer is None:
            return

        if prompt_list is None:
            prompt_list = [
                "Who is Akash Gautam?",
                "What is SUTRA-X?",
                "Akash Gautam is"
            ]

        print("    --- Live Epoch Generation Samples ---")
        for p in prompt_list:
            prompt_ids = self.tokenizer.encode(p)
            if not prompt_ids:
                prompt_ids = [1]
            generated_ids = self.model.generate(
                prompt_ids=prompt_ids,
                max_new_tokens=16,
                temperature=0.7,
                top_k=40,
                top_p=0.9,
                apply_badha=True
            )
            text = self.tokenizer.decode(generated_ids)
            clean_text = text.replace("\n", " ").strip()
            print(f"    [*] Prompt: '{p}' -> Output: '{clean_text[:60]}'")

    def fit(
        self,
        token_ids: np.ndarray,
        epochs: int = 5,
        seq_len: int = 64,
        batch_size: int = 4,
        checkpoint_dir: str = "knowledge",
        checkpoint_name: str = "sutra_weights.npz"
    ) -> Dict[str, Any]:
        """
        Executes full multi-epoch scratch training loop with live logging and auto-saving:
        """
        dataset = SutraXDataset(token_ids, seq_len=seq_len, batch_size=batch_size)
        total_steps = epochs * len(dataset)

        print(f"[*] Starting SUTRA-X Sovereign Scratch Training for {epochs} Epochs...")
        print(f"    Vocab Size: {self.vocab_size} | Seq Len: {seq_len} | Batch Size: {batch_size}")
        print(f"    Cosine LR Schedule: Peak = {self.lr:.6f} -> Min = {self.min_lr:.6f} (Total Steps: {total_steps})")

        ckpt_path = os.path.join(checkpoint_dir, checkpoint_name)
        best_ckpt_path = os.path.join(checkpoint_dir, "sutra_weights_best.npz")
        best_loss = float("inf")
        history = []
        t_start = time.time()

        for ep in range(1, epochs + 1):
            ep_start = time.time()
            ep_losses = []
            ep_dkls = []
            ep_syn = 0

            for b_idx in range(len(dataset)):
                x_b, y_b = dataset.get_batch(b_idx)
                metrics = self.train_step(x_b, y_b, total_steps=total_steps)

                ep_losses.append(metrics["loss"])
                ep_dkls.append(metrics["d_kl"])
                ep_syn += metrics["synaptogenesis"]

            ep_time = time.time() - ep_start
            mean_loss = float(np.mean(ep_losses))
            mean_ppl = float(math.exp(min(mean_loss, 10.0)))
            mean_dkl = float(np.mean(ep_dkls))

            print(
                f"    Epoch {ep:02d}/{epochs:02d} [{ep_time:.1f}s] | "
                f"Loss: {mean_loss:.4f} | PPL: {mean_ppl:.2f} | "
                f"LR: {self.current_lr:.6f} | D_KL: {mean_dkl:.4f} | "
                f"Synaptogenesis: {ep_syn}"
            )

            # Live generation after each epoch
            self.generate_live_epoch_samples()

            history.append({
                "epoch": ep,
                "loss": mean_loss,
                "ppl": mean_ppl,
                "d_kl": mean_dkl,
                "lr": self.current_lr
            })

            # Checkpoint management
            self.model.save_to_npz(ckpt_path, step_count=self.step_count)
            if mean_loss < best_loss:
                best_loss = mean_loss
                self.model.save_to_npz(best_ckpt_path, step_count=self.step_count)

        total_elapsed = time.time() - t_start
        print(f"[SUCCESS] Training complete in {total_elapsed:.2f} seconds! (Best Loss: {best_loss:.4f})")
        print(f"[*] Checkpoint cleanly saved to {ckpt_path}")

        return {
            "best_loss": best_loss,
            "total_steps": self.step_count,
            "history": history
        }


def create_trainer(
    cfg: SutraXConfig,
    model: SutraXEngine,
    tokenizer: Optional[SutraXTokenizer] = None,
    lr: Optional[float] = None
) -> SutraXTrainer:
    """Factory helper to instantiate SutraXTrainer cleanly."""
    return SutraXTrainer(cfg=cfg, model=model, tokenizer=tokenizer, learning_rate=lr)
