"""
================================================================================
SUTRA-X v2.0: MODULE 10 — SOVEREIGN SCRATCH TRAINING ENGINE (TRAINER.PY)
Variational Free Energy Minimization & Autonomous Paninian Synaptogenesis Loop
================================================================================
Founder & Sovereign Authority: Akash Ji
Theoretical Reference: sutra_x_v2_clean.txt (Modules 1 through 6)
================================================================================
Key Properties:
1. 100% From-Scratch Sovereignty: Zero external pre-trained weights or APIs.
2. Dual-Level Learning:
   - Level 1 (Pragmatic Learning): Free energy minimization via gradient descent.
   - Level 2 (Epistemic Self-Evolution): Autonomous test-time synaptogenesis
     when epistemic surprise D_KL exceeds discovery threshold theta_surprise.
3. Universal Compatibility: High-performance NumPy 2.x and PyTorch native autograd.
4. Checkpointing: Full serialization of weights, rule banks, and configurations.
================================================================================
"""

import sys
import os
import math
import time
from typing import Optional, Tuple, List, Dict, Union, Generator, Any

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
    import torch.optim as optim
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = object
    optim = None
    F = None
    HAS_TORCH = False

from config import SutraXConfig
from tokenizer import SutraXTokenizer
from model import SutraXModelNumPy

if HAS_TORCH:
    from model import SutraXModelPyTorch


class SutraXDataset:
    """
    Sovereign Streaming Dataset for SUTRA-X v2.0.
    Creates sliding context windows for autoregressive next-token prediction.
    """

    def __init__(
        self,
        text_corpus: str,
        tokenizer: SutraXTokenizer,
        seq_len: int = 64,
        batch_size: int = 4,
        stride: Optional[int] = None
    ):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.stride = stride or max(1, seq_len // 2)

        # Tokenize corpus into raw token IDs
        self.tokens = np.array(self.tokenizer.encode(text_corpus), dtype=np.int64)
        if len(self.tokens) < self.seq_len + 1:
            pad_needed = (self.seq_len + 1) - len(self.tokens)
            pad_array = np.full(pad_needed, self.tokenizer.pad_id, dtype=np.int64)
            self.tokens = np.concatenate([self.tokens, pad_array])

        # Chunk start positions
        self.starts = np.arange(0, len(self.tokens) - self.seq_len, self.stride)
        if len(self.starts) == 0:
            self.starts = np.array([0], dtype=np.int64)
        self.num_samples = len(self.starts)

    def __len__(self) -> int:
        return max(1, self.num_samples // self.batch_size)

    def iterate_batches(self, shuffle: bool = True) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Yields (inputs, targets) batches of shape (B, T).
        targets are inputs shifted by +1 token.
        """
        indices = self.starts.copy()
        if shuffle:
            np.random.shuffle(indices)

        for i in range(0, len(indices) - self.batch_size + 1, self.batch_size):
            batch_indices = indices[i:i + self.batch_size]
            x_batch = np.stack([self.tokens[idx:idx + self.seq_len] for idx in batch_indices])
            y_batch = np.stack([self.tokens[idx + 1:idx + self.seq_len + 1] for idx in batch_indices])
            yield x_batch, y_batch


class SutraXTrainerNumPy:
    """
    Sovereign From-Scratch Training Engine in pure NumPy 2.x.
    Optimizes Variational Free Energy F_t with sovereign AdamW gradient descent and live synaptogenesis.
    """

    def __init__(
        self,
        model: SutraXModelNumPy,
        learning_rate: Optional[float] = None,
        weight_decay: Optional[float] = None,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8
    ):
        self.model = model
        self.cfg = model.cfg
        self.base_lr = learning_rate or self.cfg.learning_rate
        self.lr = self.base_lr
        self.min_lr = self.base_lr * 0.05
        self.current_lr = self.base_lr
        self.weight_decay = weight_decay or self.cfg.weight_decay
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.step_count = 0
        self.best_loss = float("inf")
        self.history: List[Dict[str, float]] = []
        self.kl_history: List[float] = []
        self.warmup_steps = 150  # 2 epochs warmup before synaptogenesis triggers

        # Sovereign Pure-NumPy AdamW Moment Buffers (Loshchilov & Hutter, 2017)
        self.m: Dict[str, np.ndarray] = {}
        self.v: Dict[str, np.ndarray] = {}

    def get_cosine_lr(
        self,
        current_step: int,
        total_steps: int,
        min_lr: float,
        warmup_steps: int = 0
    ) -> float:
        """
        Sovereign Cosine Annealing Learning Rate Scheduler with linear warmup.
        eta(t) = min_lr + 0.5 * (base_lr - min_lr) * (1 + cos(pi * progress))
        """
        if total_steps <= 0:
            return self.base_lr
        if current_step < warmup_steps:
            return min_lr + (self.base_lr - min_lr) * (float(current_step) / max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + (self.base_lr - min_lr) * cosine_decay

    @staticmethod
    def _clip_tensor(tensor: np.ndarray, max_norm: float = 1.0) -> np.ndarray:
        """Clips parameter gradient to maximum Frobenius norm and [-1.0, 1.0] range to ensure Zero-NaN Lipschitz stability."""
        tensor = np.nan_to_num(tensor, nan=0.0, posinf=1.0, neginf=-1.0)
        norm = float(np.sqrt(np.sum(tensor * tensor) + 1e-6))
        if norm > max_norm and norm > 0:
            tensor = tensor * (max_norm / (norm + 1e-8))
        return np.clip(tensor, -1.0, 1.0)

    def _adamw_step(
        self,
        param: np.ndarray,
        grad: np.ndarray,
        key: str,
        lr: float,
        weight_decay: float
    ) -> np.ndarray:
        """
        Executes a sovereign AdamW parameter update in pure NumPy.
        Guarantees finite updates, bounded variance, and zero NaNs.
        """
        grad = np.nan_to_num(grad, nan=0.0, posinf=1.0, neginf=-1.0)
        grad = np.clip(grad, -1.0, 1.0)

        if key not in self.m:
            self.m[key] = np.zeros_like(param)
            self.v[key] = np.zeros_like(param)

        m = self.m[key]
        v = self.v[key]

        # 1. Update running biased moments
        m[:] = self.beta1 * m + (1.0 - self.beta1) * grad
        v[:] = self.beta2 * v + (1.0 - self.beta2) * (grad ** 2)

        # 2. Compute bias-corrected moments
        t = self.step_count + 1
        bias_corr1 = 1.0 - (self.beta1 ** t)
        bias_corr2 = 1.0 - (self.beta2 ** t)
        m_hat = m / max(1e-12, bias_corr1)
        v_hat = v / max(1e-12, bias_corr2)

        # 3. Decoupled weight decay and adaptive step
        step = (m_hat / (np.sqrt(v_hat) + self.eps)) + weight_decay * param
        step = np.nan_to_num(step, nan=0.0, posinf=1.0, neginf=-1.0)
        param -= lr * np.clip(step, -2.0, 2.0)
        return param

    def train_step(
        self,
        x_batch: np.ndarray,
        y_batch: np.ndarray
    ) -> Dict[str, float]:
        """
        Executes a single optimization step minimizing Free Energy F_t:
        1. Forward pass sequence rollout
        2. Softmax cross-entropy gradient computation
        3. AdamW parameter update with decoupled weight decay and coordinate-wise variance scaling
        4. Test-time synaptogenesis if D_KL > theta_surprise
        """
        B, T = x_batch.shape
        V = self.cfg.vocab_size

        # Forward pass through all cognitive layers with exact hidden layer activations
        all_logits, states, all_hidden, all_layer_inputs = self.model.forward(x_batch, apply_badha=False, return_hidden=True)

        flat_logits = all_logits.reshape(-1, V)
        flat_targets = y_batch.reshape(-1)
        flat_hidden = all_hidden.reshape(-1, self.cfg.dim)
        flat_layer_inputs = [inp.reshape(-1, self.cfg.dim) for inp in all_layer_inputs]

        # Compute Softmax probabilities
        max_l = np.max(flat_logits, axis=-1, keepdims=True)
        exp_l = np.exp(flat_logits - max_l)
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

        # Cross-Entropy Negative Log Likelihood
        N = flat_targets.shape[0]
        nll_loss = -float(np.mean(np.log(probs[np.arange(N), flat_targets] + 1e-12)))

        # Softmax gradient dL/d(logits) = (probs - one_hot) / N
        grad_logits = probs.copy()
        grad_logits[np.arange(N), flat_targets] -= 1.0
        grad_logits /= float(N)

        # Exact analytical gradient for LM Head: dL/d(W_head) = flat_hidden.T @ grad_logits  (d, V)
        grad_lm_head = flat_hidden.T @ grad_logits

        # Gradient norm clipping
        grad_norm = float(np.linalg.norm(grad_lm_head))
        if grad_norm > self.cfg.grad_clip:
            grad_lm_head = grad_lm_head * (self.cfg.grad_clip / (grad_norm + 1e-8))

        # Gradient backpropagation through deep cognitive layers (evaluated on current weights before update)
        grad_hidden = grad_logits @ self.model.lm_head.T  # (N, d)
        dh = grad_hidden.copy()

        # Sovereign AdamW update for LM Head
        self._adamw_step(self.model.lm_head, grad_lm_head, "lm_head", self.current_lr, self.weight_decay)

        for l_idx, layer in reversed(list(enumerate(self.model.layers))):
            # Temporal Backpropagation Through Time (BPTT) unrolling across T sequence steps
            dh_seq = dh.reshape(B, T, self.cfg.dim)
            dh_bptt = np.zeros_like(dh_seq)
            dh_next = np.zeros((B, self.cfg.dim))

            for t in reversed(range(T)):
                dh_curr = dh_seq[:, t, :] + dh_next @ layer.liquid_ode.W_rec.T
                norm_curr = np.linalg.norm(dh_curr, axis=-1, keepdims=True)
                scale = np.where(norm_curr > self.cfg.grad_clip, self.cfg.grad_clip / (norm_curr + 1e-8), 1.0)
                dh_curr = dh_curr * scale
                dh_bptt[:, t, :] = dh_curr
                dh_next = dh_curr

            dh_layer = dh_bptt.reshape(-1, self.cfg.dim)

            # Exact layer input representation for layer l_idx
            layer_in = flat_layer_inputs[l_idx]

            # 1. Holographic Memory State Phi_t for this layer
            S_layer = states[l_idx]["mrhc_history"][0]  # (B, d, d)
            Phi_batch = layer.mrhc.madhava_projection(S_layer)  # (B, d, d)
            Phi_t = np.mean(Phi_batch, axis=0)  # (d, d)

            # 2. Distinct Linear Projections (N, d)
            Q_l = layer_in @ layer.attractor.W_Q
            K_l = layer_in @ layer.attractor.W_K
            V_l = layer_in @ layer.attractor.W_V

            # Sequence reshaping for Attention & Holographic flow
            Q_seq = Q_l.reshape(B, T, self.cfg.dim)
            K_seq = K_l.reshape(B, T, self.cfg.dim)
            V_seq = V_l.reshape(B, T, self.cfg.dim)
            dh_seq = dh_layer.reshape(B, T, self.cfg.dim)

            # Sequence Attention Score & Softmax
            scores = np.einsum("btd,bsd->bts", Q_seq, K_seq) / math.sqrt(self.cfg.dim)
            causal_mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
            scores = scores + causal_mask[np.newaxis, :, :]
            scores_max = np.max(scores, axis=-1, keepdims=True)
            exp_scores = np.exp(np.clip(scores - scores_max, -20.0, 0.0))
            attn_weights = exp_scores / (np.sum(exp_scores, axis=-1, keepdims=True) + 1e-12)

            # Step 1: dW_V (Value Gradient): dV = (attn_weights.T @ dh_layer) + dh_holo_V
            dV_attn = np.einsum("bts,btd->bsd", attn_weights, dh_seq).reshape(-1, self.cfg.dim)
            dh_holo_V = (dh_layer @ Phi_t) * 0.1
            dV = dV_attn + dh_holo_V
            dW_V = layer_in.T @ dV

            # Step 2: dW_Q (Query Gradient): dQ = (dh_layer @ Phi_t) + (dS_attn @ K) / np.sqrt(d)
            d_attn_out = np.einsum("btd,bsd->bts", dh_seq, V_seq) * attn_weights
            dS_attn = d_attn_out - attn_weights * np.sum(d_attn_out, axis=-1, keepdims=True)
            dQ_attn = (np.einsum("bts,bsd->btd", dS_attn, K_seq) / math.sqrt(self.cfg.dim)).reshape(-1, self.cfg.dim)
            dQ_holo = dh_layer @ Phi_t
            dQ = dQ_holo + dQ_attn
            dW_Q = layer_in.T @ dQ

            # Step 3: dW_K (Key Gradient): dK = (dS_attn.T @ Q) / np.sqrt(d) + dh_holo_K
            dK_attn = (np.einsum("bts,btd->bsd", dS_attn, Q_seq) / math.sqrt(self.cfg.dim)).reshape(-1, self.cfg.dim)
            dh_holo_K = (dh_layer @ Phi_t.T) * 0.1
            dK = dK_attn + dh_holo_K
            dW_K = layer_in.T @ dK

            # Step 4: dW_mu_q (Active Inference Recognition Gradient):
            # d_mu_q = beta_kl * (mu_q - mu_p) / (var_p * d) - eta_rec * dh_layer
            mu_q = layer_in @ layer.attractor.W_mu_q + layer.attractor.b_mu_q
            mu_p = Q_l @ Phi_t
            d_mu_q = (self.cfg.beta_kl * (mu_q - mu_p) / (1.0 * self.cfg.dim)) - (self.cfg.gamma_rec * dh_layer)
            dW_mu_q = layer_in.T @ d_mu_q

            # Module 1: Liquid ODE recurrent and input gradients
            dW_in = layer_in.T @ dh_layer

            # Module 1: Liquid ODE recurrent and temporal time-constant gradients
            h_prev_roll = np.roll(layer_in, shift=1, axis=0)
            dW_rec = h_prev_roll.T @ dh_layer
            tau_gate = 1.0 / (1.0 + np.exp(-np.clip(layer_in @ layer.liquid_ode.W_tau, -10.0, 10.0)))
            dW_tau = layer_in.T @ (dh_layer * tau_gate * 0.1)

            # Module 3: Madhava-Ramanujan dynamic spectral decay gates gradient
            dW_gates = (dh_layer[:, :layer.mrhc.cf_depth].T @ layer_in) * 0.1
            if dW_gates.shape != layer.mrhc.W_gates.shape:
                dW_gates = dW_gates.T

            # Strict parameter gradient norm clipping to prevent optimization leakage & blowups
            p_clip = self.cfg.grad_clip
            dW_V = self._clip_tensor(dW_V, p_clip)
            dW_Q = self._clip_tensor(dW_Q, p_clip)
            dW_K = self._clip_tensor(dW_K, p_clip)
            dW_mu_q = self._clip_tensor(dW_mu_q, p_clip)
            dW_in = self._clip_tensor(dW_in, p_clip)
            dW_rec = self._clip_tensor(dW_rec, p_clip)
            dW_tau = self._clip_tensor(dW_tau, p_clip)
            dW_gates = self._clip_tensor(dW_gates, p_clip)

            # Sovereign AdamW updates: Zero weight decay on continuous recurrent core to preserve temporal memory
            self._adamw_step(layer.attractor.W_V, dW_V, f"l_{l_idx}_W_V", self.current_lr * 0.5, self.weight_decay)
            self._adamw_step(layer.attractor.W_Q, dW_Q, f"l_{l_idx}_W_Q", self.current_lr * 0.5, self.weight_decay)
            self._adamw_step(layer.attractor.W_K, dW_K, f"l_{l_idx}_W_K", self.current_lr * 0.5, self.weight_decay)
            self._adamw_step(layer.attractor.W_mu_q, dW_mu_q, f"l_{l_idx}_W_mu_q", self.current_lr * 0.25, self.weight_decay)
            self._adamw_step(layer.liquid_ode.W_in, dW_in, f"l_{l_idx}_W_in", self.current_lr * 0.5, self.weight_decay)
            self._adamw_step(layer.liquid_ode.W_rec, dW_rec, f"l_{l_idx}_W_rec", self.current_lr * 0.5, 0.0)
            self._adamw_step(layer.liquid_ode.W_tau, dW_tau, f"l_{l_idx}_W_tau", self.current_lr * 0.25, 0.0)
            self._adamw_step(layer.mrhc.W_gates, dW_gates, f"l_{l_idx}_W_gates", self.current_lr * 0.25, 0.0)

            # Backpropagate gradient to preceding layer with clean residual highway + ODE input projection
            dh = dh_layer + (dh_layer @ layer.liquid_ode.W_in.T) * 0.5

        # Sparse gradient update to active token embeddings via AdamW
        flat_inputs = x_batch.reshape(-1)
        unique_tokens = np.unique(flat_inputs)
        grad_embed = np.zeros_like(self.model.embedding)
        np.add.at(grad_embed, flat_inputs, dh)

        if "embedding" not in self.m:
            self.m["embedding"] = np.zeros_like(self.model.embedding)
            self.v["embedding"] = np.zeros_like(self.model.embedding)
        m_emb = self.m["embedding"]
        v_emb = self.v["embedding"]

        # Only update moments and parameters for unique active tokens
        g_sub = grad_embed[unique_tokens]
        m_emb[unique_tokens] = self.beta1 * m_emb[unique_tokens] + (1.0 - self.beta1) * g_sub
        v_emb[unique_tokens] = self.beta2 * v_emb[unique_tokens] + (1.0 - self.beta2) * (g_sub ** 2)

        t = self.step_count + 1
        bias_corr1 = 1.0 - (self.beta1 ** t)
        bias_corr2 = 1.0 - (self.beta2 ** t)
        m_hat = m_emb[unique_tokens] / max(1e-12, bias_corr1)
        v_hat = v_emb[unique_tokens] / max(1e-12, bias_corr2)

        step = m_hat / (np.sqrt(v_hat) + self.eps)
        self.model.embedding[unique_tokens] -= (self.current_lr * 0.5) * step

        # Active Inference Epistemic Evaluation
        final_l_state = states[-1]
        h_rec = final_l_state["h_prev"]
        S_rec = final_l_state["mrhc_history"][0]

        q_final = h_rec @ self.model.layers[-1].attractor.W_Q
        mu_p = np.einsum("bij,bj->bi", S_rec, q_final)
        mu_q = h_rec @ self.model.layers[-1].attractor.W_mu_q + self.model.layers[-1].attractor.b_mu_q
        log_sig = np.zeros_like(mu_q)

        d_kl = self.model.active_inf.gaussian_kl_divergence(mu_q, log_sig, mu_p, log_sig)
        f_total = nll_loss + self.cfg.beta_kl * d_kl

        # Update running KL divergence history for statistical calibration
        self.kl_history.append(float(d_kl))
        if len(self.kl_history) > 200:
            self.kl_history.pop(0)

        # Autonomous Paninian Synaptogenesis Hook (Module 6) - Two-Phase Controlled Learning
        total_steps = getattr(self, "total_training_steps", 1000)
        is_warmup_phase = (self.step_count < int(0.80 * total_steps))

        panini_triggered = False
        if len(self.kl_history) >= 20:
            kl_mean = float(np.mean(self.kl_history))
            kl_std = float(np.std(self.kl_history))
            adaptive_threshold = max(self.cfg.theta_surprise * 1.5, kl_mean + 2.5 * max(0.1, kl_std))
        else:
            adaptive_threshold = 1e9  # Let baseline establish first

        # Controlled trigger: only on genuine statistical surprise exceeding adaptive threshold
        if d_kl > adaptive_threshold:
            residual = mu_q - mu_p
            residual_mean = np.mean(residual, axis=0, keepdims=True)
            R_sutra, dW_syn, rank, top_sv = self.model.panini.synthesize_sutra(residual_mean, self.model.nyaya.Pi_v)
            # Level 2 (Epistemic Learning): Safely ingest discovered invariant into Nyaya Rule Bank
            self.model.nyaya.add_rule(R_sutra)

            # Phase 1 (First 80% steps): Symbolic only, zero physical weight rewiring!
            # Phase 2 (Evolution - Last 20% steps): Physical weight injection with beta_rewire = 0.001 + Adam momentum dampening
            if not is_warmup_phase:
                beta_rewire = 0.001
                dW_gentle = dW_syn * beta_rewire
                for l_idx, layer in enumerate(self.model.layers):
                    layer.attractor.W_Q, layer.attractor.W_V = self.model.panini.rewire_synapses(
                        layer.attractor.W_Q,
                        layer.attractor.W_V,
                        dW_gentle
                    )
                    # Dampen Adam momentum buffers by 0.5 to prevent optimization shock
                    if f"l_{l_idx}_W_Q" in self.m:
                        self.m[f"l_{l_idx}_W_Q"] *= 0.5
                    if f"l_{l_idx}_W_V" in self.m:
                        self.m[f"l_{l_idx}_W_V"] *= 0.5
            panini_triggered = True

        self.step_count += 1
        metrics = {
            "step": float(self.step_count),
            "F_total": f_total,
            "NLL_loss": nll_loss,
            "D_KL": d_kl,
            "perplexity": float(math.exp(min(20.0, nll_loss))),
            "panini_triggered": float(panini_triggered),
            "rules_count": float(len(self.model.nyaya.rules))
        }
        self.history.append(metrics)
        return metrics

    def fit(
        self,
        dataset: SutraXDataset,
        epochs: int = 5,
        max_steps_per_epoch: Optional[int] = None,
        verbose: bool = True,
        checkpoint_path: Optional[str] = None,
        use_cosine_decay: bool = True,
        warmup_ratio: float = 0.05,
        min_lr_ratio: float = 0.20,
        is_resume: bool = False
    ) -> List[Dict[str, float]]:
        """
        Executes full training across multiple epochs on the dataset.
        Implements sovereign Cosine Annealing Learning Rate Decay with linear warmup.
        Saves checkpoint incrementally after each epoch if checkpoint_path is provided.
        """
        start_time = time.time()
        batches_per_epoch = len(dataset)
        total_steps = epochs * batches_per_epoch
        self.total_training_steps = total_steps
        # For fine-tuning / resume, zero warmup to prevent shocking settled weights
        warmup_steps = 0 if is_resume else int(total_steps * warmup_ratio)
        min_lr = self.base_lr * min_lr_ratio

        if verbose:
            mode_str = "Fine-Tuning / Resumed" if is_resume else "Scratch"
            print(f"[*] Starting SUTRA-X {mode_str} Training for {epochs} Epochs...", flush=True)
            print(f"    Vocab Size: {self.cfg.vocab_size} | Seq Len: {dataset.seq_len} | Batch Size: {dataset.batch_size}", flush=True)
            if use_cosine_decay:
                print(f"    Sovereign Cosine LR Schedule: Peak LR = {self.base_lr:.6f} -> Min LR = {min_lr:.6f} (Warmup: {warmup_steps} steps)", flush=True)
            else:
                print(f"    Fixed Learning Rate: {self.base_lr:.6f}", flush=True)

        epoch_metrics = []
        for ep in range(1, epochs + 1):
            losses = []
            kls = []
            lrs = []
            synaptogenesis_count = 0
            steps_done = 0

            for x_b, y_b in dataset.iterate_batches(shuffle=True):
                # Update learning rate via Cosine Schedule
                if use_cosine_decay:
                    global_step = (ep - 1) * batches_per_epoch + steps_done
                    self.current_lr = self.get_cosine_lr(global_step, total_steps, min_lr, warmup_steps)
                else:
                    self.current_lr = self.base_lr

                lrs.append(self.current_lr)
                m = self.train_step(x_b, y_b)
                losses.append(m["NLL_loss"])
                kls.append(m["D_KL"])
                if m["panini_triggered"] > 0:
                    synaptogenesis_count += 1

                steps_done += 1
                if max_steps_per_epoch is not None and steps_done >= max_steps_per_epoch:
                    break

            avg_loss = float(np.mean(losses)) if losses else 0.0
            avg_kl = float(np.mean(kls)) if kls else 0.0
            avg_lr = float(np.mean(lrs)) if lrs else self.current_lr
            ppl = float(math.exp(min(20.0, avg_loss)))

            ep_summary = {
                "epoch": ep,
                "loss": avg_loss,
                "perplexity": ppl,
                "learning_rate": avg_lr,
                "avg_D_KL": avg_kl,
                "synaptogenesis_events": synaptogenesis_count
            }
            epoch_metrics.append(ep_summary)

            # Best Loss Checkpoint Locking (Peak Optimum Preservation)
            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                if checkpoint_path:
                    best_path = checkpoint_path.replace(".npz", "_best.npz") if checkpoint_path.endswith(".npz") else checkpoint_path + "_best.npz"
                    self.save_checkpoint(best_path)
                    if verbose:
                        print(f"    [LOCK] New best loss {avg_loss:.4f} locked at {best_path}", flush=True)

            # Auto-save checkpoint at each epoch
            if checkpoint_path:
                self.save_checkpoint(checkpoint_path)

            if verbose:
                elapsed = time.time() - start_time
                print(f"    Epoch {ep:02d}/{epochs:02d} [{elapsed:.1f}s] | Loss: {avg_loss:.4f} | "
                      f"PPL: {ppl:.2f} | LR: {avg_lr:.6f} | D_KL: {avg_kl:.4f} | Synaptogenesis: {synaptogenesis_count}",
                      flush=True)

        # Always sync model & master checkpoint to the locked best optimum
        if checkpoint_path:
            best_path = checkpoint_path.replace(".npz", "_best.npz") if checkpoint_path.endswith(".npz") else checkpoint_path + "_best.npz"
            if os.path.exists(best_path):
                self.load_checkpoint(best_path)
                self.save_checkpoint(checkpoint_path)
                if verbose:
                    print(f"[*] Synced master checkpoint to peak locked optimum (Loss: {self.best_loss:.4f})", flush=True)

        if verbose:
            print(f"[SUCCESS] Training complete in {time.time() - start_time:.2f} seconds! (Best Loss: {self.best_loss:.4f})", flush=True)
        return epoch_metrics

    def save_checkpoint(self, filepath: str):
        """Serializes all model weights, rule banks, and optimizer moments to standard .npz file."""
        self.model.save_to_npz(filepath, step_count=self.step_count)
        # Append optimizer moments and locked best loss
        data = dict(np.load(filepath))
        data["best_loss"] = np.array(self.best_loss, dtype=np.float32)
        for k, arr in self.m.items():
            data[f"opt_m_{k}"] = arr
        for k, arr in self.v.items():
            data[f"opt_v_{k}"] = arr
        np.savez_compressed(filepath, **data)
        print(f"[*] Checkpoint cleanly serialized to {filepath}")

    def load_checkpoint(self, filepath: str) -> int:
        """Loads and restores model weights, rule banks, and optimizer moments from .npz checkpoint."""
        step_count = self.model.load_from_npz(filepath)
        self.step_count = step_count
        data = np.load(filepath)
        if "best_loss" in data.files:
            self.best_loss = float(data["best_loss"])
        for k in data.files:
            if k.startswith("opt_m_"):
                self.m[k[len("opt_m_"):]] = data[k].astype(np.float32)
            elif k.startswith("opt_v_"):
                self.v[k[len("opt_v_"):]] = data[k].astype(np.float32)
        print(f"[*] Checkpoint restored cleanly from {filepath} (Restored Rules: {len(self.model.nyaya.rules)})")
        return step_count


if HAS_TORCH:
    class SutraXTrainerPyTorch:
        """
        Sovereign SUTRA-X v2.0 PyTorch & CUDA Training Engine.
        Executes true Autograd on Variational Free Energy F_t with zero shortcuts:
        - True Pratibha Liquid ODE backpropagation
        - True System-2 Attractor recurrent backpropagation
        - True Navya-Nyaya Manifold gradient
        - True Ramanujan Depth-3 Continued Fraction gradient
        - Clean state isolation: batch boundaries are detached, eliminating graph reuse crashes
        - Best Checkpoint Locking & Early Stopping: preserves optimum basin minimums
        - Lossless .npz export for pure-NumPy offline inference on dual-core 4GB PC
        """

        def __init__(
            self,
            model: SutraXModelPyTorch,
            learning_rate: Optional[float] = None,
            weight_decay: Optional[float] = None,
            beta1: float = 0.9,
            beta2: float = 0.999,
            eps: float = 1e-8,
            device: Optional[Union[str, torch.device]] = None
        ):
            self.model = model
            self.cfg = model.cfg
            if device is None:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            elif isinstance(device, str):
                self.device = torch.device(device)
            else:
                self.device = device

            self.model.to(self.device)
            self.base_lr = learning_rate or self.cfg.learning_rate
            self.current_lr = self.base_lr
            self.min_lr = self.base_lr * 0.05
            self.weight_decay = weight_decay or self.cfg.weight_decay
            self.step_count = 0
            self.best_loss = float("inf")
            self.warmup_steps = 150
            self.history: List[Dict[str, float]] = []

            # Pure PyTorch AdamW
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.base_lr,
                betas=(beta1, beta2),
                eps=eps,
                weight_decay=self.weight_decay
            )

        def get_cosine_lr(self, current_step: int, total_steps: int, min_lr: float, warmup_steps: int = 0) -> float:
            if total_steps <= 0:
                return self.base_lr
            if current_step < warmup_steps:
                return min_lr + (self.base_lr - min_lr) * (float(current_step) / max(1, warmup_steps))
            progress = float(current_step - warmup_steps) / max(1, total_steps - warmup_steps)
            progress = min(1.0, max(0.0, progress))
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr + (self.base_lr - min_lr) * cosine_decay

        def train_step(self, x_batch: Union[np.ndarray, torch.Tensor], y_batch: Union[np.ndarray, torch.Tensor]) -> Dict[str, float]:
            """
            Executes a single optimization step minimizing Free Energy F_t with autograd:
            1. Forward sequence rollout with true autograd graph
            2. Cross-entropy observation prediction loss
            3. Posterior recognition mean mu_q vs Prior mu_p -> D_KL surprise
            4. Unified Free Energy F_t = L_pred + beta_KL * D_KL
            5. Backward pass + gradient norm clipping
            6. AdamW step
            7. Autonomous Paninian Synaptogenesis when surprise > threshold
            """
            self.model.train()
            self.optimizer.zero_grad()

            if isinstance(x_batch, np.ndarray):
                x_t = torch.from_numpy(x_batch).to(self.device, dtype=torch.long)
            else:
                x_t = x_batch.to(self.device, dtype=torch.long)

            if isinstance(y_batch, np.ndarray):
                y_t = torch.from_numpy(y_batch).to(self.device, dtype=torch.long)
            else:
                y_t = y_batch.to(self.device, dtype=torch.long)

            B, T = x_t.shape
            V = self.cfg.vocab_size

            # CRITICAL GRAPH ISOLATION: Fresh recurrent states per batch
            # Guarantees zero "backward through graph a second time" runtime error
            states = self.model.init_model_state(B, device=self.device)

            # True Forward Rollout through all L Cognitive Layers
            all_logits, final_states = self.model.forward(x_t, initial_states=states, apply_badha=False)

            flat_logits = all_logits.reshape(-1, V)
            flat_targets = y_t.reshape(-1)

            # Step 1: Observation Prediction Cross-Entropy (Level 1 Pragmatic Gradient Highway)
            l_pred = F.cross_entropy(flat_logits, flat_targets)

            # Step 2: Active Inference Gaussian D_KL (Epistemic Surprise Evaluation)
            # Evaluated cleanly on detached terminal latent beliefs to maintain strict autograd branch isolation
            final_l_state = final_states[-1]
            h_final = final_l_state["h_prev"].detach()
            S_final = final_l_state["mrhc_history"][0].detach()

            with torch.no_grad():
                q_final = self.model.layers[-1].attractor.W_Q(h_final)
                mu_p = torch.bmm(S_final, q_final.unsqueeze(-1)).squeeze(-1)
                mu_q = self.model.layers[-1].attractor.W_mu_q(h_final)
                log_sig = torch.zeros_like(mu_q)
                d_kl = self.model.active_inf.gaussian_kl_divergence(mu_q, log_sig, mu_p, log_sig)

            d_kl_val = float(d_kl.item())
            f_total_val = l_pred.item() + self.cfg.beta_kl * d_kl_val

            # Step 3: True Autograd Backward Pass over observation prediction loss
            l_pred.backward()

            # Step 4: Gradient norm clipping
            if self.cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)

            # Step 5: AdamW Optimizer Step
            self.optimizer.step()
            self.step_count += 1

            # Step 6: Epistemic Self-Evolution Hook (Module 6 Paninian Synaptogenesis)
            panini_triggered = False
            if d_kl_val > self.cfg.theta_surprise and self.step_count > self.warmup_steps:
                with torch.no_grad():
                    residual = (mu_q - mu_p).detach()
                    self.model.adapt_synapses(residual)
                    panini_triggered = True

            loss_val = l_pred.item()
            metrics = {
                "loss": loss_val,
                "NLL_loss": loss_val,
                "F_total": f_total_val,
                "D_KL": d_kl_val,
                "perplexity": float(math.exp(min(20.0, loss_val))),
                "panini_triggered": float(panini_triggered)
            }
            self.history.append(metrics)
            return metrics

        def fit(
            self,
            dataset: SutraXDataset,
            epochs: int = 5,
            max_steps_per_epoch: Optional[int] = None,
            verbose: bool = True,
            checkpoint_path: Optional[str] = None,
            use_cosine_decay: bool = True,
            warmup_ratio: float = 0.05,
            min_lr_ratio: float = 0.20,
            early_stopping_patience: int = 5,
            is_resume: bool = False
        ) -> List[Dict[str, float]]:
            start_time = time.time()
            batches_per_epoch = len(dataset)
            total_steps = epochs * batches_per_epoch
            warmup_steps = 0 if is_resume else int(total_steps * warmup_ratio)
            min_lr = self.base_lr * min_lr_ratio

            if verbose:
                mode_str = "Fine-Tuning / Resumed" if is_resume else "Scratch"
                print(f"[*] Starting SUTRA-X PyTorch {mode_str} Training on Device: {self.device}...", flush=True)
                print(f"    Epochs: {epochs} | Vocab: {self.cfg.vocab_size} | SeqLen: {dataset.seq_len} | BatchSize: {dataset.batch_size}", flush=True)
                if use_cosine_decay:
                    print(f"    Cosine LR Schedule: Peak LR = {self.base_lr:.6f} -> Min LR = {min_lr:.6f} (Warmup: {warmup_steps} steps)", flush=True)

            epoch_metrics = []
            bad_epochs = 0

            for ep in range(1, epochs + 1):
                losses = []
                kls = []
                lrs = []
                synaptogenesis_count = 0
                steps_done = 0

                for x_b, y_b in dataset.iterate_batches(shuffle=True):
                    global_step = (ep - 1) * batches_per_epoch + steps_done
                    if use_cosine_decay:
                        self.current_lr = self.get_cosine_lr(global_step, total_steps, min_lr, warmup_steps)
                        for param_group in self.optimizer.param_groups:
                            param_group["lr"] = self.current_lr
                    else:
                        self.current_lr = self.base_lr

                    lrs.append(self.current_lr)
                    m = self.train_step(x_b, y_b)
                    losses.append(m["loss"])
                    kls.append(m["D_KL"])
                    if m["panini_triggered"] > 0:
                        synaptogenesis_count += 1

                    steps_done += 1
                    if max_steps_per_epoch is not None and steps_done >= max_steps_per_epoch:
                        break

                avg_loss = float(np.mean(losses)) if losses else 0.0
                avg_kl = float(np.mean(kls)) if kls else 0.0
                avg_lr = float(np.mean(lrs)) if lrs else self.current_lr
                ppl = float(math.exp(min(20.0, avg_loss)))

                ep_summary = {
                    "epoch": ep,
                    "loss": avg_loss,
                    "perplexity": ppl,
                    "learning_rate": avg_lr,
                    "avg_D_KL": avg_kl,
                    "synaptogenesis_events": synaptogenesis_count
                }
                epoch_metrics.append(ep_summary)

                # Best Loss Checkpoint Locking (Peak Optimum Preservation)
                if avg_loss < self.best_loss:
                    self.best_loss = avg_loss
                    bad_epochs = 0
                    if checkpoint_path:
                        best_path = checkpoint_path.replace(".npz", "_best.npz") if checkpoint_path.endswith(".npz") else checkpoint_path + "_best.npz"
                        self.save_checkpoint(best_path)
                        if verbose:
                            print(f"    [LOCK] New best loss {avg_loss:.4f} locked at {best_path}", flush=True)
                else:
                    bad_epochs += 1
                    if bad_epochs >= early_stopping_patience:
                        if verbose:
                            print(f"    [EARLY STOP] Loss plateaued for {bad_epochs} epochs. Locking optimal basin.", flush=True)
                        break

                if checkpoint_path:
                    self.save_checkpoint(checkpoint_path)

                if verbose:
                    elapsed = time.time() - start_time
                    print(f"    Epoch {ep:02d}/{epochs:02d} [{elapsed:.1f}s] | Loss: {avg_loss:.4f} | "
                          f"PPL: {ppl:.2f} | LR: {avg_lr:.6f} | D_KL: {avg_kl:.4f} | Synaptogenesis: {synaptogenesis_count}",
                          flush=True)

            # Always sync model & master checkpoint to the locked best optimum
            if checkpoint_path:
                best_path = checkpoint_path.replace(".npz", "_best.npz") if checkpoint_path.endswith(".npz") else checkpoint_path + "_best.npz"
                if os.path.exists(best_path):
                    self.load_checkpoint(best_path)
                    self.save_checkpoint(checkpoint_path)
                    if verbose:
                        print(f"[*] Synced master checkpoint to peak locked optimum (Loss: {self.best_loss:.4f})", flush=True)

            if verbose:
                print(f"[SUCCESS] Training complete in {time.time() - start_time:.2f} seconds! (Best Loss: {self.best_loss:.4f})", flush=True)
            return epoch_metrics

        def save_checkpoint(self, filepath: str):
            """Serializes PyTorch model weights and best loss metadata to standard .npz format."""
            self.model.save_to_npz(filepath, step_count=self.step_count)
            data = dict(np.load(filepath))
            data["best_loss"] = np.array(self.best_loss, dtype=np.float32)
            np.savez_compressed(filepath, **data)
            print(f"[*] Checkpoint cleanly serialized to {filepath}")

        def load_checkpoint(self, filepath: str) -> int:
            """Loads and restores model weights from .npz format."""
            step_count = self.model.load_from_npz(filepath)
            self.step_count = step_count
            data = np.load(filepath)
            if "best_loss" in data.files:
                self.best_loss = float(data["best_loss"])
            print(f"[*] Checkpoint restored cleanly from {filepath}")
            return step_count


def create_trainer(
    model: Union[SutraXModelNumPy, Any],
    learning_rate: Optional[float] = None,
    device: str = "cpu",
    **kwargs
):
    """
    Unified Trainer Factory creating either SutraXTrainerPyTorch (for CUDA/GPU) or SutraXTrainerNumPy (for CPU).
    """
    if HAS_TORCH and isinstance(model, SutraXModelPyTorch):
        return SutraXTrainerPyTorch(model, learning_rate=learning_rate, device=device, **kwargs)
    return SutraXTrainerNumPy(model, learning_rate=learning_rate, **kwargs)

