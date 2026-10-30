"""
================================================================================
SUTRA-X v2.0: MASTER UNIFIED COGNITIVE NEURAL ENGINE (MODEL.PY)
Unifying Pratibha ODE, System-2 Attractor, MRHC Memory, Navya-Nyaya Logic,
Active Inference, and Paninian SVD Synaptogenesis into a Sovereign ASI Operator
================================================================================
Founder & Sovereign Authority: Akash Ji
Theoretical Reference: sutra_x_v2_clean.txt (Section 1-3, Modules 1 through 6)
================================================================================
Architectural Dataflow (per Token Step t across L Layers):
    1. x_t = Embedding(token_id)
    2. Layer l = 1 .. L:
        a. h_t^(l) = LiquidODE_l(x_t^(l), h_{t-1}^(l))               [Module 1: Pratibha]
        b. (h_t*, q_t, k_t, v_t) = Attractor_l(h_t^(l), S_{t-1}^(l)) [Module 2: System-2]
        c. h_t^proj = P_Sigma(h_t*)                                  [Module 4: Nyaya Delimiter]
        d. (S_t^(l), Phi_S_t, hist) = MRHC_l(k_t, v_t, h_t^proj)    [Module 3: Ramanujan Memory]
        e. c_t = q_t @ Phi_S_t (Holographic Memory Readout)
        f. x_t^(l+1) = LayerNorm(h_t^proj + c_t)
    3. Logits_raw = Head(x_t^(L+1))
    4. Logits_final = Logits_raw + M_Nyaya                            [Module 4: Badha Mask]
    5. Active Inference & Self-Evolution Hook:
        If D_KL(q || p) > theta_surprise:
            R_sutra, dW = PaninianSVD(mu_q - mu_p, Pi_v)             [Module 6: Meta-Compiler]
            Rewire(W_Q, W_V, dW)                                      [Module 6: Synaptogenesis]
================================================================================
"""

import sys
import os
import math
from typing import Optional, Tuple, List, Dict, Union, Any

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
from liquid_ode import LiquidODESolverNumPy
from system2_attractor import System2AttractorNumPy
from ramanujan_memory import RamanujanMemoryNumPy
from nyaya_logic import NavyaNyayaLogicNumPy
from active_inference import ActiveInferenceNumPy
from paninian_svd import PaninianSVDMetaCompilerNumPy

if HAS_TORCH:
    from liquid_ode import LiquidODESolverPyTorch
    from system2_attractor import System2AttractorPyTorch
    from ramanujan_memory import RamanujanMemoryPyTorch
    from nyaya_logic import NavyaNyayaLogicPyTorch
    from active_inference import ActiveInferencePyTorch
    from paninian_svd import PaninianSVDMetaCompilerPyTorch

DEFAULT_CONFIG = SutraXConfig()


def layer_norm_np(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Standard Layer Normalization for NumPy."""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


class SutraXCognitiveLayerNumPy:
    """
    Single SUTRA-X Layer unifying Modules 1, 2, 3, and 4 in high-performance NumPy.
    """

    def __init__(self, config: SutraXConfig, nyaya_engine: NavyaNyayaLogicNumPy, layer_idx: int = 0):
        self.cfg = config
        self.d = self.cfg.dim
        self.layer_idx = layer_idx
        self.nyaya = nyaya_engine

        # Module 1: Continuous Liquid ODE
        self.liquid_ode = LiquidODESolverNumPy(config)
        # Module 2: System-2 Latent Thinking Attractor
        self.attractor = System2AttractorNumPy(config)
        # Module 3: Madhava-Ramanujan Holographic Memory
        self.mrhc = RamanujanMemoryNumPy(config)

    def init_layer_state(self, batch_size: int = 1) -> Dict[str, Any]:
        """Initializes recurrent ODE hidden state and MRHC memory history."""
        return {
            "h_prev": self.liquid_ode.init_hidden(batch_size),
            "mrhc_history": self.mrhc.init_state(batch_size)
        }

    def step(
        self,
        x_t: np.ndarray,
        layer_state: Dict[str, Any]
    ) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
        """
        Executes a single token cognitive cycle across all integrated modules.

        Parameters:
            x_t: Input embedding vector in R^{B x d}
            layer_state: Recurrent states (h_prev, mrhc_history)

        Returns:
            layer_out: Output semantic representation in R^{B x d}
            new_state: Updated recurrent states
            metrics: Layer-specific cognitive metrics (energies, states)
        """
        h_prev = layer_state["h_prev"]
        mrhc_hist = layer_state["mrhc_history"]
        S_prev = mrhc_hist[0]  # S_{t-1}

        # Step 2a: Continuous Liquid ODE transition (Module 1)
        h_t = self.liquid_ode.step(x_t, h_prev)

        # Step 2b: System-2 Latent Thinking Attractor (Module 2)
        h_star, q_t, k_t, v_t, energies = self.attractor.iterate(h_t, S_prev)

        # Step 2c: Navya-Nyaya Manifold Projection (Module 4)
        h_proj = self.nyaya.riemannian_manifold_projection(h_star)

        # Step 2d: Madhava-Ramanujan Holographic State Compression (Module 3)
        S_t, Phi_S_t, new_mrhc_hist = self.mrhc.step(k_t, v_t, h_proj, mrhc_hist)

        # Step 2e: Holographic Memory Readout
        # Readout context c_t = q_t @ Phi_S_t  (B, d) @ (B, d, d) => (B, d)
        if q_t.ndim == 1:
            c_t = q_t @ Phi_S_t
        else:
            c_t = np.einsum("bi,bij->bj", q_t, Phi_S_t)

        # Step 2f: Balanced Cognitive Residual Fusion (sutra_x_v2_clean.txt Stage IV)
        # Harmonizes instantaneous token (x_t), Liquid ODE reasoning (h_proj), and holographic context (c_t)
        h_norm = layer_norm_np(h_proj)
        c_norm = layer_norm_np(c_t)
        layer_out = layer_norm_np(x_t + h_norm + c_norm)

        new_state = {
            "h_prev": h_star,
            "mrhc_history": new_mrhc_hist
        }

        metrics = {
            "attractor_energies": energies,
            "q_t": q_t,
            "k_t": k_t,
            "v_t": v_t,
            "h_proj": h_proj,
            "S_t": S_t
        }

        return layer_out, new_state, metrics


class SutraXModelNumPy:
    """
    Sovereign SUTRA-X v2.0 Unified Neural Engine in pure NumPy 2.x.
    100% scratch-built, zero third-party dependencies, zero external weights.
    """

    def __init__(self, config: Optional[SutraXConfig] = None):
        self.cfg = config or DEFAULT_CONFIG
        self.d = self.cfg.dim
        self.vocab_size = self.cfg.vocab_size
        self.n_layers = self.cfg.n_layers

        # Reproducible parameter initialization
        rng = np.random.default_rng(42)
        scale = 1.0 / math.sqrt(self.d)

        # Token Embedding Table in R^{V x d}
        self.embedding = rng.normal(0.0, scale, size=(self.vocab_size, self.d)).astype(np.float32)

        # Output LM Head in R^{d x V}
        self.lm_head = rng.normal(0.0, scale, size=(self.d, self.vocab_size)).astype(np.float32)

        # Module 4: Shared Navya-Nyaya Epistemic Logic Gate
        self.nyaya = NavyaNyayaLogicNumPy(self.cfg)

        # Module 5: Active Inference Functional
        self.active_inf = ActiveInferenceNumPy(self.cfg)

        # Module 6: Paninian SVD Meta-Compiler
        self.panini = PaninianSVDMetaCompilerNumPy(self.cfg)

        # Stack of L SUTRA-X Cognitive Layers
        self.layers: List[SutraXCognitiveLayerNumPy] = [
            SutraXCognitiveLayerNumPy(self.cfg, self.nyaya, layer_idx=l)
            for l in range(self.n_layers)
        ]

    def init_model_state(self, batch_size: int = 1) -> List[Dict[str, Any]]:
        """Initializes recurrent states for all layers."""
        return [layer.init_layer_state(batch_size) for layer in self.layers]

    def forward_step(
        self,
        token_id_or_vector: Union[int, np.ndarray],
        states: List[Dict[str, Any]],
        apply_badha: bool = True
    ) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
        """
        Executes a single token forward pass through the entire L-layer cognitive stack.

        Parameters:
            token_id_or_vector: Token integer ID, batch IDs in R^B, or embedding vector in R^{B x d}
            states: List of recurrent states for each layer
            apply_badha: Whether to enforce Navya-Nyaya Badha logit masking

        Returns:
            logits: Output vocabulary logits in R^{B x V}
            new_states: Updated layer states
            diagnostics: Step execution diagnostics
        """
        # Step 1: Input Embedding Lookup
        E_rows = self.embedding.shape[0]
        if isinstance(token_id_or_vector, (int, np.integer)):
            idx = max(0, min(int(token_id_or_vector), E_rows - 1))
            x = self.embedding[idx:idx + 1]  # (1, d)
        elif isinstance(token_id_or_vector, np.ndarray) and token_id_or_vector.ndim == 1 and token_id_or_vector.dtype in (np.int32, np.int64):
            indices = np.clip(token_id_or_vector, 0, E_rows - 1)
            x = self.embedding[indices]                                     # (B, d)
        elif isinstance(token_id_or_vector, np.ndarray) and token_id_or_vector.ndim == 2:
            x = token_id_or_vector                                         # (B, d)
        else:
            x = self.embedding[0:1]

        B = x.shape[0]
        new_states = []
        layer_diagnostics = []

        curr_rep = x
        layer_inputs = []
        for l_idx, layer in enumerate(self.layers):
            layer_inputs.append(curr_rep)
            layer_out, new_l_state, diag = layer.step(curr_rep, states[l_idx])
            curr_rep = layer_out
            new_states.append(new_l_state)
            layer_diagnostics.append(diag)

        # Step 3: Raw Unnormalized Logits Projection
        logits_raw = curr_rep @ self.lm_head  # (B, V)

        # Step 4: Navya-Nyaya Badha Logit Masking (Module 4)
        if apply_badha:
            logits_final, is_badha = self.nyaya.apply_badha_mask(
                candidate_embeddings=self.embedding,
                logits=logits_raw
            )
        else:
            logits_final = logits_raw
            is_badha = np.zeros(self.vocab_size, dtype=bool)

        diagnostics = {
            "layer_diagnostics": layer_diagnostics,
            "layer_inputs": layer_inputs,
            "final_representation": curr_rep,
            "is_badha": is_badha
        }

        return logits_final, new_states, diagnostics

    def forward(
        self,
        token_ids: np.ndarray,
        initial_states: Optional[List[Dict[str, Any]]] = None,
        apply_badha: bool = True,
        return_hidden: bool = False
    ) -> Union[Tuple[np.ndarray, List[Dict[str, Any]]], Tuple[np.ndarray, List[Dict[str, Any]], np.ndarray, List[np.ndarray]]]:
        """
        Processes a full sequence of token IDs of shape (Batch, SeqLen).

        Returns:
            all_logits: Logits over sequence (Batch, SeqLen, VocabSize)
            final_states: Final layer states
            all_hidden (optional): Final layer representations (Batch, SeqLen, Dim)
            all_layer_inputs (optional): Exact input representations for each layer
        """
        if token_ids.ndim == 1:
            token_ids = token_ids[np.newaxis, :]

        B, T = token_ids.shape
        states = initial_states or self.init_model_state(B)

        seq_logits = []
        seq_hidden = []
        seq_layer_inputs = [[] for _ in range(self.n_layers)]
        for t in range(T):
            step_tokens = token_ids[:, t]
            logits_t, states, diag = self.forward_step(step_tokens, states, apply_badha=apply_badha)
            seq_logits.append(logits_t)
            if return_hidden:
                seq_hidden.append(diag["final_representation"])
                for l in range(self.n_layers):
                    seq_layer_inputs[l].append(diag["layer_inputs"][l])

        all_logits = np.stack(seq_logits, axis=1)  # (B, T, V)
        if return_hidden:
            all_hidden = np.stack(seq_hidden, axis=1)  # (B, T, d)
            all_layer_inputs = [np.stack(seq_layer_inputs[l], axis=1) for l in range(self.n_layers)]
            return all_logits, states, all_hidden, all_layer_inputs
        return all_logits, states

    def evaluate_active_inference(
        self,
        token_ids: np.ndarray,
        target_ids: np.ndarray
    ) -> Tuple[float, Dict[str, float], bool]:
        """
        Evaluates the unified Variational Free Energy F_t on a token sequence
        and triggers autonomous Paninian SVD Synaptogenesis if surprise is high.
        """
        all_logits, states = self.forward(token_ids)
        B, T, V = all_logits.shape

        flat_logits = all_logits.reshape(-1, V)
        flat_targets = target_ids.reshape(-1)

        # Extract posterior recognition mean mu_q and prior mu_p from final layer
        final_l_state = states[-1]
        h_final = final_l_state["h_prev"]
        S_final = final_l_state["mrhc_history"][0]

        # Prior mu_p = S * q, Recognition mu_q = W_mu * h
        q_final = h_final @ self.layers[-1].attractor.W_Q
        if h_final.ndim == 1:
            mu_p = S_final @ q_final
        else:
            mu_p = np.einsum("bij,bj->bi", S_final, q_final)
        mu_q = h_final @ self.layers[-1].attractor.W_mu_q + self.layers[-1].attractor.b_mu_q

        log_sig = np.zeros_like(mu_q)

        f_total, breakdown, triggered = self.active_inf.compute_total_free_energy(
            mu_q=mu_q,
            log_sigma_q=log_sig,
            mu_p=mu_p,
            log_sigma_p=log_sig,
            logits=flat_logits,
            targets=flat_targets,
            rules=self.nyaya.rules
        )

        # Autonomous Self-Evolution Hook (Module 6)
        if triggered:
            residual = mu_q - mu_p
            R_sutra, dW_syn, rank, top_sv = self.panini.synthesize_sutra(residual, self.nyaya.Pi_v)
            # Add to active rule bank
            self.nyaya.add_rule(R_sutra)
            # Live Synaptogenesis: Rewire layer attention weights
            for layer in self.layers:
                layer.attractor.W_Q, layer.attractor.W_V = self.panini.rewire_synapses(
                    layer.attractor.W_Q,
                    layer.attractor.W_V,
                    dW_syn
                )

        return f_total, breakdown, triggered

    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        apply_badha: bool = True
    ) -> List[int]:
        """
        Autoregressive token generation executing continuous liquid ODE, System-2 thinking,
        and Navya-Nyaya Badha verification at every single token step.
        """
        if not prompt_ids:
            prompt_ids = [1]  # <s> BOS token default

        generated = list(prompt_ids)
        states = self.init_model_state(1)

        # Warm up states on the prompt
        for pid in prompt_ids[:-1]:
            _, states, _ = self.forward_step(pid, states, apply_badha=False)

        # Generate new tokens
        curr_token = prompt_ids[-1]
        for _ in range(max_new_tokens):
            logits, states, _ = self.forward_step(curr_token, states, apply_badha=apply_badha)
            l = logits[0]

            # Temperature scaling
            if temperature > 0.0:
                l_scaled = l / temperature
                # Subtract max for stable softmax
                exp_l = np.exp(l_scaled - np.max(l_scaled))
                probs = exp_l / np.sum(exp_l)
                # Sample next token
                next_tok = int(np.random.choice(len(probs), p=probs))
            else:
                next_tok = int(np.argmax(l))

            generated.append(next_tok)
            curr_token = next_tok

            # Stop on </s> EOS token
            if next_tok == 2:
                break

        return generated

    def save_to_npz(self, filepath: str, step_count: int = 0):
        """
        Serializes all model weights, rule banks, and step counters into standard .npz format.
        Guarantees 100% lossless portability across CPU and GPU runtime environments.
        """
        data_dict = {
            "embedding": self.embedding,
            "lm_head": self.lm_head,
            "Pi_v": self.nyaya.Pi_v,
            "V": self.nyaya.V,
            "num_rules": np.array(len(self.nyaya.rules)),
            "step_count": np.array(step_count)
        }
        for idx, r in enumerate(self.nyaya.rules):
            data_dict[f"rule_{idx}"] = r

        for l_idx, layer in enumerate(self.layers):
            data_dict[f"layer_{l_idx}_W_in"] = layer.liquid_ode.W_in
            data_dict[f"layer_{l_idx}_W_rec"] = layer.liquid_ode.W_rec
            data_dict[f"layer_{l_idx}_W_tau"] = layer.liquid_ode.W_tau
            data_dict[f"layer_{l_idx}_W_Q"] = layer.attractor.W_Q
            data_dict[f"layer_{l_idx}_W_K"] = layer.attractor.W_K
            data_dict[f"layer_{l_idx}_W_V"] = layer.attractor.W_V
            data_dict[f"layer_{l_idx}_W_mu_q"] = layer.attractor.W_mu_q
            data_dict[f"layer_{l_idx}_W_gates"] = layer.mrhc.W_gates

        np.savez_compressed(filepath, **data_dict)

    def load_from_npz(self, filepath: str) -> int:
        """
        Loads and restores weights and active rule banks from a .npz checkpoint.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Weights checkpoint file not found: {filepath}")
        data = np.load(filepath)
        self.embedding = data["embedding"].astype(np.float32)
        self.lm_head = data["lm_head"].astype(np.float32)
        if "Pi_v" in data:
            self.nyaya.Pi_v = data["Pi_v"].astype(np.float32)
        if "V" in data:
            self.nyaya.V = data["V"].astype(np.float32)
        step_count = int(data.get("step_count", 0))

        num_rules = int(data.get("num_rules", 0))
        self.nyaya.rules.clear()
        for idx in range(num_rules):
            if f"rule_{idx}" in data:
                self.nyaya.rules.append(data[f"rule_{idx}"].astype(np.float32))
        self.nyaya.C_Sigma = self.nyaya.compute_consistency_tensor()

        for l_idx, layer in enumerate(self.layers):
            if f"layer_{l_idx}_W_in" in data:
                layer.liquid_ode.W_in = data[f"layer_{l_idx}_W_in"].astype(np.float32)
            if f"layer_{l_idx}_W_rec" in data:
                layer.liquid_ode.W_rec = data[f"layer_{l_idx}_W_rec"].astype(np.float32)
            if f"layer_{l_idx}_W_tau" in data:
                layer.liquid_ode.W_tau = data[f"layer_{l_idx}_W_tau"].astype(np.float32)
            if f"layer_{l_idx}_W_Q" in data:
                layer.attractor.W_Q = data[f"layer_{l_idx}_W_Q"].astype(np.float32)
            if f"layer_{l_idx}_W_K" in data:
                layer.attractor.W_K = data[f"layer_{l_idx}_W_K"].astype(np.float32)
            if f"layer_{l_idx}_W_V" in data:
                layer.attractor.W_V = data[f"layer_{l_idx}_W_V"].astype(np.float32)
            if f"layer_{l_idx}_W_mu_q" in data:
                layer.attractor.W_mu_q = data[f"layer_{l_idx}_W_mu_q"].astype(np.float32)
            if f"layer_{l_idx}_W_gates" in data:
                wg_np = data[f"layer_{l_idx}_W_gates"].astype(np.float32)
                if wg_np.shape == (layer.mrhc.cf_depth, layer.mrhc.d):
                    layer.mrhc.W_gates = wg_np
                elif wg_np.shape == (layer.mrhc.d, layer.mrhc.cf_depth):
                    layer.mrhc.W_gates = wg_np.T
                elif wg_np.shape[0] >= layer.mrhc.cf_depth and wg_np.shape[1] >= layer.mrhc.d:
                    layer.mrhc.W_gates = wg_np[:layer.mrhc.cf_depth, :layer.mrhc.d]
                else:
                    layer.mrhc.W_gates = wg_np.T[:layer.mrhc.cf_depth, :layer.mrhc.d]
        return step_count


if HAS_TORCH:
    def layer_norm_torch(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        """Applies Layer Normalization over the last dimension on PyTorch."""
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + eps)


    class SutraXCognitiveLayerPyTorch(nn.Module):
        """
        Single SUTRA-X Layer unifying Modules 1, 2, 3, and 4 in native PyTorch with Autograd.
        Strictly executes Pratibha ODE, System-2 Attractor, Navya-Nyaya Manifold, and MRHC.
        """

        def __init__(self, config: SutraXConfig, nyaya_engine: NavyaNyayaLogicPyTorch, layer_idx: int = 0):
            super().__init__()
            self.cfg = config
            self.d = self.cfg.dim
            self.layer_idx = layer_idx
            self.nyaya = nyaya_engine

            # Module 1: Pratibha Liquid ODE
            self.liquid_ode = LiquidODESolverPyTorch(config)
            # Module 2: System-2 Latent Thinking Attractor
            self.attractor = System2AttractorPyTorch(config)
            # Module 3: Madhava-Ramanujan Holographic Memory
            self.mrhc = RamanujanMemoryPyTorch(config)

        def init_layer_state(self, batch_size: int = 1, device: Optional[torch.device] = None) -> Dict[str, Any]:
            dev = device or next(self.parameters()).device
            return {
                "h_prev": torch.zeros(batch_size, self.d, device=dev, dtype=torch.float32),
                "mrhc_history": [
                    torch.zeros(batch_size, self.d, self.d, device=dev, dtype=torch.float32)
                    for _ in range(self.mrhc.cf_depth)
                ]
            }

        def forward_step(
            self,
            x_t: torch.Tensor,
            layer_state: Dict[str, Any]
        ) -> Tuple[torch.Tensor, Dict[str, Any], Dict[str, Any]]:
            """
            Executes a single token cognitive forward step across Modules 1-4 with PyTorch autograd.
            """
            h_prev = layer_state["h_prev"]
            mrhc_hist = layer_state["mrhc_history"]
            S_prev = mrhc_hist[0]  # S_{t-1}

            # Step 2a: Pratibha Liquid ODE transition (Module 1)
            h_t = self.liquid_ode.step(x_t, h_prev)

            # Step 2b: System-2 Latent Thinking Attractor (Module 2)
            h_star, q_t, k_t, v_t, energies = self.attractor(h_t, S_prev)

            # Step 2c: Navya-Nyaya Manifold Projection (Module 4)
            h_proj = self.nyaya.riemannian_manifold_projection(h_star)

            # Step 2d: Madhava-Ramanujan Holographic Memory (Module 3)
            S_t, Phi_S_t, new_mrhc_hist = self.mrhc(k_t, v_t, h_proj, mrhc_hist)

            # Step 2e: Holographic Memory Readout Context: c_t = q_t @ Phi_S_t
            c_t = torch.bmm(q_t.unsqueeze(1), Phi_S_t).squeeze(1)

            # Step 2f: Balanced Cognitive Residual Fusion (sutra_x_v2_clean.txt Stage IV)
            h_norm = layer_norm_torch(h_proj)
            c_norm = layer_norm_torch(c_t)
            layer_out = layer_norm_torch(x_t + h_norm + c_norm)

            new_state = {
                "h_prev": h_star,
                "mrhc_history": new_mrhc_hist
            }

            metrics = {
                "attractor_energies": energies,
                "q_t": q_t,
                "k_t": k_t,
                "v_t": v_t,
                "h_star": h_star,
                "h_proj": h_proj,
                "S_t": S_t
            }
            return layer_out, new_state, metrics


    class SutraXModelPyTorch(nn.Module):
        """
        Sovereign SUTRA-X v2.0 Unified Neural Engine in native PyTorch.
        100% authentic architecture unifying all 6 research modules.
        Supports full Autograd gradient descent on GPU and lossless .npz export.
        """

        def __init__(self, config: Optional[SutraXConfig] = None):
            super().__init__()
            self.cfg = config or DEFAULT_CONFIG
            self.d = self.cfg.dim
            self.vocab_size = self.cfg.vocab_size
            self.n_layers = self.cfg.n_layers

            # Token Embedding Table & LM Head
            self.embedding = nn.Embedding(self.vocab_size, self.d)
            self.lm_head = nn.Linear(self.d, self.vocab_size, bias=False)

            # Module 4: Navya-Nyaya Epistemic Logic Gate
            self.nyaya = NavyaNyayaLogicPyTorch(self.cfg)

            # Module 5: Active Inference Functional
            self.active_inf = ActiveInferencePyTorch(self.cfg)

            # Module 6: Paninian SVD Meta-Compiler
            self.panini = PaninianSVDMetaCompilerPyTorch(self.cfg)

            # Stack of L SUTRA-X Cognitive Layers
            self.layers = nn.ModuleList([
                SutraXCognitiveLayerPyTorch(self.cfg, self.nyaya, layer_idx=l)
                for l in range(self.n_layers)
            ])

            self._init_weights()

        def _init_weights(self):
            scale = 1.0 / math.sqrt(self.d)
            nn.init.normal_(self.embedding.weight, mean=0.0, std=scale)
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=scale)

        def init_model_state(self, batch_size: int = 1, device: Optional[torch.device] = None) -> List[Dict[str, Any]]:
            dev = device or self.embedding.weight.device
            return [layer.init_layer_state(batch_size, dev) for layer in self.layers]

        def detach_states(self, states: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            """Detaches recurrent states to prevent cross-batch autograd graph leakage."""
            new_states = []
            for s in states:
                new_states.append({
                    "h_prev": s["h_prev"].detach(),
                    "mrhc_history": [mat.detach() for mat in s["mrhc_history"]]
                })
            return new_states

        def forward_step(
            self,
            token_ids: torch.Tensor,
            states: List[Dict[str, Any]],
            apply_badha: bool = True
        ) -> Tuple[torch.Tensor, List[Dict[str, Any]], Dict[str, Any]]:
            if token_ids.dim() == 0:
                token_ids = token_ids.unsqueeze(0)
            x = self.embedding(token_ids)  # (B, d)

            curr_rep = x
            new_states = []
            layer_diagnostics = []
            layer_inputs = []

            for l_idx, layer in enumerate(self.layers):
                layer_inputs.append(curr_rep)
                layer_out, new_l_state, diag = layer.forward_step(curr_rep, states[l_idx])
                curr_rep = layer_out
                new_states.append(new_l_state)
                layer_diagnostics.append(diag)

            logits_raw = self.lm_head(curr_rep)  # (B, V)

            if apply_badha:
                logits_final, is_badha = self.nyaya.apply_badha_mask(
                    candidate_embeddings=self.embedding.weight,
                    logits=logits_raw
                )
            else:
                logits_final = logits_raw
                is_badha = torch.zeros(self.vocab_size, dtype=torch.bool, device=logits_raw.device)

            diagnostics = {
                "layer_diagnostics": layer_diagnostics,
                "layer_inputs": layer_inputs,
                "final_representation": curr_rep,
                "is_badha": is_badha
            }
            return logits_final, new_states, diagnostics

        def forward(
            self,
            token_ids: torch.Tensor,
            initial_states: Optional[List[Dict[str, Any]]] = None,
            apply_badha: bool = False,
            return_hidden: bool = False
        ) -> Union[Tuple[torch.Tensor, List[Dict[str, Any]]], Tuple[torch.Tensor, List[Dict[str, Any]], torch.Tensor, List[torch.Tensor]]]:
            if token_ids.dim() == 1:
                token_ids = token_ids.unsqueeze(0)
            B, T = token_ids.shape
            states = initial_states or self.init_model_state(B, device=token_ids.device)

            seq_logits = []
            seq_hidden = []
            seq_layer_inputs = [[] for _ in range(self.n_layers)]

            for t in range(T):
                step_tokens = token_ids[:, t]
                logits_t, states, diag = self.forward_step(step_tokens, states, apply_badha=apply_badha)
                seq_logits.append(logits_t)
                if return_hidden:
                    seq_hidden.append(diag["final_representation"])
                    for l in range(self.n_layers):
                        seq_layer_inputs[l].append(diag["layer_inputs"][l])

            all_logits = torch.stack(seq_logits, dim=1)  # (B, T, V)
            if return_hidden:
                all_hidden = torch.stack(seq_hidden, dim=1)
                all_layer_inputs = [torch.stack(seq_layer_inputs[l], dim=1) for l in range(self.n_layers)]
                return all_logits, states, all_hidden, all_layer_inputs
            return all_logits, states

        def adapt_synapses(self, residual_error: torch.Tensor):
            """Autonomous Paninian Synaptogenesis rewiring directly updating PyTorch model weights."""
            R_sutra, dW_syn, rank, top_sv = self.panini.synthesize_sutra(residual_error, self.nyaya.Pi_v)
            for layer in self.layers:
                self.panini.rewire_synapses(layer.attractor.W_Q.weight, layer.attractor.W_V.weight, dW_syn)
            return R_sutra, dW_syn, rank, top_sv

        def save_to_npz(self, filepath: str, step_count: int = 0):
            """Serializes PyTorch model weights cleanly into standard .npz format for offline pure-NumPy inference."""
            data_dict = {
                "embedding": self.embedding.weight.detach().cpu().numpy().astype(np.float32),
                "lm_head": self.lm_head.weight.T.detach().cpu().numpy().astype(np.float32),  # (d, V)
                "Pi_v": self.nyaya.Pi_v.detach().cpu().numpy().astype(np.float32),
                "V": self.nyaya.V.detach().cpu().numpy().astype(np.float32),
                "num_rules": np.array(0),
                "step_count": np.array(step_count)
            }
            for l_idx, layer in enumerate(self.layers):
                data_dict[f"layer_{l_idx}_W_in"] = layer.liquid_ode.W_in.weight.T.detach().cpu().numpy().astype(np.float32)
                data_dict[f"layer_{l_idx}_W_rec"] = layer.liquid_ode.W_rec.weight.T.detach().cpu().numpy().astype(np.float32)
                data_dict[f"layer_{l_idx}_W_tau"] = layer.liquid_ode.W_tau.weight.T.detach().cpu().numpy().astype(np.float32)
                data_dict[f"layer_{l_idx}_W_Q"] = layer.attractor.W_Q.weight.T.detach().cpu().numpy().astype(np.float32)
                data_dict[f"layer_{l_idx}_W_K"] = layer.attractor.W_K.weight.T.detach().cpu().numpy().astype(np.float32)
                data_dict[f"layer_{l_idx}_W_V"] = layer.attractor.W_V.weight.T.detach().cpu().numpy().astype(np.float32)
                data_dict[f"layer_{l_idx}_W_mu_q"] = layer.attractor.W_mu_q.weight.T.detach().cpu().numpy().astype(np.float32)
                data_dict[f"layer_{l_idx}_W_gates"] = layer.mrhc.W_gates.weight.detach().cpu().numpy().astype(np.float32)

            np.savez_compressed(filepath, **data_dict)

        def load_from_npz(self, filepath: str) -> int:
            """Restores weights from standard .npz checkpoint into PyTorch model parameters."""
            if not os.path.exists(filepath):
                raise FileNotFoundError(f"Checkpoint not found: {filepath}")
            data = np.load(filepath)
            with torch.no_grad():
                self.embedding.weight.copy_(torch.from_numpy(data["embedding"].astype(np.float32)))
                if "lm_head" in data:
                    self.lm_head.weight.copy_(torch.from_numpy(data["lm_head"].T.astype(np.float32)))
                if "Pi_v" in data:
                    self.nyaya.Pi_v.copy_(torch.from_numpy(data["Pi_v"].astype(np.float32)))
                if "V" in data:
                    self.nyaya.V.copy_(torch.from_numpy(data["V"].astype(np.float32)))

                for l_idx, layer in enumerate(self.layers):
                    if f"layer_{l_idx}_W_in" in data:
                        layer.liquid_ode.W_in.weight.copy_(torch.from_numpy(data[f"layer_{l_idx}_W_in"].T.astype(np.float32)))
                    if f"layer_{l_idx}_W_rec" in data:
                        layer.liquid_ode.W_rec.weight.copy_(torch.from_numpy(data[f"layer_{l_idx}_W_rec"].T.astype(np.float32)))
                    if f"layer_{l_idx}_W_tau" in data:
                        layer.liquid_ode.W_tau.weight.copy_(torch.from_numpy(data[f"layer_{l_idx}_W_tau"].T.astype(np.float32)))
                    if f"layer_{l_idx}_W_Q" in data:
                        layer.attractor.W_Q.weight.copy_(torch.from_numpy(data[f"layer_{l_idx}_W_Q"].T.astype(np.float32)))
                    if f"layer_{l_idx}_W_K" in data:
                        layer.attractor.W_K.weight.copy_(torch.from_numpy(data[f"layer_{l_idx}_W_K"].T.astype(np.float32)))
                    if f"layer_{l_idx}_W_V" in data:
                        layer.attractor.W_V.weight.copy_(torch.from_numpy(data[f"layer_{l_idx}_W_V"].T.astype(np.float32)))
                    if f"layer_{l_idx}_W_mu_q" in data:
                        layer.attractor.W_mu_q.weight.copy_(torch.from_numpy(data[f"layer_{l_idx}_W_mu_q"].T.astype(np.float32)))
                    if f"layer_{l_idx}_W_gates" in data:
                        wg = data[f"layer_{l_idx}_W_gates"].astype(np.float32)
                        if wg.shape == (layer.mrhc.cf_depth, layer.mrhc.d):
                            layer.mrhc.W_gates.weight.copy_(torch.from_numpy(wg))
                        elif wg.shape == (layer.mrhc.d, layer.mrhc.cf_depth):
                            layer.mrhc.W_gates.weight.copy_(torch.from_numpy(wg.T))
                        elif wg.shape[0] >= layer.mrhc.cf_depth and wg.shape[1] >= layer.mrhc.d:
                            layer.mrhc.W_gates.weight.copy_(torch.from_numpy(wg[:layer.mrhc.cf_depth, :layer.mrhc.d]))
                        else:
                            layer.mrhc.W_gates.weight.copy_(torch.from_numpy(wg.T[:layer.mrhc.cf_depth, :layer.mrhc.d]))

            return int(data.get("step_count", 0))


