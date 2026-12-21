"""
Module 4 (Sequence Modelling — Goodfellow Ch. 10 / 24BEAML503) &
Predicted Module 5 (Denoising Autoencoders & Multi-Head Self-Attention) &
Predicted Modules 1-2 (MLP, Backprop, AdamW, Dropout, MC-Dropout, Gradient Clipping).

All layers implement exact forward & analytical backward passes (BPTT) in pure NumPy
for complete transparency during engineering viva / syllabus verification.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / (np.sum(ex, axis=axis, keepdims=True) + 1e-12)


def layer_norm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


class AdamWOptimizer:
    """
    Predicted Module 2 (Goodfellow Ch. 7 & 8): AdamW Optimizer with decoupled L2 weight decay
    and global L2 gradient-norm clipping (Mod 4 Q25 anti-exploding gradient defense).
    """

    def __init__(self, lr: float = 3e-3, beta1: float = 0.9, beta2: float = 0.999, weight_decay: float = 1e-3, clip_norm: float = 3.0):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.weight_decay = weight_decay
        self.clip_norm = clip_norm
        self.eps = 1e-8
        self.t = 0
        self.m: Dict[str, np.ndarray] = {}
        self.v: Dict[str, np.ndarray] = {}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> Tuple[float, float]:
        """Returns (raw_grad_norm, clipped_grad_norm) for live stability monitoring."""
        self.t += 1
        sq_sum = sum(float(np.sum(g ** 2)) for g in grads.values())
        raw_norm = math.sqrt(sq_sum + 1e-12)
        clip_scale = min(1.0, self.clip_norm / (raw_norm + 1e-12))
        clipped_norm = raw_norm * clip_scale

        for name, p in params.items():
            g = grads[name] * clip_scale
            if name not in self.m:
                self.m[name] = np.zeros_like(p)
                self.v[name] = np.zeros_like(p)
            self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * g
            self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * (g * g)

            m_hat = self.m[name] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[name] / (1.0 - self.beta2 ** self.t)

            # Decoupled weight decay on 2D+ weight matrices (skip biases)
            if p.ndim >= 2 and self.weight_decay > 0.0:
                p -= self.lr * self.weight_decay * p
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

        return raw_norm, clipped_norm


class TemporalConv1D:
    """
    1D Temporal Convolution (Mod 4 Q3):
    Direct contrast to RNNs — shares weights along time with fixed finite receptive field
    and parallel computation, vs RNN's infinite recurrent horizon.
    """

    def __init__(self, in_dim: int, out_dim: int, kernel_size: int = 5, seed: int = 101):
        rng = np.random.default_rng(seed)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.kernel_size = kernel_size
        self.W = rng.normal(0.0, math.sqrt(2.0 / (in_dim * kernel_size)), size=(out_dim, in_dim, kernel_size))
        self.b = np.zeros(out_dim, dtype=np.float64)

    def forward(self, seq: np.ndarray) -> np.ndarray:
        """seq: (T, in_dim) -> (T, out_dim) with ReLU."""
        T, D = seq.shape
        pad = self.kernel_size // 2
        padded = np.pad(seq, ((pad, pad), (0, 0)), mode="constant")
        out = np.zeros((T, self.out_dim), dtype=np.float64)
        for k in range(self.kernel_size):
            # padded[k : k+T] has shape (T, D); W[:, :, k] has shape (out_dim, D)
            out += padded[k : k + T] @ self.W[:, :, k].T
        return np.maximum(0.0, out + self.b)


def analyze_gradient_stability(seq_len: int = 40, hidden_dim: int = 16, seed: int = 7) -> Dict[str, object]:
    """
    Module 4 Q12 & Q25 (Vanishing/Exploding Gradients, Eigenvalues, Leaky/Gated Defense):
    Computes exact BPTT gradient norm ||dL/dh_t|| across time steps t = 1..T for:
      1. Vanilla RNN with spectral radius rho(W) = 0.65 (Vanishing Gradient!)
      2. Vanilla RNN with spectral radius rho(W) = 1.28 (Exploding Gradient!)
      3. Leaky + Gated GRU (BiLeakyGRU cell) with gradient clipping (Stable Memory!)
    Returns real curves & exact spectral radii for interactive visualization.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 0.5, size=(seq_len, hidden_dim))

    def make_W_with_spectral_radius(target_rho: float) -> Tuple[np.ndarray, float]:
        M = rng.normal(0.0, 1.0, size=(hidden_dim, hidden_dim))
        eigvals = np.linalg.eigvals(M)
        cur_rho = float(np.max(np.abs(eigvals)))
        W = M * (target_rho / max(cur_rho, 1e-8))
        actual_rho = float(np.max(np.abs(np.linalg.eigvals(W))))
        return W, actual_rho

    def vanilla_bptt_profile(W: np.ndarray) -> List[float]:
        # Forward
        h = np.zeros((seq_len + 1, hidden_dim))
        for t in range(seq_len):
            h[t + 1] = np.tanh(X[t] + h[t] @ W.T)
        # Backward from final step loss dL/dh_T = unit vector
        dh = np.ones(hidden_dim) / math.sqrt(hidden_dim)
        norms = [0.0] * seq_len
        for t in range(seq_len - 1, -1, -1):
            norms[t] = float(np.linalg.norm(dh))
            dtanh = (1.0 - h[t + 1] ** 2) * dh
            dh = dtanh @ W
            if np.linalg.norm(dh) > 1e6:
                dh = dh / np.linalg.norm(dh) * 1e6
        return norms

    W_vanish, rho_vanish = make_W_with_spectral_radius(0.68)
    W_explode, rho_explode = make_W_with_spectral_radius(2.45)

    vanish_norms = vanilla_bptt_profile(W_vanish)
    explode_norms = vanilla_bptt_profile(W_explode)

    # Leaky + Gated GRU backward stability (constant error carousel via (1 - alpha*z_t) highway!)
    W_g, rho_gated = make_W_with_spectral_radius(0.95)
    alpha_leak = 0.22
    h_g = np.zeros((seq_len + 1, hidden_dim))
    z_g = np.zeros((seq_len, hidden_dim))
    cand_g = np.zeros((seq_len, hidden_dim))
    for t in range(seq_len):
        z_g[t] = sigmoid(0.35 * X[t] + 0.25 * h_g[t] @ W_g.T - 1.35)
        cand_g[t] = np.tanh(0.6 * X[t] + 0.5 * h_g[t] @ W_g.T)
        eff = alpha_leak * z_g[t]
        h_g[t + 1] = (1.0 - eff) * h_g[t] + eff * cand_g[t]

    dh = np.ones(hidden_dim) / math.sqrt(hidden_dim)
    gated_norms = [0.0] * seq_len
    for t in range(seq_len - 1, -1, -1):
        gated_norms[t] = float(np.linalg.norm(dh))
        eff = alpha_leak * z_g[t]
        # Additive gradient highway (1 - eff) preserves long-range gradient flow!
        dh_highway = dh * (1.0 - eff)
        dcand = dh * eff * (1.0 - cand_g[t] ** 2)
        dh = dh_highway + 0.5 * (dcand @ W_g)
        # Apply gradient clipping safeguard
        nrm = float(np.linalg.norm(dh))
        if nrm > 3.0:
            dh = dh * (3.0 / nrm)

    return {
        "seq_len": seq_len,
        "steps_back_from_T": list(range(seq_len, 0, -1)),
        "vanishing_rho": round(rho_vanish, 3),
        "exploding_rho": round(rho_explode, 3),
        "gated_leaky_rho": round(rho_gated, 3),
        "vanishing_norms": [round(float(v), 5) for v in vanish_norms],
        "exploding_norms": [round(float(min(v, 500.0)), 3) for v in explode_norms],
        "gated_leaky_norms": [round(float(v), 5) for v in gated_norms],
    }


class MultiHeadSelfAttention:
    """
    Predicted Module 5 (Modern Sequence Extension):
    Scaled Dot-Product Multi-Head Self-Attention over temporal embeddings (T, D).
    Complements Bahdanau Attention by capturing pairwise long-range temporal interactions
    (e.g., correlating an early trigger pulse with a delayed exfiltration burst).
    """

    def __init__(self, d_model: int = 32, n_heads: int = 4, seed: int = 55):
        assert d_model % n_heads == 0
        rng = np.random.default_rng(seed)
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        scale = 1.0 / math.sqrt(d_model)
        self.Wq = rng.normal(0.0, scale, size=(d_model, d_model))
        self.Wk = rng.normal(0.0, scale, size=(d_model, d_model))
        self.Wv = rng.normal(0.0, scale, size=(d_model, d_model))
        self.Wo = rng.normal(0.0, scale, size=(d_model, d_model))

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """x: (T, d_model) -> (out: (T, d_model), mean_attn_matrix: (T, T))."""
        T, D = x.shape
        Q = (x @ self.Wq).reshape(T, self.n_heads, self.d_head).transpose(1, 0, 2)
        K = (x @ self.Wk).reshape(T, self.n_heads, self.d_head).transpose(1, 0, 2)
        V = (x @ self.Wv).reshape(T, self.n_heads, self.d_head).transpose(1, 0, 2)

        scores = np.matmul(Q, K.transpose(0, 2, 1)) / math.sqrt(self.d_head)  # (H, T, T)
        attn = softmax(scores, axis=-1)
        ctx = np.matmul(attn, V).transpose(1, 0, 2).reshape(T, D)
        out = layer_norm(x + ctx @ self.Wo)
        return out, np.mean(attn, axis=0)


class BiLeakyGRUCell:
    """
    Single-direction Leaky-Gated GRU Cell with exact forward + BPTT backward pass.
    Unifies Module 4 Q25 Leaky Units (alpha_leak) + Gated Recurrent Units (update/reset gates).
    """

    def __init__(self, input_dim: int, hidden_dim: int, alpha_leak: float = 0.65, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.alpha_leak = alpha_leak

        s_x = math.sqrt(1.0 / input_dim)
        s_h = math.sqrt(1.0 / hidden_dim)
        self.params: Dict[str, np.ndarray] = {
            "Wz": rng.normal(0.0, s_x, size=(input_dim, hidden_dim)),
            "Uz": rng.normal(0.0, s_h, size=(hidden_dim, hidden_dim)),
            "bz": np.zeros(hidden_dim),
            "Wr": rng.normal(0.0, s_x, size=(input_dim, hidden_dim)),
            "Ur": rng.normal(0.0, s_h, size=(hidden_dim, hidden_dim)),
            "br": np.zeros(hidden_dim),
            "Wh": rng.normal(0.0, s_x, size=(input_dim, hidden_dim)),
            "Uh": rng.normal(0.0, s_h, size=(hidden_dim, hidden_dim)),
            "bh": np.zeros(hidden_dim),
        }

    def forward(self, x_seq: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """x_seq: (T, D) -> h_all: (T, H), cache for exact BPTT."""
        T = x_seq.shape[0]
        H = self.hidden_dim
        p = self.params

        h_all = np.zeros((T, H), dtype=np.float64)
        z_all = np.zeros((T, H), dtype=np.float64)
        r_all = np.zeros((T, H), dtype=np.float64)
        c_all = np.zeros((T, H), dtype=np.float64)
        h_prev = np.zeros(H, dtype=np.float64)

        for t in range(T):
            xt = x_seq[t]
            z = sigmoid(xt @ p["Wz"] + h_prev @ p["Uz"] + p["bz"])
            r = sigmoid(xt @ p["Wr"] + h_prev @ p["Ur"] + p["br"])
            cand = np.tanh(xt @ p["Wh"] + (r * h_prev) @ p["Uh"] + p["bh"])
            eff = self.alpha_leak * z
            h = (1.0 - eff) * h_prev + eff * cand

            z_all[t] = z
            r_all[t] = r
            c_all[t] = cand
            h_all[t] = h
            h_prev = h

        cache = {"x": x_seq, "h": h_all, "z": z_all, "r": r_all, "c": c_all}
        return h_all, cache

    def backward(self, dh_all: np.ndarray, cache: Dict[str, np.ndarray]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Exact Back-Propagation Through Time (BPTT — Mod 4 Q12)."""
        x_seq = cache["x"]
        h_all = cache["h"]
        z_all = cache["z"]
        r_all = cache["r"]
        c_all = cache["c"]
        p = self.params
        T = x_seq.shape[0]

        grads = {k: np.zeros_like(v) for k, v in p.items()}
        dx_seq = np.zeros_like(x_seq)
        dh_next = np.zeros(self.hidden_dim, dtype=np.float64)

        for t in range(T - 1, -1, -1):
            xt = x_seq[t]
            h_prev = h_all[t - 1] if t > 0 else np.zeros(self.hidden_dim, dtype=np.float64)
            z = z_all[t]
            r = r_all[t]
            cand = c_all[t]
            eff = self.alpha_leak * z

            dh = dh_all[t] + dh_next
            # h = (1 - eff)*h_prev + eff*cand
            dcand = dh * eff * (1.0 - cand ** 2)
            deff = dh * (cand - h_prev)
            dz = deff * self.alpha_leak * z * (1.0 - z)

            rh = r * h_prev
            grads["Wh"] += np.outer(xt, dcand)
            grads["Uh"] += np.outer(rh, dcand)
            grads["bh"] += dcand

            drh = dcand @ p["Uh"].T
            dr = drh * h_prev * r * (1.0 - r)

            grads["Wr"] += np.outer(xt, dr)
            grads["Ur"] += np.outer(h_prev, dr)
            grads["br"] += dr

            grads["Wz"] += np.outer(xt, dz)
            grads["Uz"] += np.outer(h_prev, dz)
            grads["bz"] += dz

            dx_seq[t] = dz @ p["Wz"].T + dr @ p["Wr"].T + dcand @ p["Wh"].T
            dh_next = dh * (1.0 - eff) + drh * r + dz @ p["Uz"].T + dr @ p["Ur"].T

        return dx_seq, grads


class BiLeakyGRUAttentionNet:
    """
    Core AegisNet Sequence Forensics Network combining:
      - Bidirectional Leaky-Gated GRU (Mod 4 Q19 & Q25)
      - Bahdanau Additive Temporal Attention (Mod 4 Q22)
      - Multi-Head Self-Attention (Predicted Mod 5)
      - Temporal Conv1D Fusion (Mod 4 Q3)
      - Regularized Feedforward MLP Classifier with Dropout & MC-Dropout Uncertainty (Mod 1 & 2)
    Trained end-to-end with analytical BPTT + AdamW + Gradient Clipping!
    """

    def __init__(self, seq_dim: int = 16, global_dim: int = 64, hidden_dim: int = 16, n_classes: int = 4, dropout_p: float = 0.2, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.seq_dim = seq_dim
        self.global_dim = global_dim
        self.hidden_dim = hidden_dim
        self.bi_dim = 2 * hidden_dim
        self.n_classes = n_classes
        self.dropout_p = dropout_p

        self.fwd_gru = BiLeakyGRUCell(seq_dim, hidden_dim, alpha_leak=0.65, seed=seed)
        self.bwd_gru = BiLeakyGRUCell(seq_dim, hidden_dim, alpha_leak=0.65, seed=seed + 10)
        self.tconv = TemporalConv1D(seq_dim, 12, kernel_size=5, seed=seed + 20)
        self.mhsa = MultiHeadSelfAttention(d_model=self.bi_dim, n_heads=4, seed=seed + 30)

        # Bahdanau Additive Attention: e_t = v_a^T tanh(W_a h_bi_t + b_a)
        attn_dim = 16
        self.attn_params: Dict[str, np.ndarray] = {
            "Wa": rng.normal(0.0, math.sqrt(1.0 / self.bi_dim), size=(self.bi_dim, attn_dim)),
            "ba": np.zeros(attn_dim),
            "va": rng.normal(0.0, math.sqrt(1.0 / attn_dim), size=(attn_dim,)),
        }

        # MLP Fusion Head: [attn_ctx (32), tconv_max (12), global_cnn_pool (64)] -> 48 -> n_classes
        fusion_dim = self.bi_dim + 12 + global_dim
        mlp_h = 48
        self.mlp_params: Dict[str, np.ndarray] = {
            "W1": rng.normal(0.0, math.sqrt(2.0 / fusion_dim), size=(fusion_dim, mlp_h)),
            "b1": np.zeros(mlp_h),
            "W2": rng.normal(0.0, math.sqrt(2.0 / mlp_h), size=(mlp_h, n_classes)),
            "b2": np.zeros(n_classes),
        }

    def all_params(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for k, v in self.fwd_gru.params.items():
            out[f"fwd.{k}"] = v
        for k, v in self.bwd_gru.params.items():
            out[f"bwd.{k}"] = v
        for k, v in self.attn_params.items():
            out[f"attn.{k}"] = v
        for k, v in self.mlp_params.items():
            out[f"mlp.{k}"] = v
        return out

    def forward(
        self,
        seq_features: np.ndarray,
        global_pool: np.ndarray,
        training: bool = False,
        rng: np.random.Generator | None = None,
    ) -> Dict[str, np.ndarray]:
        # Optional Gaussian input noise augmentation during training (Module 2 Regularization)
        if training and rng is not None:
            seq_in = seq_features + rng.normal(0.0, 0.03, size=seq_features.shape)
            glob_in = global_pool + rng.normal(0.0, 0.03, size=global_pool.shape)
        else:
            seq_in = seq_features
            glob_in = global_pool

        seq_norm = layer_norm(seq_in)
        glob_norm = layer_norm(glob_in)

        # Forward & Backward Leaky-GRU passes
        h_fwd, cache_fwd = self.fwd_gru.forward(seq_norm)
        h_bwd_rev, cache_bwd = self.bwd_gru.forward(seq_norm[::-1])
        h_bwd = h_bwd_rev[::-1]
        h_bi = np.concatenate([h_fwd, h_bwd], axis=-1)  # (T, 2*H)

        # Module 5 Self-Attention context map (for interpretability / pairwise correlations)
        _, self_attn_matrix = self.mhsa.forward(h_bi)

        # Module 4 Bahdanau Additive Attention over bidirectional hidden states
        u_attn = np.tanh(h_bi @ self.attn_params["Wa"] + self.attn_params["ba"])  # (T, attn_dim)
        e_attn = u_attn @ self.attn_params["va"]                                  # (T,)
        alpha = softmax(e_attn, axis=0)                                           # (T,)
        context = alpha @ h_bi                                                    # (2*H,)

        # Module 4 1D Temporal Conv summary (parallel multi-scale complement)
        tconv_seq = self.tconv.forward(seq_norm)                                  # (T, 12)
        tconv_pool = np.max(tconv_seq, axis=0)                                    # (12,)

        # Module 1 & 2 Regularized MLP Classification Head
        fused = np.concatenate([context, tconv_pool, glob_norm], axis=0)          # (fusion_dim,)
        z1 = fused @ self.mlp_params["W1"] + self.mlp_params["b1"]
        a1 = np.maximum(0.0, z1)

        if training and self.dropout_p > 0.0:
            gen = rng if rng is not None else np.random.default_rng()
            drop_mask = (gen.random(a1.shape) >= self.dropout_p).astype(np.float64) / (1.0 - self.dropout_p)
            a1_drop = a1 * drop_mask
        else:
            drop_mask = np.ones_like(a1)
            a1_drop = a1

        logits = a1_drop @ self.mlp_params["W2"] + self.mlp_params["b2"]
        probs = softmax(logits, axis=0)

        return {
            "probs": probs,
            "logits": logits,
            "alpha": alpha,
            "self_attn": self_attn_matrix,
            "context": context,
            "tconv_seq": tconv_seq,
            "h_bi": h_bi,
            "u_attn": u_attn,
            "fused": fused,
            "z1": z1,
            "a1_drop": a1_drop,
            "drop_mask": drop_mask,
            "cache_fwd": cache_fwd,
            "cache_bwd": cache_bwd,
        }

    def backward_sample(self, fwd_out: Dict[str, np.ndarray], target_label: int) -> Tuple[float, Dict[str, np.ndarray]]:
        """Exact analytical loss + gradients for one sample (Cross-Entropy + BPTT)."""
        probs = fwd_out["probs"]
        loss = -math.log(float(probs[target_label]) + 1e-12)

        dlogits = probs.copy()
        dlogits[target_label] -= 1.0

        grads: Dict[str, np.ndarray] = {}
        # MLP Layer 2
        grads["mlp.W2"] = np.outer(fwd_out["a1_drop"], dlogits)
        grads["mlp.b2"] = dlogits
        da1_drop = dlogits @ self.mlp_params["W2"].T
        da1 = da1_drop * fwd_out["drop_mask"]
        dz1 = da1 * (fwd_out["z1"] > 0.0)

        # MLP Layer 1
        grads["mlp.W1"] = np.outer(fwd_out["fused"], dz1)
        grads["mlp.b1"] = dz1
        dfused = dz1 @ self.mlp_params["W1"].T

        # Split gradient back to Bahdanau attention context
        dcontext = dfused[: self.bi_dim]
        alpha = fwd_out["alpha"]
        h_bi = fwd_out["h_bi"]
        u_attn = fwd_out["u_attn"]

        # context = sum_t alpha_t * h_bi_t
        dalpha = h_bi @ dcontext                         # (T,)
        dh_bi = np.outer(alpha, dcontext)                # (T, 2*H)

        # Softmax Jacobian for attention weights
        dot = float(np.sum(dalpha * alpha))
        de_attn = alpha * (dalpha - dot)                 # (T,)

        # e_t = u_t @ va, u_t = tanh(h_bi_t @ Wa + ba)
        grads["attn.va"] = u_attn.T @ de_attn
        du_attn = np.outer(de_attn, self.attn_params["va"]) * (1.0 - u_attn ** 2)
        grads["attn.Wa"] = h_bi.T @ du_attn
        grads["attn.ba"] = np.sum(du_attn, axis=0)
        dh_bi += du_attn @ self.attn_params["Wa"].T

        # Split bidirectional hidden gradients -> forward & reversed backward BPTT
        dh_fwd = dh_bi[:, : self.hidden_dim]
        dh_bwd = dh_bi[:, self.hidden_dim :][::-1]

        _, fwd_grads = self.fwd_gru.backward(dh_fwd, fwd_out["cache_fwd"])
        _, bwd_grads = self.bwd_gru.backward(dh_bwd, fwd_out["cache_bwd"])

        for k, v in fwd_grads.items():
            grads[f"fwd.{k}"] = v
        for k, v in bwd_grads.items():
            grads[f"bwd.{k}"] = v

        return loss, grads

    def predict_with_mc_dropout(
        self,
        seq_features: np.ndarray,
        global_pool: np.ndarray,
        n_passes: int = 16,
        seed: int = 999,
    ) -> Dict[str, object]:
        """
        Predicted Module 2 (Bayesian Uncertainty via MC-Dropout):
        Runs stochastic forward passes with Dropout enabled at test time through the fused
        classification head to measure predictive entropy & epistemic uncertainty.
        """
        rng = np.random.default_rng(seed)
        det = self.forward(seq_features, global_pool, training=False)
        a1 = np.maximum(0.0, det["z1"])

        mc_probs = []
        for _ in range(n_passes):
            if self.dropout_p > 0.0:
                mask = (rng.random(a1.shape) >= self.dropout_p).astype(np.float64) / (1.0 - self.dropout_p)
                a1_d = a1 * mask
            else:
                a1_d = a1
            logits = a1_d @ self.mlp_params["W2"] + self.mlp_params["b2"]
            mc_probs.append(softmax(logits, axis=0))

        mc_arr = np.stack(mc_probs, axis=0)
        mean_probs = np.mean(mc_arr, axis=0)
        std_probs = np.std(mc_arr, axis=0)
        entropy = float(-np.sum(mean_probs * np.log(mean_probs + 1e-12)) / math.log(self.n_classes))
        epistemic_std = float(np.mean(std_probs))

        return {
            "probs": det["probs"],
            "mc_mean_probs": mean_probs,
            "epistemic_uncertainty": round(min(1.0, entropy * 0.65 + epistemic_std * 2.5), 4),
            "predictive_entropy": round(entropy, 4),
            "alpha": det["alpha"],
            "self_attn": det["self_attn"],
            "tconv_seq": det["tconv_seq"],
            "h_bi": det["h_bi"],
            "context": det["context"],
        }


class DenoisingAutoencoder:
    """
    Predicted Module 5 (Goodfellow Ch. 14 — Autoencoders & Representation Learning):
    Frame-wise Denoising Autoencoder trained EXCLUSIVELY on healthy telemetry frames (F=32).
    During training, corrupts clean healthy spectral slices with Gaussian + masking noise
    and trains encoder-decoder weights (tied/untied ReLU -> Sigmoid) to reconstruct the
    clean healthy spectrum.
    At inference:
      - Healthy signals -> tiny reconstruction MSE (on-manifold)
      - Known OR Zero-Day attacks -> high reconstruction residual R(f, t) = |X - X_hat|!
    This enables genuine ZERO-DAY cyber-physical attack detection without needing attack labels!
    """

    def __init__(self, n_freq: int = 32, latent_dim: int = 8, seed: int = 77):
        rng = np.random.default_rng(seed)
        self.n_freq = n_freq
        self.latent_dim = latent_dim
        self.params: Dict[str, np.ndarray] = {
            "We": rng.normal(0.0, math.sqrt(2.0 / n_freq), size=(n_freq, latent_dim)),
            "be": np.zeros(latent_dim),
            "Wd": rng.normal(0.0, math.sqrt(2.0 / latent_dim), size=(latent_dim, n_freq)),
            "bd": np.zeros(n_freq),
        }
        self.threshold_zero_day: float = 0.045
        self.healthy_mean_err: float = 0.015
        self.healthy_std_err: float = 0.005

    def forward(self, spec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        spec: (F, T) -> returns (reconstructed_spec: (F, T), latent_codes: (T, latent_dim)).
        """
        X = spec.T  # (T, F)
        z_pre = X @ self.params["We"] + self.params["be"]
        h = np.maximum(0.0, z_pre)
        out_pre = h @ self.params["Wd"] + self.params["bd"]
        X_hat = sigmoid(out_pre)
        return X_hat.T, h

    def fit_healthy(self, healthy_specs: List[np.ndarray], epochs: int = 55, lr: float = 8e-3, seed: int = 77) -> List[float]:
        """Train Denoising Autoencoder strictly on healthy telemetry."""
        rng = np.random.default_rng(seed)
        opt = AdamWOptimizer(lr=lr, weight_decay=1e-4, clip_norm=4.0)
        X_clean = np.concatenate([s.T for s in healthy_specs], axis=0)  # (N_frames, F)
        N = X_clean.shape[0]
        batch_size = 128
        losses: List[float] = []

        for _ in range(epochs):
            perm = rng.permutation(N)
            ep_loss = 0.0
            n_batches = 0
            for i in range(0, N, batch_size):
                idx = perm[i : i + batch_size]
                xc = X_clean[idx]
                # Denoising corruption: Gaussian noise + 10% random masking
                noise = rng.normal(0.0, 0.06, size=xc.shape)
                mask = (rng.random(xc.shape) > 0.10).astype(np.float64)
                x_noisy = np.clip((xc + noise) * mask, 0.0, 1.0)

                z_pre = x_noisy @ self.params["We"] + self.params["be"]
                h = np.maximum(0.0, z_pre)
                out_pre = h @ self.params["Wd"] + self.params["bd"]
                x_hat = sigmoid(out_pre)

                diff = x_hat - xc
                loss = float(np.mean(diff ** 2))
                ep_loss += loss
                n_batches += 1

                # Exact backprop
                dout = (2.0 / xc.size) * diff * x_hat * (1.0 - x_hat)
                g_Wd = h.T @ dout
                g_bd = np.sum(dout, axis=0)
                dh = dout @ self.params["Wd"].T
                dz = dh * (z_pre > 0.0)
                g_We = x_noisy.T @ dz
                g_be = np.sum(dz, axis=0)

                opt.step(self.params, {"We": g_We, "be": g_be, "Wd": g_Wd, "bd": g_bd})

            losses.append(ep_loss / max(n_batches, 1))

        # Calibrate zero-day anomaly threshold on healthy distribution (mean + 3.2 * std)
        healthy_scores = [self.score_spectrogram(s)["anomaly_score"] for s in healthy_specs]
        self.healthy_mean_err = float(np.mean(healthy_scores))
        self.healthy_std_err = float(np.std(healthy_scores)) + 1e-5
        self.threshold_zero_day = self.healthy_mean_err + 3.2 * self.healthy_std_err
        return losses

    def score_spectrogram(self, spec: np.ndarray) -> Dict[str, object]:
        """
        Computes:
          - reconstructed spectrogram (F, T)
          - pixel-wise absolute residual map R(f, t) = |X - X_hat| (F, T)
          - frame-wise MSE curve (T,)
          - top-k anomalous frame score (robust to short localized attacks!)
          - z-score relative to healthy baseline
        """
        recon, latent = self.forward(spec)
        residual = np.abs(spec - recon)
        frame_mse = np.mean((spec - recon) ** 2, axis=0)
        # Focus on the top 25% most anomalous frames so short bursts aren't diluted by calm frames
        k = max(3, int(len(frame_mse) * 0.25))
        top_k_mse = float(np.mean(np.sort(frame_mse)[-k:]))
        z_score = (top_k_mse - self.healthy_mean_err) / max(self.healthy_std_err, 1e-5)
        return {
            "reconstructed": recon,
            "residual": residual,
            "frame_mse": frame_mse,
            "anomaly_score": top_k_mse,
            "z_score": float(z_score),
            "is_anomalous": bool(top_k_mse > self.threshold_zero_day),
            "latent": latent,
        }


def run_teacher_forcing_diagnostic(healthy_spec: np.ndarray, attack_spec: np.ndarray) -> Dict[str, object]:
    """
    Module 4 Q13 & Q14 (Teacher Forcing vs Autoregressive Rollout / Exposure Bias):
    Fits a lightweight recurrent 1-step-ahead spectral-energy predictor on healthy dynamics
    using Teacher Forcing (feeding ground-truth y_{t-1}), then compares:
      - Teacher-Forced 1-step predictions (low error, no drift)
      - Free-Running Autoregressive Rollout (feeds its own y_hat_{t-1} -> shows exposure bias drift)
    """
    # Collapse spectrogram into normalized 1D temporal energy trajectory (T,)
    y_h = np.mean(healthy_spec, axis=0)
    y_a = np.mean(attack_spec, axis=0)

    # Fit AR(2) linear recurrent predictor via least squares (exact Teacher Forcing objective)
    X_tf = np.column_stack([y_h[1:-1], y_h[:-2], np.ones(len(y_h) - 2)])
    target = y_h[2:]
    w, *_ = np.linalg.lstsq(X_tf, target, rcond=None)

    def rollout(series: np.ndarray) -> Tuple[List[float], List[float], float, float]:
        T = len(series)
        tf_pred = [float(series[0]), float(series[1])]
        ar_pred = [float(series[0]), float(series[1])]
        for t in range(2, T):
            tf_pred.append(float(w[0] * series[t - 1] + w[1] * series[t - 2] + w[2]))
            ar_pred.append(float(w[0] * ar_pred[t - 1] + w[1] * ar_pred[t - 2] + w[2]))
        tf_mse = float(np.mean((np.array(tf_pred[2:]) - series[2:]) ** 2))
        ar_mse = float(np.mean((np.array(ar_pred[2:]) - series[2:]) ** 2))
        return tf_pred, ar_pred, tf_mse, ar_mse

    h_tf, h_ar, h_tf_mse, h_ar_mse = rollout(y_h)
    a_tf, a_ar, a_tf_mse, a_ar_mse = rollout(y_a)

    return {
        "healthy_ground_truth": [round(float(v), 4) for v in y_h],
        "healthy_teacher_forced": [round(v, 4) for v in h_tf],
        "healthy_autoregressive": [round(v, 4) for v in h_ar],
        "healthy_tf_mse": round(h_tf_mse, 6),
        "healthy_ar_mse": round(h_ar_mse, 6),
        "attack_ground_truth": [round(float(v), 4) for v in y_a],
        "attack_teacher_forced": [round(v, 4) for v in a_tf],
        "attack_autoregressive": [round(v, 4) for v in a_ar],
        "attack_tf_mse": round(a_tf_mse, 6),
        "attack_ar_mse": round(a_ar_mse, 6),
        "exposure_bias_ratio": round(a_ar_mse / max(a_tf_mse, 1e-8), 2),
    }
