"""
Module 3 (Convolutional Neural Networks — Goodfellow Ch. 9 / 24BECSE605) Engine.

Implements every core CNN concept from the engineering syllabus in transparent,
mathematically verifiable NumPy/SciPy code:
  1. GaborFilterBank              (Q19: Neuroscientific V1 simple/complex cells & Gabor functions)
  2. direct_convolve2d &          (Q2, Q3, Q13, Q18: Convolution vs Cross-Correlation, Padding
     fft_convolve2d               valid/same/full, Fourier Transform fast convolution & benchmark)
  3. SeparableConv2D              (Q5, Q6, Q18: Sparse interactions, parameter sharing, separable
                                  rank-1 kernels with exact parameter & FLOP savings)
  4. LocallyConnectedFreqLayer    (Q14: Unshared weights across frequency bands, shared across time)
  5. AdaptiveVariablePool         (Q9, Q10, Q17, Q20: Max/Avg/L2 pooling & variable-sized inputs)
  6. RecurrentMaskRefiner         (Q16: Structured outputs & recurrent pixel-label refinement)
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple

import numpy as np


def pad_2d(x: np.ndarray, pad_h: int, pad_w: int) -> np.ndarray:
    """Zero-padding helper supporting valid (0), same, and full convolution (Mod 3 Q13)."""
    if pad_h == 0 and pad_w == 0:
        return x
    return np.pad(x, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant", constant_values=0.0)


def direct_convolve2d(
    image: np.ndarray,
    kernel: np.ndarray,
    mode: str = "same",
    flip_kernel: bool = False,
) -> np.ndarray:
    """
    2-D discrete cross-correlation (flip_kernel=False, standard DL convention)
    or mathematical convolution (flip_kernel=True) with explicit mode={valid, same, full}.
    Directly implements Mod 3 Q2, Q3, Q13.
    """
    k = kernel[::-1, ::-1] if flip_kernel else kernel
    H, W = image.shape
    kh, kw = k.shape

    if mode == "valid":
        padded = image
    elif mode == "same":
        ph_top = (kh - 1) // 2
        ph_bot = kh - 1 - ph_top
        pw_left = (kw - 1) // 2
        pw_right = kw - 1 - pw_left
        padded = np.pad(image, ((ph_top, ph_bot), (pw_left, pw_right)), mode="constant")
    elif mode == "full":
        padded = pad_2d(image, kh - 1, kw - 1)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    pH, pW = padded.shape
    out_h = pH - kh + 1
    out_w = pW - kw + 1

    # Vectorized sliding-window view (exact sliding inner product without Python loops)
    shape = (out_h, out_w, kh, kw)
    strides = (padded.strides[0], padded.strides[1], padded.strides[0], padded.strides[1])
    windows = np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides)
    return np.einsum("ijmn,mn->ij", windows, k, optimize=True)


def fft_convolve2d(
    image: np.ndarray,
    kernel: np.ndarray,
    mode: str = "same",
    flip_kernel: bool = False,
) -> np.ndarray:
    """
    Efficient 2-D Convolution via the Convolution Theorem (Mod 3 Q18-i):
        (I * K) = IFFT2( FFT2(I) * FFT2(K) )
    Connects directly to doubly block circulant matrix diagonalization via DFT (Mod 3 Q4).
    """
    # Cross-correlation flips kernel in spatial domain relative to mathematical convolution
    k_eff = kernel if flip_kernel else kernel[::-1, ::-1]
    H, W = image.shape
    kh, kw = k_eff.shape
    full_h = H + kh - 1
    full_w = W + kw - 1

    # Next power of 2 for fast radix-2 FFT
    fft_h = 1 << (full_h - 1).bit_length()
    fft_w = 1 << (full_w - 1).bit_length()

    F_img = np.fft.rfft2(image, s=(fft_h, fft_w))
    F_ker = np.fft.rfft2(k_eff, s=(fft_h, fft_w))
    full = np.fft.irfft2(F_img * F_ker, s=(fft_h, fft_w))[:full_h, :full_w]

    if mode == "full":
        return full
    if mode == "valid":
        return full[kh - 1 : H, kw - 1 : W]
    if mode == "same":
        start_h = (kh - 1) // 2
        start_w = (kw - 1) // 2
        return full[start_h : start_h + H, start_w : start_w + W]
    raise ValueError(f"Unsupported mode: {mode}")


def benchmark_fft_vs_direct(image_shape: Tuple[int, int] = (64, 64), kernel_sizes: List[int] | None = None) -> List[Dict[str, float]]:
    """
    Benchmarks Spatial Direct Convolution O(H*W*K^2) vs FFT Convolution O(H*W*log(H*W))
    and verifies exact numerical equivalence (max abs error < 1e-10).
    """
    if kernel_sizes is None:
        kernel_sizes = [3, 7, 11, 15, 21]
    rng = np.random.default_rng(7)
    img = rng.normal(size=image_shape)
    results: List[Dict[str, float]] = []

    for ks in kernel_sizes:
        ker = rng.normal(size=(ks, ks))
        t0 = time.perf_counter()
        out_dir = direct_convolve2d(img, ker, mode="same", flip_kernel=False)
        t_direct_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        out_fft = fft_convolve2d(img, ker, mode="same", flip_kernel=False)
        t_fft_ms = (time.perf_counter() - t1) * 1000.0

        max_err = float(np.max(np.abs(out_dir - out_fft)))
        results.append({
            "kernel_size": ks,
            "direct_ms": round(t_direct_ms, 3),
            "fft_ms": round(t_fft_ms, 3),
            "speedup": round(t_direct_ms / max(t_fft_ms, 1e-6), 2),
            "max_abs_error": float(f"{max_err:.2e}"),
        })
    return results


class GaborFilterBank:
    """
    Neuroscience-inspired V1 Simple & Complex Cell Filter Bank (Mod 3 Q19).
    Uses quadrature-pair Gabor wavelets (even cosine & odd sine phase) at 4 orientations:
      - 0 deg   (horizontal ridges -> steady harmonics & FSK carriers)
      - 45 deg  (upward diagonal   -> Stuxnet RPM resonance chirps)
      - 90 deg  (vertical impulses -> broadband power-rail spikes)
      - 135 deg (downward diagonal -> FM/zero-day counter-sweeps)
    Complex-cell energy = sqrt(Simple_even^2 + Simple_odd^2), providing local phase invariance!
    """

    def __init__(self, ksize: int = 7, sigma: float = 1.6, lambd: float = 3.8, gamma: float = 0.65):
        self.ksize = ksize
        self.orientations_deg = [0.0, 45.0, 90.0, 135.0]
        self.even_kernels: List[np.ndarray] = []
        self.odd_kernels: List[np.ndarray] = []
        self.names = [
            "Gabor 0 deg (Horizontal Carriers / FSK)",
            "Gabor 45 deg (Up-Chirp / RPM Drift)",
            "Gabor 90 deg (Vertical Impulses / Spikes)",
            "Gabor 135 deg (Down-Sweep / FM Weave)",
        ]

        half = ksize // 2
        y, x = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)

        for deg in self.orientations_deg:
            # Ridge orientation angle: 0 deg = horizontal ridge (oscillates along y/frequency),
            # 90 deg = vertical impulse (oscillates along x/time).
            theta = math.radians(deg)
            u_along = x * math.cos(theta) + y * math.sin(theta)
            v_perp = -x * math.sin(theta) + y * math.cos(theta)
            gauss = np.exp(-0.5 * ((gamma * u_along) ** 2 + v_perp ** 2) / (sigma ** 2))
            ke = gauss * np.cos(2.0 * math.pi * v_perp / lambd)
            ko = gauss * np.sin(2.0 * math.pi * v_perp / lambd)
            # Zero-mean, unit-L2 normalization so constant DC background yields zero response
            ke -= ke.mean()
            ko -= ko.mean()
            ke /= (np.linalg.norm(ke) + 1e-8)
            ko /= (np.linalg.norm(ko) + 1e-8)
            self.even_kernels.append(ke)
            self.odd_kernels.append(ko)

    def forward(self, spectrogram: np.ndarray, use_fft: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply V1 simple & complex Gabor cells to a 2D spectrogram (F, T).
        Returns:
          complex_maps: (4, F, T) phase-invariant V1 complex cell energy maps
          simple_maps:  (4, F, T) ReLU-rectified V1 simple cell maps
        """
        conv_fn = fft_convolve2d if use_fft else direct_convolve2d
        complex_list = []
        simple_list = []
        for ke, ko in zip(self.even_kernels, self.odd_kernels):
            re = conv_fn(spectrogram, ke, mode="same")
            ro = conv_fn(spectrogram, ko, mode="same")
            simple_list.append(np.maximum(0.0, re))
            complex_list.append(np.sqrt(re ** 2 + ro ** 2 + 1e-10))
        return np.stack(complex_list, axis=0), np.stack(simple_list, axis=0)


class SeparableConv2D:
    """
    Depthwise-Separable 2D Convolution (Mod 3 Q5, Q6, Q18-ii):
    Factorizes a 2D kernel K(f, t) = u(f) * v(t)^T into two 1D convolutions (vertical frequency
    pass + horizontal temporal pass) followed by a 1x1 pointwise channel projection.
    Dramatically cuts parameters and FLOPs compared to dense Conv2D and Fully Connected layers!
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5, seed: int = 11):
        rng = np.random.default_rng(seed)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

        # Separable rank-1 depthwise 1D kernels per input channel
        scale_1d = math.sqrt(2.0 / kernel_size)
        self.k_freq = rng.normal(0.0, scale_1d, size=(in_channels, kernel_size))
        self.k_time = rng.normal(0.0, scale_1d, size=(in_channels, kernel_size))
        # Pointwise 1x1 channel mixing weights
        scale_pw = math.sqrt(2.0 / in_channels)
        self.w_pointwise = rng.normal(0.0, scale_pw, size=(out_channels, in_channels))
        self.bias = np.zeros(out_channels, dtype=np.float64)

    def parameter_comparison(self, input_hw: Tuple[int, int] = (32, 41)) -> Dict[str, int | float]:
        """Exact parameter count comparison: FC vs Standard Conv2D vs Separable Conv2D (Mod 3 Q5/Q6/Q18)."""
        H, W = input_hw
        k = self.kernel_size
        c_in, c_out = self.in_channels, self.out_channels

        sep_params = c_in * (2 * k) + (c_in * c_out) + c_out
        std_conv_params = c_out * c_in * k * k + c_out
        fc_params = (c_in * H * W) * (c_out * H * W) + (c_out * H * W)

        return {
            "separable_conv_params": int(sep_params),
            "standard_conv_params": int(std_conv_params),
            "fully_connected_params": int(fc_params),
            "reduction_vs_std_conv_x": round(std_conv_params / max(sep_params, 1), 2),
            "reduction_vs_fc_x": round(fc_params / max(sep_params, 1), 1),
        }

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        x: (C_in, F, T) -> returns (C_out, F, T) with ReLU activation (3-stage CNN detector).
        """
        C, F, T = x.shape
        pad = self.kernel_size // 2
        depthwise = np.zeros_like(x)

        for c in range(C):
            # Stage A: 1D convolution along frequency axis
            x_pf = np.pad(x[c], ((pad, pad), (0, 0)), mode="constant")
            tmp = np.zeros((F, T), dtype=np.float64)
            for i in range(self.kernel_size):
                tmp += self.k_freq[c, i] * x_pf[i : i + F, :]

            # Stage B: 1D convolution along time axis
            x_pt = np.pad(tmp, ((0, 0), (pad, pad)), mode="constant")
            out_c = np.zeros((F, T), dtype=np.float64)
            for j in range(self.kernel_size):
                out_c += self.k_time[c, j] * x_pt[:, j : j + T]
            depthwise[c] = out_c

        # Stage C: Pointwise 1x1 mixing + bias + ReLU detector stage (Mod 3 Q8)
        mixed = np.tensordot(self.w_pointwise, depthwise, axes=([1], [0])) + self.bias[:, None, None]
        return np.maximum(0.0, mixed)


class LocallyConnectedFreqLayer:
    """
    Frequency-Specific Locally Connected Layer (Mod 3 Q14).
    Why? In spectrograms, TIME is translation-equivariant (an attack at t=0.2s or t=0.5s
    is the same), so we SHARE weights across time — BUT FREQUENCY is NOT translation-invariant
    (60 Hz mains hum, 240 Hz motor harmonics, and 800 Hz ultrasonic carriers are physically
    distinct!). Hence we use UNSHARED band-specific weights across frequency bands.
    """

    def __init__(self, in_channels: int, n_bands: int = 8, out_per_band: int = 2, seed: int = 23):
        rng = np.random.default_rng(seed)
        self.in_channels = in_channels
        self.n_bands = n_bands
        self.out_per_band = out_per_band
        # Unique weight matrix per frequency band (unshared across frequency, shared across time!)
        self.weights = rng.normal(0.0, math.sqrt(2.0 / in_channels), size=(n_bands, out_per_band, in_channels))
        self.biases = np.zeros((n_bands, out_per_band), dtype=np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        x: (C_in, F, T) -> pools F into `n_bands` sub-bands, applies band-specific unshared weights
        across time T -> returns temporal sequence embedding (T, n_bands * out_per_band).
        """
        C, F, T = x.shape
        band_edges = np.linspace(0, F, self.n_bands + 1, dtype=int)
        band_outputs = []
        for b in range(self.n_bands):
            f0, f1 = band_edges[b], max(band_edges[b] + 1, band_edges[b + 1])
            # Max + Mean pooling inside each physical frequency band (local invariance)
            band_max = np.max(x[:, f0:f1, :], axis=1)   # (C, T)
            band_mean = np.mean(x[:, f0:f1, :], axis=1) # (C, T)
            band_feat = 0.65 * band_max + 0.35 * band_mean
            # Band-specific linear projection + ReLU
            proj = np.maximum(0.0, self.weights[b] @ band_feat + self.biases[b][:, None])  # (out_per_band, T)
            band_outputs.append(proj)

        # Concatenate all band embeddings -> (D, T) then transpose to (T, D) for Module 4 Sequence Models!
        seq = np.concatenate(band_outputs, axis=0).T
        return seq


def adaptive_variable_pool_2d(feature_map: np.ndarray, out_bins: Tuple[int, int] = (4, 4), mode: str = "max") -> np.ndarray:
    """
    Adaptive Pooling for Variable-Sized Inputs (Mod 3 Q9, Q10-iii, Q17, Q20-ii).
    Converts ANY variable-duration spectrogram feature map (C, F, T) into a fixed-size grid
    (C, out_h, out_w) so downstream classifiers handle arbitrary capture durations seamlessly!
    Supports max, avg, and L2 pooling.
    """
    C, F, T = feature_map.shape
    oh, ow = out_bins
    f_edges = np.linspace(0, F, oh + 1, dtype=int)
    t_edges = np.linspace(0, T, ow + 1, dtype=int)
    pooled = np.zeros((C, oh, ow), dtype=np.float64)

    for i in range(oh):
        f0, f1 = f_edges[i], max(f_edges[i] + 1, f_edges[i + 1])
        for j in range(ow):
            t0, t1 = t_edges[j], max(t_edges[j] + 1, t_edges[j + 1])
            patch = feature_map[:, f0:f1, t0:t1]
            if mode == "max":
                pooled[:, i, j] = np.max(patch, axis=(1, 2))
            elif mode == "avg":
                pooled[:, i, j] = np.mean(patch, axis=(1, 2))
            elif mode == "l2":
                pooled[:, i, j] = np.sqrt(np.mean(patch ** 2, axis=(1, 2)) + 1e-10)
            else:
                raise ValueError(f"Unknown pooling mode: {mode}")
    return pooled


class RecurrentMaskRefiner:
    """
    Structured Outputs — Recurrent Pixel-Label Refinement for Time-Frequency Segmentation (Mod 3 Q16).
    Instead of predicting every spectrogram pixel (f, t) independently, applies K recurrent
    refinement iterations:
        Y^(0)   = sigmoid(alpha * E_anom - beta)
        Y^(k+1) = sigmoid(w_e * E_anom + w_s * (G_smooth * Y^(k)) - bias_k)
    This enforces spatial-temporal coherence (suppressing isolated noise dots while sharpening
    true covert-channel bands and chirps) and is directly trainable via gradient descent!
    """

    def __init__(self, n_steps: int = 3):
        self.n_steps = n_steps
        # Learnable refinement parameters (initialized to physically sound priors)
        self.w_energy = 5.2
        self.w_neighbor = 2.6
        self.bias = 2.35
        # 3x3 spatial-temporal coherence smoothing kernel (excluding self -> context support)
        self.context_kernel = np.array(
            [
                [0.08, 0.14, 0.08],
                [0.18, 0.04, 0.18],
                [0.08, 0.14, 0.08],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

    def forward(self, anomaly_evidence: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        anomaly_evidence: (F, T) non-negative anomaly map (e.g., residual + Gabor activation).
        Returns:
          final_mask: (F, T) probability mask in [0, 1]
          history:    list of masks across recurrent refinement steps [Y^(0), ..., Y^(K)]
        """
        y = self._sigmoid(self.w_energy * anomaly_evidence - self.bias)
        history = [y.copy()]
        for _ in range(self.n_steps):
            neighbor_ctx = direct_convolve2d(y, self.context_kernel, mode="same")
            y = self._sigmoid(self.w_energy * anomaly_evidence + self.w_neighbor * neighbor_ctx - self.bias)
            history.append(y.copy())
        return y, history

    def fit(self, evidences: List[np.ndarray], target_masks: List[np.ndarray], lr: float = 0.08, epochs: int = 35) -> List[float]:
        """Fine-tune recurrent refinement weights via BCE loss with numerical/analytical gradients."""
        losses: List[float] = []
        eps = 1e-6
        for _ in range(epochs):
            # Compute mean BCE loss across dataset
            def compute_loss(we: float, wn: float, b: float) -> float:
                orig = (self.w_energy, self.w_neighbor, self.bias)
                self.w_energy, self.w_neighbor, self.bias = we, wn, b
                total = 0.0
                for ev, tgt in zip(evidences, target_masks):
                    pred, _ = self.forward(ev)
                    # Weighted BCE (positive anomaly pixels are rarer than background)
                    pos_w = 4.0
                    bce = -(pos_w * tgt * np.log(pred + eps) + (1.0 - tgt) * np.log(1.0 - pred + eps))
                    total += float(np.mean(bce))
                self.w_energy, self.w_neighbor, self.bias = orig
                return total / max(len(evidences), 1)

            base_loss = compute_loss(self.w_energy, self.w_neighbor, self.bias)
            losses.append(base_loss)
            delta = 1e-3
            g_we = (compute_loss(self.w_energy + delta, self.w_neighbor, self.bias) - base_loss) / delta
            g_wn = (compute_loss(self.w_energy, self.w_neighbor + delta, self.bias) - base_loss) / delta
            g_b = (compute_loss(self.w_energy, self.w_neighbor, self.bias + delta) - base_loss) / delta

            self.w_energy -= lr * np.clip(g_we, -5.0, 5.0)
            self.w_neighbor -= lr * np.clip(g_wn, -5.0, 5.0)
            self.bias -= lr * np.clip(g_b, -5.0, 5.0)
        return losses


class AegisCNNFrontend:
    """
    Complete Module 3 Neuro-Inspired Front-End combining:
      - Gabor V1 Complex/Simple Filter Bank (FFT-accelerated)
      - Depthwise-Separable 2D Convolution
      - Frequency-Specific Locally Connected Layer -> (T, D_seq) sequence representation
      - Adaptive Variable-Size Pooling -> fixed-size global spectral vector
    """

    def __init__(self, seed: int = 42):
        self.gabor = GaborFilterBank(ksize=7)
        # Input channels = 1 raw spectrogram + 4 V1 complex maps = 5 channels
        self.sep_conv = SeparableConv2D(in_channels=5, out_channels=8, kernel_size=5, seed=seed)
        self.local_freq = LocallyConnectedFreqLayer(in_channels=8, n_bands=8, out_per_band=2, seed=seed + 1)
        self.refiner = RecurrentMaskRefiner(n_steps=3)

    def extract(self, spectrogram: np.ndarray, use_fft: bool = True) -> Dict[str, np.ndarray]:
        complex_maps, simple_maps = self.gabor.forward(spectrogram, use_fft=use_fft)
        stacked = np.concatenate([spectrogram[None, :, :], complex_maps], axis=0)  # (5, F, T)
        sep_feat = self.sep_conv.forward(stacked)                                   # (8, F, T)
        seq_features = self.local_freq.forward(sep_feat)                            # (T, 16)
        global_pool = adaptive_variable_pool_2d(sep_feat, out_bins=(4, 2), mode="max").reshape(-1)  # (64,)
        return {
            "gabor_complex": complex_maps,
            "gabor_simple": simple_maps,
            "sep_features": sep_feat,
            "seq_features": seq_features,
            "global_pool": global_pool,
        }
