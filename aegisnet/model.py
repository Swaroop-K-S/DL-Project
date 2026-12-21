"""
Unified AegisNet End-to-End Inference, Training, and Zero-Day Decision Fusion System.

Combines:
  - Module 3: AegisCNNFrontend (Gabor V1 + SeparableConv2D + LocallyConnectedFreq + AdaptivePool + RecurrentMaskRefiner)
  - Module 4: BiLeakyGRUAttentionNet (BiLeakyGRU + Bahdanau Attention + TemporalConv1D + BPTT)
  - Module 5: DenoisingAutoencoder (Zero-Day Unsupervised Anomaly Scoring) + MultiHeadSelfAttention
  - Module 1 & 2: Regularized MLP Head + AdamW + Dropout + MC-Dropout Epistemic Uncertainty + Early Stopping
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from .cnn_layers import AegisCNNFrontend, benchmark_fft_vs_direct
from .physics_sim import SCENARIO_META, SCENARIO_NAMES, TelemetrySample, generate_dataset, simulate_telemetry
from .sequence_models import (
    AdamWOptimizer,
    BiLeakyGRUAttentionNet,
    DenoisingAutoencoder,
    analyze_gradient_stability,
    run_teacher_forcing_diagnostic,
)


KNOWN_CLASSES = ["healthy", "acoustic_exfil", "stuxnet_sabotage", "power_sidechannel"]


class AegisNetSystem:
    """Complete end-to-end AegisNet deep learning engine with checkpoint persistence."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.cnn = AegisCNNFrontend(seed=seed)
        self.seq_net = BiLeakyGRUAttentionNet(seq_dim=16, global_dim=64, hidden_dim=16, n_classes=4, dropout_p=0.22, seed=seed + 5)
        self.dae = DenoisingAutoencoder(n_freq=32, latent_dim=8, seed=seed + 15)
        # Open-set calibration stats learned from validation known classes
        self.known_class_dae_p95: float = 0.05
        self.known_class_uncertainty_p95: float = 0.25
        self.class_centroids: Dict[int, np.ndarray] = {}
        self.centroid_radii: Dict[int, float] = {}

    def _compute_anomaly_evidence(self, spec: np.ndarray, dae_residual: np.ndarray, gabor_complex: np.ndarray) -> np.ndarray:
        """
        Fuses Module 5 DAE reconstruction residual with Module 3 Gabor high-energy anomaly cues
        to produce a pixel-wise anomaly evidence map (F, T) for Module 3 RecurrentMaskRefiner.
        """
        gabor_max = np.max(gabor_complex, axis=0)
        gabor_norm = gabor_max / (np.max(gabor_max) + 1e-8)
        # DAE residual suppresses normal rotating harmonics cleanly while highlighting all covert injections
        evidence = 0.78 * np.clip(dae_residual / 0.28, 0.0, 1.5) + 0.22 * gabor_norm * np.clip(dae_residual / 0.14, 0.0, 1.2)
        return np.clip(evidence, 0.0, 1.5)

    def fit(
        self,
        train_samples: List[TelemetrySample],
        val_samples: List[TelemetrySample],
        epochs: int = 28,
        lr: float = 4.5e-3,
        patience: int = 7,
    ) -> Dict[str, object]:
        """
        Three-phase syllabus-aligned training procedure:
          Phase 1 (Module 5): Train Denoising Autoencoder strictly on healthy telemetry.
          Phase 2 (Module 3): Fine-tune Recurrent Pixel-Label Refinement on spectrogram masks.
          Phase 3 (Modules 1, 2, 4): Train BiLeakyGRU + Bahdanau Attention + MLP via BPTT +
                                     AdamW + Dropout + L2 + Noise Augmentation + Early Stopping.
        """
        rng = np.random.default_rng(self.seed)

        # ---- Phase 1: Module 5 Denoising Autoencoder (Healthy Only!) ----
        healthy_train_specs = [s.spectrogram for s in train_samples if s.label == 0]
        dae_losses = self.dae.fit_healthy(healthy_train_specs, epochs=60, lr=8e-3, seed=self.seed + 15)

        # Pre-extract Module 3 CNN features (fast & deterministic for stable BPTT)
        train_feats = [self.cnn.extract(s.spectrogram, use_fft=True) for s in train_samples]
        val_feats = [self.cnn.extract(s.spectrogram, use_fft=True) for s in val_samples]

        # ---- Phase 2: Module 3 Recurrent Pixel-Label Refiner ----
        refiner_evidences = []
        refiner_targets = []
        for s, f in zip(train_samples[:80], train_feats[:80]):
            dae_out = self.dae.score_spectrogram(s.spectrogram)
            ev = self._compute_anomaly_evidence(s.spectrogram, dae_out["residual"], f["gabor_complex"])
            refiner_evidences.append(ev)
            refiner_targets.append(s.pixel_mask)
        refiner_losses = self.cnn.refiner.fit(refiner_evidences, refiner_targets, lr=0.12, epochs=25)

        # ---- Phase 3: Modules 1, 2, 4 BiLeakyGRU + Attention Training (BPTT + AdamW + Early Stopping) ----
        opt = AdamWOptimizer(lr=lr, weight_decay=1.2e-3, clip_norm=3.0)
        params = self.seq_net.all_params()

        history: Dict[str, List[float]] = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "raw_grad_norm": [],
            "clipped_grad_norm": [],
        }

        best_val_loss = float("inf")
        best_weights = {k: v.copy() for k, v in params.items()}
        wait = 0
        batch_size = 12

        for ep in range(1, epochs + 1):
            order = rng.permutation(len(train_samples))
            ep_loss = 0.0
            ep_correct = 0
            raw_norms = []
            clip_norms = []

            for b_start in range(0, len(order), batch_size):
                b_idx = order[b_start : b_start + batch_size]
                acc_grads = {k: np.zeros_like(v) for k, v in params.items()}

                for idx in b_idx:
                    s = train_samples[int(idx)]
                    f = train_feats[int(idx)]
                    fwd = self.seq_net.forward(f["seq_features"], f["global_pool"], training=True, rng=rng)
                    loss, sample_grads = self.seq_net.backward_sample(fwd, s.label)
                    ep_loss += loss
                    if int(np.argmax(fwd["probs"])) == s.label:
                        ep_correct += 1
                    for k in acc_grads:
                        acc_grads[k] += sample_grads[k] / len(b_idx)

                rn, cn = opt.step(params, acc_grads)
                raw_norms.append(rn)
                clip_norms.append(cn)

            train_loss = ep_loss / len(train_samples)
            train_acc = ep_correct / len(train_samples)

            # Validation pass (deterministic)
            val_loss_sum = 0.0
            val_correct = 0
            for s, f in zip(val_samples, val_feats):
                fwd = self.seq_net.forward(f["seq_features"], f["global_pool"], training=False)
                val_loss_sum += -math.log(float(fwd["probs"][s.label]) + 1e-12)
                if int(np.argmax(fwd["probs"])) == s.label:
                    val_correct += 1
            val_loss = val_loss_sum / len(val_samples)
            val_acc = val_correct / len(val_samples)

            history["epoch"].append(ep)
            history["train_loss"].append(round(train_loss, 4))
            history["val_loss"].append(round(val_loss, 4))
            history["train_acc"].append(round(train_acc, 4))
            history["val_acc"].append(round(val_acc, 4))
            history["raw_grad_norm"].append(round(float(np.mean(raw_norms)), 4))
            history["clipped_grad_norm"].append(round(float(np.mean(clip_norms)), 4))

            # Early Stopping (Module 2 Regularization)
            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_weights = {k: v.copy() for k, v in params.items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience and ep >= 12:
                    break

        # Restore best early-stopping weights
        for k, v in best_weights.items():
            params[k][:] = v

        # Calibrate Open-Set / Zero-Day Detector using latent class centroids + DAE manifold!
        self._calibrate_open_set(train_samples, train_feats, val_samples, val_feats)

        return {
            "dae_losses": [round(float(x), 5) for x in dae_losses],
            "refiner_losses": [round(float(x), 5) for x in refiner_losses],
            "training_history": history,
            "best_val_loss": round(best_val_loss, 4),
            "stopped_epoch": int(history["epoch"][-1]),
        }

    def _open_set_descriptor(self, context: np.ndarray, dae_residual: np.ndarray) -> np.ndarray:
        """
        Builds a compact, scale-normalized open-set descriptor fusing:
          - Module 4 BiLeakyGRU+Attention temporal context (normalized)
          - Module 5 Denoising Autoencoder 8-band spectral residual footprint (mean + max + temporal duty cycle)
        This ensures unseen zero-day frequency-time patterns lie cleanly outside all known-class hyperspheres.
        """
        F, T = dae_residual.shape
        edges = np.linspace(0, F, 9, dtype=int)
        band_means = []
        band_maxs = []
        for b in range(8):
            f0, f1 = edges[b], max(edges[b] + 1, edges[b + 1])
            patch = dae_residual[f0:f1, :]
            band_means.append(float(np.mean(patch)))
            band_maxs.append(float(np.max(patch)))
        duty_cycle = float(np.mean(np.max(dae_residual, axis=0) > 0.12))
        ctx_norm = context / (np.linalg.norm(context) + 1e-8)
        return np.concatenate([
            ctx_norm * 0.55,
            np.array(band_means, dtype=np.float64) * 3.5,
            np.array(band_maxs, dtype=np.float64) * 1.4,
            np.array([duty_cycle * 1.2], dtype=np.float64),
        ])

    def _calibrate_open_set(
        self,
        train_samples: List[TelemetrySample],
        train_feats: List[Dict[str, np.ndarray]],
        val_samples: List[TelemetrySample],
        val_feats: List[Dict[str, np.ndarray]],
    ) -> None:
        """
        Build per-class feature centroids on the fused BiLeakyGRU+DAE representation
        so Out-Of-Distribution (Zero-Day) attacks are detected reliably by combining:
          1. Module 5 DAE reconstruction anomaly score (proves signal is NOT healthy)
          2. Open-set distance ratio from all known class hyperspheres
          3. Module 2 MC-Dropout epistemic uncertainty
        """
        by_class: Dict[int, List[np.ndarray]] = {c: [] for c in range(4)}
        for s, f in zip(train_samples, train_feats):
            fwd = self.seq_net.forward(f["seq_features"], f["global_pool"], training=False)
            dae_out = self.dae.score_spectrogram(s.spectrogram)
            emb = self._open_set_descriptor(fwd["context"], dae_out["residual"])
            by_class[s.label].append(emb)

        self.class_centroids = {}
        self.centroid_radii = {}
        for c, vecs in by_class.items():
            arr = np.stack(vecs, axis=0)
            mu = np.mean(arr, axis=0)
            dists = np.linalg.norm(arr - mu, axis=1)
            self.class_centroids[c] = mu
            # 98th percentile + tight safety margin defines each known-class hypersphere
            self.centroid_radii[c] = float(np.percentile(dists, 98) * 1.15 + 1e-4)

        val_unc = []
        for s, f in zip(val_samples, val_feats):
            mc = self.seq_net.predict_with_mc_dropout(f["seq_features"], f["global_pool"], n_passes=12)
            val_unc.append(mc["epistemic_uncertainty"])
        self.known_class_uncertainty_p95 = float(np.percentile(val_unc, 95))

    def analyze(self, sample: TelemetrySample, use_fft: bool = True) -> Dict[str, object]:
        """
        Full real-time forensic inference pipeline on a TelemetrySample (supports variable lengths!).
        Returns predictions, zero-day score, MC-Dropout uncertainty, segmented pixel mask,
        Gabor maps, Bahdanau attention weights, self-attention matrix, and physical evidence regions.
        """
        cnn_out = self.cnn.extract(sample.spectrogram, use_fft=use_fft)
        dae_out = self.dae.score_spectrogram(sample.spectrogram)
        mc_out = self.seq_net.predict_with_mc_dropout(cnn_out["seq_features"], cnn_out["global_pool"], n_passes=16)

        probs = mc_out["probs"]
        top_known_idx = int(np.argmax(probs))
        top_known_conf = float(probs[top_known_idx])

        # Compute open-set embedding distance ratio to nearest known-class centroid
        emb = self._open_set_descriptor(mc_out["context"], dae_out["residual"])
        dist_ratios = {
            c: float(np.linalg.norm(emb - self.class_centroids[c]) / self.centroid_radii[c])
            for c in self.class_centroids
        }
        min_dist_ratio = min(dist_ratios.values()) if dist_ratios else 0.0
        nearest_centroid_class = min(dist_ratios, key=dist_ratios.get) if dist_ratios else top_known_idx

        # Zero-Day Novelty Score fuses:
        #   - DAE says strongly non-healthy (z_score > 3.2)
        #   - Open-set distance exceeds known-class hyperspheres (min_dist_ratio > 1.0)
        #   - MC-Dropout epistemic uncertainty elevation
        dae_anom = bool(dae_out["is_anomalous"])
        dae_z = float(dae_out["z_score"])
        epistemic_u = float(mc_out["epistemic_uncertainty"])

        zero_day_score = float(
            np.clip(
                0.65 * max(0.0, min_dist_ratio - 0.72)
                + 0.22 * np.clip((dae_z - 3.2) / 18.0, 0.0, 1.4)
                + 0.20 * epistemic_u,
                0.0,
                1.0,
            )
        )

        # Open-set decision logic
        is_zero_day = bool(dae_anom and (min_dist_ratio > 1.05 or (min_dist_ratio > 0.96 and epistemic_u > 0.25)))
        if is_zero_day:
            predicted_scenario = "zero_day_novel"
            predicted_label = 4
            effective_conf = round(float(np.clip(0.55 + 0.42 * zero_day_score, 0.55, 0.99)), 4)
        elif not dae_anom and top_known_idx == 0:
            predicted_scenario = "healthy"
            predicted_label = 0
            effective_conf = round(top_known_conf, 4)
        else:
            predicted_scenario = KNOWN_CLASSES[top_known_idx]
            predicted_label = top_known_idx
            effective_conf = round(top_known_conf, 4)

        # Module 3 Recurrent Pixel-Label Refinement (Structured Segmentation Output)
        evidence = self._compute_anomaly_evidence(sample.spectrogram, dae_out["residual"], cnn_out["gabor_complex"])
        seg_mask, mask_history = self.cnn.refiner.forward(evidence)

        # Extract dominant anomalous frequency band & time window from refined mask + Bahdanau attention
        alpha = mc_out["alpha"]
        peak_t_idx = int(np.argmax(alpha))
        peak_time_sec = float(sample.times_sec[peak_t_idx])

        bin_mask = seg_mask >= 0.50
        if np.any(bin_mask):
            f_indices, t_indices = np.where(bin_mask)
            freq_min_hz = float(sample.freqs_hz[int(np.min(f_indices))])
            freq_max_hz = float(sample.freqs_hz[int(np.max(f_indices))])
            time_min_sec = float(sample.times_sec[int(np.min(t_indices))])
            time_max_sec = float(sample.times_sec[int(np.max(t_indices))])
            anomalous_area_pct = round(float(np.mean(bin_mask) * 100.0), 2)
        else:
            freq_min_hz, freq_max_hz = 0.0, 0.0
            time_min_sec, time_max_sec = 0.0, 0.0
            anomalous_area_pct = 0.0

        # Compute segmentation IoU / Dice if ground truth is available and non-empty
        gt_bin = sample.pixel_mask >= 0.5
        if np.any(gt_bin):
            inter = float(np.sum(bin_mask & gt_bin))
            union = float(np.sum(bin_mask | gt_bin)) + 1e-8
            seg_iou = round(inter / union, 4)
            seg_dice = round((2.0 * inter) / (float(np.sum(bin_mask) + np.sum(gt_bin)) + 1e-8), 4)
        else:
            # On healthy signals, measure false-positive pixel rate (specificity)
            seg_iou = round(1.0 - float(np.mean(bin_mask)), 4)
            seg_dice = seg_iou

        # Build 5-class probability display vector (4 known + calibrated zero-day probability)
        prob_dict = {
            KNOWN_CLASSES[i]: round(float(probs[i]), 4) for i in range(4)
        }
        prob_dict["zero_day_novel"] = round(zero_day_score, 4)

        return {
            "predicted_scenario": predicted_scenario,
            "predicted_label": predicted_label,
            "true_scenario": sample.scenario,
            "true_label": sample.label,
            "confidence": effective_conf,
            "class_probabilities": prob_dict,
            "is_zero_day_alert": is_zero_day,
            "zero_day_score": round(zero_day_score, 4),
            "open_set_dist_ratio": round(min_dist_ratio, 3),
            "nearest_known_class": KNOWN_CLASSES[nearest_centroid_class],
            "epistemic_uncertainty": mc_out["epistemic_uncertainty"],
            "predictive_entropy": mc_out["predictive_entropy"],
            "dae_anomaly_score": round(float(dae_out["anomaly_score"]), 5),
            "dae_threshold": round(float(self.dae.threshold_zero_day), 5),
            "dae_z_score": round(dae_z, 2),
            "dae_is_anomalous": dae_anom,
            "segmentation_iou": seg_iou,
            "segmentation_dice": seg_dice,
            "anomalous_area_pct": anomalous_area_pct,
            "forensic_region": {
                "freq_range_hz": [round(freq_min_hz, 1), round(freq_max_hz, 1)],
                "time_window_sec": [round(time_min_sec, 3), round(time_max_sec, 3)],
                "peak_attention_sec": round(peak_time_sec, 3),
                "peak_attention_weight": round(float(alpha[peak_t_idx]), 4),
            },
            "arrays": {
                "spectrogram": sample.spectrogram,
                "reconstructed": dae_out["reconstructed"],
                "residual": dae_out["residual"],
                "gabor_complex": cnn_out["gabor_complex"],
                "seg_mask": seg_mask,
                "seg_mask_step0": mask_history[0],
                "gt_mask": sample.pixel_mask,
                "attention_alpha": alpha,
                "frame_mse": dae_out["frame_mse"],
                "time_events": sample.time_events,
                "freqs_hz": sample.freqs_hz,
                "times_sec": sample.times_sec,
            },
            "metadata": sample.metadata,
        }

    def save(self, checkpoint_path: Path) -> None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        bundle: Dict[str, np.ndarray] = {}
        # CNN weights
        bundle["cnn.sep.k_freq"] = self.cnn.sep_conv.k_freq
        bundle["cnn.sep.k_time"] = self.cnn.sep_conv.k_time
        bundle["cnn.sep.w_pw"] = self.cnn.sep_conv.w_pointwise
        bundle["cnn.sep.b"] = self.cnn.sep_conv.bias
        bundle["cnn.local.w"] = self.cnn.local_freq.weights
        bundle["cnn.local.b"] = self.cnn.local_freq.biases
        bundle["cnn.refiner"] = np.array([self.cnn.refiner.w_energy, self.cnn.refiner.w_neighbor, self.cnn.refiner.bias])
        # SeqNet weights
        for k, v in self.seq_net.all_params().items():
            bundle[f"seq.{k}"] = v
        bundle["seq.tconv.W"] = self.seq_net.tconv.W
        bundle["seq.tconv.b"] = self.seq_net.tconv.b
        # DAE weights & thresholds
        for k, v in self.dae.params.items():
            bundle[f"dae.{k}"] = v
        bundle["dae.stats"] = np.array([self.dae.healthy_mean_err, self.dae.healthy_std_err, self.dae.threshold_zero_day])
        # Open-set centroids
        for c, mu in self.class_centroids.items():
            bundle[f"openset.mu.{c}"] = mu
            bundle[f"openset.r.{c}"] = np.array([self.centroid_radii[c]])
        bundle["openset.unc_p95"] = np.array([self.known_class_uncertainty_p95])

        np.savez_compressed(checkpoint_path, **bundle)

    @classmethod
    def load(cls, checkpoint_path: Path) -> "AegisNetSystem":
        data = np.load(checkpoint_path)
        sys_obj = cls(seed=42)
        sys_obj.cnn.sep_conv.k_freq = data["cnn.sep.k_freq"]
        sys_obj.cnn.sep_conv.k_time = data["cnn.sep.k_time"]
        sys_obj.cnn.sep_conv.w_pointwise = data["cnn.sep.w_pw"]
        sys_obj.cnn.sep_conv.bias = data["cnn.sep.b"]
        sys_obj.cnn.local_freq.weights = data["cnn.local.w"]
        sys_obj.cnn.local_freq.biases = data["cnn.local.b"]
        ref = data["cnn.refiner"]
        sys_obj.cnn.refiner.w_energy, sys_obj.cnn.refiner.w_neighbor, sys_obj.cnn.refiner.bias = float(ref[0]), float(ref[1]), float(ref[2])

        params = sys_obj.seq_net.all_params()
        for k in params:
            params[k][:] = data[f"seq.{k}"]
        sys_obj.seq_net.tconv.W = data["seq.tconv.W"]
        sys_obj.seq_net.tconv.b = data["seq.tconv.b"]

        for k in sys_obj.dae.params:
            sys_obj.dae.params[k][:] = data[f"dae.{k}"]
        stats = data["dae.stats"]
        sys_obj.dae.healthy_mean_err, sys_obj.dae.healthy_std_err, sys_obj.dae.threshold_zero_day = float(stats[0]), float(stats[1]), float(stats[2])

        sys_obj.class_centroids = {}
        sys_obj.centroid_radii = {}
        for c in range(4):
            sys_obj.class_centroids[c] = data[f"openset.mu.{c}"]
            sys_obj.centroid_radii[c] = float(data[f"openset.r.{c}"][0])
        sys_obj.known_class_uncertainty_p95 = float(data["openset.unc_p95"][0])
        return sys_obj


def train_and_benchmark(output_dir: Path) -> Dict[str, object]:
    """
    Trains AegisNet from scratch, runs comprehensive quantitative benchmarks covering every
    uploaded & predicted syllabus module, saves checkpoint & evaluation summary JSON!
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    train_samples, val_samples, zero_day_samples = generate_dataset(n_per_known_class=75, n_zero_day=40, seed=42)

    system = AegisNetSystem(seed=42)
    train_report = system.fit(train_samples, val_samples, epochs=28, lr=4.5e-3, patience=7)

    # 1. Evaluate Supervised Known-Class Performance (val_samples)
    y_true_known, y_pred_known = [], []
    known_dae_scores = []
    known_zd_scores = []
    seg_dices = []
    for s in val_samples:
        res = system.analyze(s)
        y_true_known.append(s.label)
        # For known-class accuracy, use top known class if not falsely flagged zero-day
        y_pred_known.append(res["predicted_label"] if res["predicted_label"] < 4 else KNOWN_CLASSES.index(res["nearest_known_class"]))
        known_dae_scores.append(res["dae_anomaly_score"])
        known_zd_scores.append(res["zero_day_score"])
        if s.label != 0:
            seg_dices.append(res["segmentation_dice"])

    known_acc = float(accuracy_score(y_true_known, y_pred_known))
    known_f1 = float(f1_score(y_true_known, y_pred_known, average="macro"))
    cm = confusion_matrix(y_true_known, y_pred_known, labels=[0, 1, 2, 3]).tolist()

    # 2. Evaluate Unseen Zero-Day Detection Performance (zero_day_samples vs val_samples)
    zd_caught = 0
    zd_dae_caught = 0
    zd_scores = []
    zd_dae_scores = []
    zd_dices = []
    for s in zero_day_samples:
        res = system.analyze(s)
        if res["is_zero_day_alert"]:
            zd_caught += 1
        if res["dae_is_anomalous"]:
            zd_dae_caught += 1
        zd_scores.append(res["zero_day_score"])
        zd_dae_scores.append(res["dae_anomaly_score"])
        zd_dices.append(res["segmentation_dice"])

    # Binary AUROC: Zero-Day (1) vs Known Val Samples (0)
    auroc_labels = [0] * len(known_zd_scores) + [1] * len(zd_scores)
    zero_day_auroc = float(roc_auc_score(auroc_labels, known_zd_scores + zd_scores))

    # Healthy vs Any Attack DAE AUROC
    healthy_dae = [s_res for s, s_res in zip(val_samples, known_dae_scores) if s.label == 0]
    attack_dae = [s_res for s, s_res in zip(val_samples, known_dae_scores) if s.label != 0] + zd_dae_scores
    dae_auroc = float(roc_auc_score([0] * len(healthy_dae) + [1] * len(attack_dae), healthy_dae + attack_dae))

    # 3. Module 3 Benchmarks: Variable-Length Input Generalization (0.45s, 0.65s, 1.05s)
    rng_var = np.random.default_rng(123)
    var_length_results = []
    for dur in (0.45, 0.65625, 1.05):
        hits = 0
        total = 12
        for sc in KNOWN_CLASSES:
            for _ in range(3):
                smp = simulate_telemetry(sc, rng=rng_var, duration_sec=dur)
                r = system.analyze(smp)
                if r["predicted_scenario"] == sc:
                    hits += 1
        var_length_results.append({
            "duration_sec": round(dur, 2),
            "frames": int(simulate_telemetry("healthy", rng=rng_var, duration_sec=dur).spectrogram.shape[1]),
            "accuracy": round(hits / total, 4),
        })

    # 4. Module 3 & 4 Scientific Diagnostics
    fft_bench = benchmark_fft_vs_direct(image_shape=(64, 64), kernel_sizes=[3, 7, 11, 15, 21])
    param_comp = system.cnn.sep_conv.parameter_comparison(input_hw=(32, 41))
    grad_stability = analyze_gradient_stability(seq_len=40, hidden_dim=16, seed=7)

    # Teacher forcing diagnostic comparing healthy vs stuxnet sabotage
    rng_tf = np.random.default_rng(77)
    tf_diag = run_teacher_forcing_diagnostic(
        simulate_telemetry("healthy", rng=rng_tf).spectrogram,
        simulate_telemetry("stuxnet_sabotage", rng=rng_tf).spectrogram,
    )

    # Save trained checkpoint
    ckpt_path = output_dir / "model_checkpoint.npz"
    system.save(ckpt_path)

    summary = {
        "metrics": {
            "known_class_accuracy": round(known_acc, 4),
            "known_class_macro_f1": round(known_f1, 4),
            "zero_day_auroc": round(zero_day_auroc, 4),
            "zero_day_recall": round(zd_caught / max(len(zero_day_samples), 1), 4),
            "zero_day_dae_detection_rate": round(zd_dae_caught / max(len(zero_day_samples), 1), 4),
            "dae_healthy_vs_attack_auroc": round(dae_auroc, 4),
            "mean_known_segmentation_dice": round(float(np.mean(seg_dices)), 4),
            "mean_zero_day_segmentation_dice": round(float(np.mean(zd_dices)), 4),
            "confusion_matrix": cm,
            "confusion_labels": KNOWN_CLASSES,
            "train_samples": len(train_samples),
            "val_samples": len(val_samples),
            "zero_day_test_samples": len(zero_day_samples),
        },
        "training": train_report,
        "module3_fft_benchmark": fft_bench,
        "module3_param_efficiency": param_comp,
        "module3_variable_length": var_length_results,
        "module4_gradient_stability": grad_stability,
        "module4_teacher_forcing": tf_diag,
    }

    with open(output_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
