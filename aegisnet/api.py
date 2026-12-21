"""
FastAPI Real-Time Forensics & Deep Learning Telemetry API for AegisNet.

Endpoints:
  GET  /api/health              - Service & model status
  GET  /api/metrics             - Full trained evaluation metrics & syllabus benchmarks
  GET  /api/scenarios           - Available cyber-physical telemetry scenarios
  POST /api/analyze             - Live AegisNet CNN+BiLeakyGRU+DAE inference + Ethical Hacking Deliverable
  POST /api/deliverable/export  - Export complete Ethical Hacking Deliverable in Markdown
  GET  /api/syllabus-map        - Complete Uploaded + Predicted Engineering Syllabus coverage map
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .deliverable_engine import generate_deliverable
from .model import AegisNetSystem, train_and_benchmark
from .physics_sim import SCENARIO_META, SCENARIO_NAMES, simulate_telemetry


ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
CKPT_PATH = ARTIFACTS_DIR / "model_checkpoint.npz"
SUMMARY_PATH = ARTIFACTS_DIR / "evaluation_summary.json"


SYLLABUS_MAP: List[Dict[str, object]] = [
    {
        "module": "DL Module 1 (Predicted — Goodfellow Ch. 6)",
        "status": "Predicted Syllabus",
        "topics": [
            "Deep Feedforward Networks (MLPs)",
            "ReLU / Softmax / Cross-Entropy Loss",
            "Exact Analytical Backpropagation",
        ],
        "implementation": "BiLeakyGRUAttentionNet MLP Fusion Head (aegisnet/sequence_models.py)",
        "real_world_role": "Fuses CNN spectral descriptors and BiGRU temporal context into calibrated attack probabilities.",
    },
    {
        "module": "DL Module 2 (Predicted — Goodfellow Ch. 7 & 8)",
        "status": "Predicted Syllabus",
        "topics": [
            "AdamW Optimizer & L2 Weight Decay",
            "Dropout & Bayesian MC-Dropout Uncertainty",
            "Early Stopping, LayerNorm & Gaussian Noise Augmentation",
        ],
        "implementation": "AdamWOptimizer, predict_with_mc_dropout, Early Stopping loop (aegisnet/sequence_models.py, model.py)",
        "real_world_role": "Prevents overfitting on small industrial datasets and quantifies epistemic uncertainty on ambiguous/novel attacks.",
    },
    {
        "module": "DL Module 3 (Uploaded — Goodfellow Ch. 9 / 24BECSE605)",
        "status": "Uploaded Syllabus",
        "topics": [
            "Gabor V1 Simple & Complex Cell Filter Bank (Q19)",
            "FFT Fast Convolution vs Direct Spatial Conv & Toeplitz/Circulant view (Q2, Q4, Q18)",
            "Depthwise-Separable 2D Kernels & Parameter Sharing Savings (Q5, Q6, Q18)",
            "Locally Connected Frequency-Band Layer (Q14)",
            "Adaptive Variable-Size Pooling (Q9, Q10, Q17, Q20)",
            "Structured Outputs: Recurrent Pixel-Label Refinement (Q16)",
        ],
        "implementation": "AegisCNNFrontend, GaborFilterBank, fft_convolve2d, SeparableConv2D, LocallyConnectedFreqLayer, RecurrentMaskRefiner (aegisnet/cnn_layers.py)",
        "real_world_role": "Extracts oriented time-frequency signatures from variable-length recordings and segments exact covert attack pixels.",
    },
    {
        "module": "DL Module 4 (Uploaded — Goodfellow Ch. 10 / 24BEAML503)",
        "status": "Uploaded Syllabus",
        "topics": [
            "1D Temporal Convolution vs Recurrent Computation (Q3)",
            "Bidirectional RNN with Gated + Leaky Units (BiLeakyGRU) (Q19, Q25)",
            "Exact Back-Propagation Through Time (BPTT) & Gradient Clipping (Q12, Q25)",
            "Bahdanau Additive Attention over Encoder States (Q21, Q22)",
            "Vanishing/Exploding Gradients & Eigenvalue Spectral Radius rho(W) (Q25)",
            "Teacher Forcing vs Autoregressive Rollout Exposure Bias (Q13, Q14)",
        ],
        "implementation": "BiLeakyGRUCell, BiLeakyGRUAttentionNet, TemporalConv1D, analyze_gradient_stability, run_teacher_forcing_diagnostic (aegisnet/sequence_models.py)",
        "real_world_role": "Tracks multi-stage physical kill-chains across time, localizes peak attack timestamps via attention, and stabilizes long-horizon gradients.",
    },
    {
        "module": "DL Module 5 (Predicted — Goodfellow Ch. 14/20 + Modern)",
        "status": "Predicted Syllabus",
        "topics": [
            "Denoising Autoencoder (Unsupervised Manifold Learning)",
            "Open-Set Zero-Day Anomaly Scoring via Reconstruction Residuals",
            "Multi-Head Scaled Dot-Product Self-Attention",
        ],
        "implementation": "DenoisingAutoencoder, MultiHeadSelfAttention, _calibrate_open_set (aegisnet/sequence_models.py, model.py)",
        "real_world_role": "Detects NEVER-BEFORE-SEEN zero-day cyber-physical attacks without requiring labeled attack training samples!",
    },
    {
        "module": "Ethical Hacking Module 4 (Uploaded — Deliverable / CO4)",
        "status": "Uploaded Syllabus",
        "topics": [
            "Structured Ethical Hacking Document & Executive Summary (Q4, Q5, Q18, Q26, Q31)",
            "Technical Findings & Multi-Modal Forensic Evidence (Q6-Q8, Q12, Q21)",
            "Quantitative Risk-Prioritization Model (Q10, Q29)",
            "Alignment with Business Objectives (Q13, Q19, Q25, Q28)",
            "Remediation Table & 6-Slide Presentation Outline (Q11, Q22, Q24, Q30)",
        ],
        "implementation": "compute_risk_prioritization, generate_deliverable (aegisnet/deliverable_engine.py)",
        "real_world_role": "Bridges the gap between raw AI telemetry and CISO/engineering action by auto-generating complete pentest deliverables.",
    },
]


class AnalyzeRequest(BaseModel):
    scenario: str = Field(default="stuxnet_sabotage", description="One of: healthy, acoustic_exfil, stuxnet_sabotage, power_sidechannel, zero_day_novel")
    attack_intensity: float = Field(default=1.0, ge=0.2, le=2.0)
    noise_level: float = Field(default=0.14, ge=0.02, le=0.45)
    duration_sec: float = Field(default=0.65625, ge=0.35, le=1.25)
    use_fft: bool = Field(default=True)
    seed: Optional[int] = Field(default=42)


app = FastAPI(
    title="AegisNet — Cyber-Physical Intrusion Forensics & Deliverable API",
    version="1.0.0",
    description="Real-time Deep Learning (Modules 1-5) + Ethical Hacking Deliverable (Module 4) Engine.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_MODEL: Optional[AegisNetSystem] = None
_SUMMARY: Optional[Dict[str, object]] = None


def get_model_and_summary() -> tuple[AegisNetSystem, Dict[str, object]]:
    global _MODEL, _SUMMARY
    if _MODEL is None:
        if not CKPT_PATH.exists() or not SUMMARY_PATH.exists():
            _SUMMARY = train_and_benchmark(ARTIFACTS_DIR)
        _MODEL = AegisNetSystem.load(CKPT_PATH)
    if _SUMMARY is None and SUMMARY_PATH.exists():
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            _SUMMARY = json.load(f)
    return _MODEL, _SUMMARY or {}


def _serialize_analysis(res: Dict[str, object]) -> Dict[str, object]:
    """Convert numpy arrays to compact JSON-serializable lists."""
    arrs = res["arrays"]
    return {
        "predicted_scenario": res["predicted_scenario"],
        "predicted_label": res["predicted_label"],
        "true_scenario": res["true_scenario"],
        "true_label": res["true_label"],
        "confidence": res["confidence"],
        "class_probabilities": res["class_probabilities"],
        "is_zero_day_alert": res["is_zero_day_alert"],
        "zero_day_score": res["zero_day_score"],
        "open_set_dist_ratio": res["open_set_dist_ratio"],
        "nearest_known_class": res["nearest_known_class"],
        "epistemic_uncertainty": res["epistemic_uncertainty"],
        "predictive_entropy": res["predictive_entropy"],
        "dae_anomaly_score": res["dae_anomaly_score"],
        "dae_threshold": res["dae_threshold"],
        "dae_z_score": res["dae_z_score"],
        "dae_is_anomalous": res["dae_is_anomalous"],
        "segmentation_iou": res["segmentation_iou"],
        "segmentation_dice": res["segmentation_dice"],
        "anomalous_area_pct": res["anomalous_area_pct"],
        "forensic_region": res["forensic_region"],
        "metadata": res["metadata"],
        "visuals": {
            "spectrogram": np.round(arrs["spectrogram"], 3).tolist(),
            "reconstructed": np.round(arrs["reconstructed"], 3).tolist(),
            "residual": np.round(arrs["residual"], 3).tolist(),
            "gabor_complex": np.round(arrs["gabor_complex"], 3).tolist(),
            "seg_mask": np.round(arrs["seg_mask"], 3).tolist(),
            "seg_mask_step0": np.round(arrs["seg_mask_step0"], 3).tolist(),
            "gt_mask": np.round(arrs["gt_mask"], 3).tolist(),
            "attention_alpha": np.round(arrs["attention_alpha"], 4).tolist(),
            "frame_mse": np.round(arrs["frame_mse"], 5).tolist(),
            "freqs_hz": np.round(arrs["freqs_hz"], 1).tolist(),
            "times_sec": np.round(arrs["times_sec"], 3).tolist(),
        },
    }


WEB_INDEX_PATH = Path(__file__).resolve().parent.parent / "web" / "index.html"


@app.get("/", response_class=HTMLResponse)
def root_ui() -> HTMLResponse:
    if WEB_INDEX_PATH.exists():
        return HTMLResponse(WEB_INDEX_PATH.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>AegisNet API Running</h1><p>Visit <a href='/docs'>/docs</a> for OpenAPI explorer.</p>")


@app.get("/api/health")
def health() -> Dict[str, object]:
    model, summary = get_model_and_summary()
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "known_accuracy": summary.get("metrics", {}).get("known_class_accuracy"),
        "zero_day_auroc": summary.get("metrics", {}).get("zero_day_auroc"),
    }


@app.get("/api/metrics")
def metrics() -> Dict[str, object]:
    _, summary = get_model_and_summary()
    return summary


@app.get("/api/scenarios")
def scenarios() -> Dict[str, object]:
    return {
        "scenarios": [
            {"id": name, **SCENARIO_META[name]} for name in SCENARIO_NAMES.values()
        ]
    }


@app.get("/api/syllabus-map")
def syllabus_map() -> Dict[str, object]:
    return {"modules": SYLLABUS_MAP}


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest) -> Dict[str, object]:
    if req.scenario not in SCENARIO_META:
        raise HTTPException(status_code=400, detail=f"Invalid scenario '{req.scenario}'")
    model, _ = get_model_and_summary()
    rng = np.random.default_rng(req.seed)
    sample = simulate_telemetry(
        scenario=req.scenario,
        rng=rng,
        duration_sec=req.duration_sec,
        attack_intensity=req.attack_intensity,
        noise_level=req.noise_level,
    )
    res = model.analyze(sample, use_fft=req.use_fft)
    deliverable = generate_deliverable(res)
    return {
        "analysis": _serialize_analysis(res),
        "deliverable": deliverable,
    }


@app.post("/api/deliverable/export", response_class=PlainTextResponse)
def export_deliverable(req: AnalyzeRequest) -> str:
    if req.scenario not in SCENARIO_META:
        raise HTTPException(status_code=400, detail=f"Invalid scenario '{req.scenario}'")
    model, _ = get_model_and_summary()
    rng = np.random.default_rng(req.seed)
    sample = simulate_telemetry(
        scenario=req.scenario,
        rng=rng,
        duration_sec=req.duration_sec,
        attack_intensity=req.attack_intensity,
        noise_level=req.noise_level,
    )
    res = model.analyze(sample, use_fft=req.use_fft)
    deliverable = generate_deliverable(res)
    return str(deliverable["markdown_report"])
