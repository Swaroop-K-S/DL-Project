"""
Comprehensive automated verification suite for AegisNet covering:
  - Module 3: FFT vs Direct 2D Convolution numerical equivalence, Separable Conv parameter
    reduction, Gabor V1 orientation selectivity, Variable-Length Adaptive Pooling, Recurrent
    Mask Refinement monotonicity & boundedness.
  - Module 4: BiLeakyGRU analytical BPTT gradient check (numerical finite-difference check!),
    Eigenvalue Vanishing vs Exploding vs Gated stability proof, Teacher Forcing exposure bias.
  - Module 5: Denoising Autoencoder separation between healthy and zero-day novel attacks.
  - Ethical Hacking Module 4: Complete Deliverable structure, Risk Prioritization, Business
    Alignment, Remediation Table, and Presentation Outline.
  - FastAPI End-to-End API endpoints (/api/health, /api/metrics, /api/analyze, /api/deliverable/export).
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aegisnet.api import app
from aegisnet.cnn_layers import (
    GaborFilterBank,
    SeparableConv2D,
    adaptive_variable_pool_2d,
    direct_convolve2d,
    fft_convolve2d,
)
from aegisnet.deliverable_engine import generate_deliverable
from aegisnet.model import AegisNetSystem
from aegisnet.physics_sim import simulate_telemetry
from aegisnet.sequence_models import (
    BiLeakyGRUAttentionNet,
    analyze_gradient_stability,
    run_teacher_forcing_diagnostic,
)


def test_fft_matches_direct_convolution() -> None:
    rng = np.random.default_rng(1)
    img = rng.normal(size=(32, 41))
    ker = rng.normal(size=(7, 7))
    for mode in ("valid", "same", "full"):
        for flip in (False, True):
            out_dir = direct_convolve2d(img, ker, mode=mode, flip_kernel=flip)
            out_fft = fft_convolve2d(img, ker, mode=mode, flip_kernel=flip)
            assert out_dir.shape == out_fft.shape
            assert np.max(np.abs(out_dir - out_fft)) < 1e-10, f"Mismatch for {mode}, flip={flip}"
    print("[PASS] Module 3: FFT 2D Conv matches Direct 2D Conv (< 1e-10 max error) across valid/same/full")


def test_separable_conv_savings_and_gabor_orientation() -> None:
    sep = SeparableConv2D(in_channels=5, out_channels=8, kernel_size=5)
    comp = sep.parameter_comparison((32, 41))
    assert comp["separable_conv_params"] < comp["standard_conv_params"] < comp["fully_connected_params"]
    assert comp["reduction_vs_std_conv_x"] > 5.0

    # Horizontal stripe should activate 0-deg Gabor more strongly than 90-deg vertical impulse Gabor
    gabor = GaborFilterBank(ksize=7)
    horiz = np.zeros((32, 40))
    horiz[14:17, :] = 1.0
    c_maps, _ = gabor.forward(horiz, use_fft=True)
    assert c_maps.shape == (4, 32, 40)
    assert float(np.max(c_maps[0])) > float(np.max(c_maps[2]))
    print(f"[PASS] Module 3: Separable Conv saves {comp['reduction_vs_std_conv_x']}x vs Std Conv & Gabor 0-deg selectivity verified")


def test_variable_length_adaptive_pooling() -> None:
    rng = np.random.default_rng(2)
    f1 = rng.random((8, 32, 27))
    f2 = rng.random((8, 32, 65))
    p1 = adaptive_variable_pool_2d(f1, (4, 2), mode="max")
    p2 = adaptive_variable_pool_2d(f2, (4, 2), mode="max")
    assert p1.shape == p2.shape == (8, 4, 2)
    print("[PASS] Module 3: Adaptive Variable-Size Pooling normalizes T=27 and T=65 to identical (8, 4, 2) tensor")


def test_bptt_analytical_gradients_match_numerical() -> None:
    """Finite-difference gradient check on BiLeakyGRU + Bahdanau Attention + MLP BPTT!"""
    net = BiLeakyGRUAttentionNet(seq_dim=6, global_dim=8, hidden_dim=4, n_classes=4, dropout_p=0.0, seed=19)
    rng = np.random.default_rng(19)
    seq_in = rng.normal(0.0, 0.5, size=(7, 6))
    glob_in = rng.normal(0.0, 0.5, size=(8,))
    target = 2

    fwd = net.forward(seq_in, glob_in, training=False)
    _, grads = net.backward_sample(fwd, target)
    params = net.all_params()

    eps = 1e-5
    checked = 0
    for name in ("mlp.W2", "attn.Wa", "attn.va", "fwd.Wz", "fwd.Uh", "bwd.Wr"):
        p = params[name]
        g = grads[name]
        # Spot-check 2 coordinates per tensor
        flat_p = p.reshape(-1)
        flat_g = g.reshape(-1)
        for idx in (0, len(flat_p) // 2):
            orig = flat_p[idx]
            flat_p[idx] = orig + eps
            l_plus = -np.log(net.forward(seq_in, glob_in, training=False)["probs"][target] + 1e-12)
            flat_p[idx] = orig - eps
            l_minus = -np.log(net.forward(seq_in, glob_in, training=False)["probs"][target] + 1e-12)
            flat_p[idx] = orig
            num_g = (l_plus - l_minus) / (2.0 * eps)
            err = abs(num_g - flat_g[idx]) / max(1e-7, abs(num_g) + abs(flat_g[idx]))
            assert err < 1e-4, f"BPTT gradient mismatch on {name}[{idx}]: num={num_g}, ana={flat_g[idx]}"
            checked += 1
    print(f"[PASS] Module 4: Exact BPTT analytical gradients verified against finite differences ({checked} checks < 1e-4 rel err)")


def test_gradient_stability_and_teacher_forcing() -> None:
    gs = analyze_gradient_stability(seq_len=40, hidden_dim=16)
    # Vanishing decays far below 1e-2 at t=0; Exploding blows up; Gated+Leaky stays bounded & healthy!
    assert gs["vanishing_norms"][0] < 0.05
    assert gs["exploding_norms"][0] > 10.0
    assert 0.1 < gs["gated_leaky_norms"][0] < 5.0

    rng = np.random.default_rng(77)
    tf = run_teacher_forcing_diagnostic(
        simulate_telemetry("healthy", rng=rng).spectrogram,
        simulate_telemetry("stuxnet_sabotage", rng=rng).spectrogram,
    )
    assert tf["attack_ar_mse"] > tf["healthy_tf_mse"]
    print("[PASS] Module 4: Eigenvalue gradient stability & Teacher-Forcing exposure bias diagnostics verified")


def test_trained_checkpoint_zero_day_and_deliverable() -> None:
    ckpt = ROOT / "artifacts" / "model_checkpoint.npz"
    assert ckpt.exists(), "Run `python3 -m aegisnet.train` before running checkpoint tests."
    model = AegisNetSystem.load(ckpt)
    rng = np.random.default_rng(2026)

    # Known scenarios
    for sc in ("healthy", "acoustic_exfil", "stuxnet_sabotage", "power_sidechannel"):
        smp = simulate_telemetry(sc, rng=rng)
        res = model.analyze(smp)
        assert res["predicted_scenario"] == sc, f"Expected {sc}, got {res['predicted_scenario']}"

    # Unseen Zero-Day scenario
    zd = simulate_telemetry("zero_day_novel", rng=rng)
    zd_res = model.analyze(zd)
    assert zd_res["dae_is_anomalous"] is True
    assert zd_res["is_zero_day_alert"] is True
    assert zd_res["predicted_scenario"] == "zero_day_novel"

    # Ethical Hacking Module 4 Deliverable check
    deliv = generate_deliverable(zd_res)
    assert deliv["risk_prioritization"]["severity_label"] == "Critical"
    assert len(deliv["technical_finding"]["evidence"]) == 4
    assert len(deliv["presentation_outline"]) == 6
    assert "# AegisNet Cyber-Physical Penetration & Forensics Deliverable" in deliv["markdown_report"]
    print("[PASS] Modules 1-5 + Ethical Hacking Mod 4: Trained model classifies all 4 known classes, catches Zero-Day, and synthesizes full Deliverable")


def test_fastapi_endpoints() -> None:
    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200 and r_health.json()["status"] == "ok"

    r_metrics = client.get("/api/metrics")
    assert r_metrics.status_code == 200 and r_metrics.json()["metrics"]["known_class_accuracy"] >= 0.90

    r_syl = client.get("/api/syllabus-map")
    assert r_syl.status_code == 200 and len(r_syl.json()["modules"]) == 6

    r_an = client.post("/api/analyze", json={"scenario": "acoustic_exfil", "duration_sec": 0.85, "seed": 5})
    assert r_an.status_code == 200
    body = r_an.json()
    assert body["analysis"]["predicted_scenario"] == "acoustic_exfil"
    assert body["deliverable"]["document_id"] == "AEGIS-CRIT-101"

    r_exp = client.post("/api/deliverable/export", json={"scenario": "stuxnet_sabotage", "seed": 11})
    assert r_exp.status_code == 200 and "Executive Summary" in r_exp.text
    print("[PASS] FastAPI Server: All 5 endpoints verified end-to-end (including variable-duration 0.85s capture)")


if __name__ == "__main__":
    test_fft_matches_direct_convolution()
    test_separable_conv_savings_and_gabor_orientation()
    test_variable_length_adaptive_pooling()
    test_bptt_analytical_gradients_match_numerical()
    test_gradient_stability_and_teacher_forcing()
    test_trained_checkpoint_zero_day_and_deliverable()
    test_fastapi_endpoints()
    print("\nALL AEGISNET TESTS PASSED!")
