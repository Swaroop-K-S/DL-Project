"""
Interactive CLI Demo for Live Engineering Viva / Capstone Presentations.

Usage:
  python3 -m aegisnet.cli --scenario zero_day_novel --duration 0.85 --out zero_day_report.md
  python3 -m aegisnet.cli --scenario stuxnet_sabotage --intensity 1.2
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from .deliverable_engine import generate_deliverable
from .model import AegisNetSystem, train_and_benchmark
from .physics_sim import SCENARIO_META, simulate_telemetry


def main() -> None:
    parser = argparse.ArgumentParser(description="AegisNet Live Cyber-Physical Forensics CLI")
    parser.add_argument("--scenario", choices=list(SCENARIO_META.keys()), default="zero_day_novel")
    parser.add_argument("--intensity", type=float, default=1.0, help="Attack signal intensity (0.2 - 2.0)")
    parser.add_argument("--noise", type=float, default=0.14, help="Sensor noise std (0.02 - 0.45)")
    parser.add_argument("--duration", type=float, default=0.65625, help="Variable recording duration in seconds")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="", help="Optional path to save Markdown Ethical Hacking Deliverable")
    args = parser.parse_args()

    art_dir = Path(__file__).resolve().parent.parent / "artifacts"
    ckpt = art_dir / "model_checkpoint.npz"
    if not ckpt.exists():
        print("Checkpoint not found; training AegisNet first...")
        train_and_benchmark(art_dir)

    model = AegisNetSystem.load(ckpt)
    rng = np.random.default_rng(args.seed)
    sample = simulate_telemetry(
        scenario=args.scenario,
        rng=rng,
        duration_sec=args.duration,
        attack_intensity=args.intensity,
        noise_level=args.noise,
    )
    res = model.analyze(sample, use_fft=True)
    deliv = generate_deliverable(res)

    print("=" * 72)
    print(f"AEGISNET FORENSIC VERDICT — {deliv['scenario_title']}")
    print("=" * 72)
    print(f"Asset                 : {deliv['asset']}")
    print(f"Capture Shape         : {sample.spectrogram.shape[0]} freq bins x {sample.spectrogram.shape[1]} frames ({args.duration:.2f}s)")
    print(f"Predicted Scenario    : {res['predicted_scenario']} (Confidence: {res['confidence']*100:.1f}%)")
    print(f"Zero-Day Novelty Flag : {'ACTIVE' if res['is_zero_day_alert'] else 'Inactive'} (Score: {res['zero_day_score']:.3f} | Open-Set Ratio: {res['open_set_dist_ratio']:.2f}x)")
    print(f"DAE Residual Z-Score  : {res['dae_z_score']:+.2f} sigma (MSE: {res['dae_anomaly_score']:.5f} vs thresh {res['dae_threshold']:.5f})")
    print(f"MC-Dropout Uncertainty: {res['epistemic_uncertainty']:.4f} (Entropy: {res['predictive_entropy']:.4f})")
    reg = res["forensic_region"]
    print(f"Segmented Region      : {reg['freq_range_hz'][0]:.0f}-{reg['freq_range_hz'][1]:.0f} Hz | {reg['time_window_sec'][0]:.3f}-{reg['time_window_sec'][1]:.3f} s ({res['anomalous_area_pct']:.1f}% area)")
    print(f"Bahdanau Peak Attn    : t = {reg['peak_attention_sec']:.3f} s (alpha = {reg['peak_attention_weight']:.4f})")
    rp = deliv["risk_prioritization"]
    print(f"Risk Prioritization   : {rp['composite_score']}/10 ({rp['severity_label']} — {rp['priority_tier']})")
    print("-" * 72)
    print("EXECUTIVE SUMMARY (MANAGEMENT VIEW):")
    print(deliv["executive_summary"]["plain_language_brief"])
    print("=" * 72)

    if args.out:
        out_path = Path(args.out)
        out_path.write_text(str(deliv["markdown_report"]), encoding="utf-8")
        print(f"Saved complete Ethical Hacking Deliverable -> {out_path.resolve()}")


if __name__ == "__main__":
    main()
