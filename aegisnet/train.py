"""CLI entrypoint to train AegisNet and print full syllabus benchmark metrics."""

from __future__ import annotations

import json
from pathlib import Path

from .model import train_and_benchmark


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "artifacts"
    print("Training AegisNet (Modules 1-5 Deep Learning + Zero-Day DAE)...")
    summary = train_and_benchmark(out_dir)
    m = summary["metrics"]
    print("\n=== AegisNet Evaluation Summary ===")
    print(f"Known-Class Accuracy      : {m['known_class_accuracy'] * 100:.2f}%")
    print(f"Known-Class Macro-F1      : {m['known_class_macro_f1'] * 100:.2f}%")
    print(f"Zero-Day Open-Set AUROC   : {m['zero_day_auroc']:.4f}")
    print(f"Zero-Day Alert Recall     : {m['zero_day_recall'] * 100:.2f}%")
    print(f"Zero-Day DAE Anomaly Rate : {m['zero_day_dae_detection_rate'] * 100:.2f}%")
    print(f"DAE Healthy vs Attack AUC : {m['dae_healthy_vs_attack_auroc']:.4f}")
    print(f"Segmentation Dice (Known) : {m['mean_known_segmentation_dice']:.4f}")
    print(f"Segmentation Dice (0-Day) : {m['mean_zero_day_segmentation_dice']:.4f}")
    print(f"Variable-Length Accuracy  : {json.dumps(summary['module3_variable_length'])}")
    print(f"Saved checkpoint & report -> {out_dir}")


if __name__ == "__main__":
    main()
