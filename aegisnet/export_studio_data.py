"""
Exports real trained AegisNet inference snapshots across all 5 cyber-physical scenarios
(plus real benchmarks & Ethical Hacking deliverables) for the standalone interactive Studio.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from .api import SYLLABUS_MAP, _serialize_analysis
from .deliverable_engine import generate_deliverable
from .model import AegisNetSystem
from .physics_sim import SCENARIO_NAMES, simulate_telemetry


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    art = root / "artifacts"
    model = AegisNetSystem.load(art / "model_checkpoint.npz")
    with open(art / "evaluation_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    scenarios_data = {}
    for idx, sc in SCENARIO_NAMES.items():
        rng = np.random.default_rng(100 + idx)
        # Include nominal + variable-duration examples
        sample = simulate_telemetry(scenario=sc, rng=rng, attack_intensity=1.0, noise_level=0.13)
        res = model.analyze(sample, use_fft=True)
        deliv = generate_deliverable(res)
        scenarios_data[sc] = {
            "analysis": _serialize_analysis(res),
            "deliverable": deliv,
        }

    bundle = {
        "summary": summary,
        "syllabus_map": SYLLABUS_MAP,
        "scenarios": scenarios_data,
    }
    out_path = art / "studio_bundle.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, separators=(",", ":"))
    print(f"Exported studio bundle ({out_path.stat().st_size / 1024:.1f} KB) -> {out_path}")


if __name__ == "__main__":
    main()
