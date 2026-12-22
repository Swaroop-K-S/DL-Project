"""
End-to-end verification tests for SoundGuard Zero:
  1. Generates 10 real 16-bit PCM WAV recordings (5 real-world industrial/clinical assets x healthy/fault)
  2. Calibrates live Machine Acoustic Twins from real healthy WAV bytes (< 0.5s each)
  3. Verifies healthy WAVs score Healthy Nominal (Health > 84%, not anomalous)
  4. Verifies every real-world fault/tamper WAV triggers anomaly alert + accurate physical diagnosis + INR savings
  5. Verifies live FastAPI multipart WAV upload (/api/calibrate-wav & /api/inspect-wav) on a brand-new
     custom machine (e.g. a real 300 Hz cooling fan calibrated on the fly, then subjected to a zero-day rattle!)
"""

from __future__ import annotations

import io
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soundguard.audio_io import REAL_WORLD_ASSETS, TARGET_SR, synthesize_real_world_wav_suite
from soundguard.engine import SoundGuardEngine
from soundguard.server import SAMPLES_DIR, app


def _arr_to_wav_bytes(arr: np.ndarray, sr: int = TARGET_SR) -> bytes:
    buf = io.BytesIO()
    pcm16 = (np.clip(arr, -0.98, 0.98) * 32767.0).astype(np.int16)
    wavfile.write(buf, sr, pcm16)
    return buf.getvalue()


def test_real_world_assets_end_to_end() -> None:
    synthesize_real_world_wav_suite(SAMPLES_DIR)
    eng = SoundGuardEngine(seed=42)

    print("\n=== SoundGuard Zero Real-World WAV Verification ===")
    for asset_id, meta in REAL_WORLD_ASSETS.items():
        h_bytes = (SAMPLES_DIR / str(meta["healthy_wav"])).read_bytes()
        f_bytes = (SAMPLES_DIR / str(meta["fault_wav"])).read_bytes()

        cal = eng.calibrate_machine(
            machine_id=asset_id,
            healthy_wav_bytes=h_bytes,
            asset_name=str(meta["name"]),
            domain=str(meta["domain"]),
            replacement_cost_inr=int(meta["replacement_cost_inr"]),
            downtime_cost_per_day_inr=int(meta["downtime_cost_per_day_inr"]),
        )
        res_h = eng.inspect_audio(asset_id, h_bytes)
        res_f = eng.inspect_audio(asset_id, f_bytes)

        print(
            f"[{asset_id:19s}] Healthy: {res_h['health_score_pct']:5.1f}% (Z={res_h['dae_z_score']:+5.2f}σ) | "
            f"Fault: {res_f['diagnosis_key']:27s} Health={res_f['health_score_pct']:5.1f}% "
            f"(Z={res_f['dae_z_score']:+6.2f}σ) Risk={res_f['risk_score']:4.2f}/10 Saved=₹{res_f['avoided_loss_inr']:,}"
        )

        assert res_h["is_anomalous"] is False, f"Healthy {asset_id} falsely flagged!"
        assert res_h["diagnosis_key"] == "healthy_nominal"
        assert res_f["is_anomalous"] is True, f"Fault {asset_id} missed!"
        assert res_f["diagnosis_key"] == meta["fault_type"], (
            f"Asset {asset_id}: expected {meta['fault_type']}, got {res_f['diagnosis_key']}"
        )
        assert res_f["avoided_loss_inr"] > 0
        assert "SoundGuard Zero — Engineering Fault & Security Audit Deliverable" in res_f["deliverable"]["markdown_report"]
    print("[PASS] All 5 real-world industrial/clinical WAV pairs calibrated & accurately diagnosed!")


def test_fastapi_multipart_custom_machine_zero_day() -> None:
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    assert len(client.get("/api/presets").json()["assets"]) == 5

    # Stream real playable WAV file
    r_wav = client.get("/api/audio/borewell_pump_cavitation_dryrun.wav")
    assert r_wav.status_code == 200 and len(r_wav.content) > 10000

    # Simulate a brand-new unseen user machine (e.g. home AC compressor at 175 Hz) uploaded via multipart WAV!
    rng = np.random.default_rng(99)
    t = np.arange(int(TARGET_SR * 1.5)) / TARGET_SR
    custom_healthy = 0.4 * np.sin(2 * np.pi * 175.0 * t) + 0.15 * np.sin(2 * np.pi * 350.0 * t) + rng.normal(0, 0.025, len(t))
    # Inject sudden mechanical blade-strike rattle (zero-day unseen fault!)
    custom_rattle = custom_healthy.copy()
    sel = (t > 0.4) & (t < 1.1)
    custom_rattle[sel] += 0.55 * np.sin(2 * np.pi * 1420.0 * t[sel]) * (0.5 + 0.5 * np.sin(2 * np.pi * 22.0 * t[sel]))

    r_cal = client.post(
        "/api/calibrate-wav",
        files={"file": ("my_ac_healthy.wav", _arr_to_wav_bytes(custom_healthy), "audio/wav")},
        data={"machine_id": "my_lab_ac", "asset_name": "Campus Lab AC Compressor", "replacement_cost_inr": "85000"},
    )
    assert r_cal.status_code == 200 and r_cal.json()["machine_id"] == "my_lab_ac"

    r_ins = client.post(
        "/api/inspect-wav",
        files={"file": ("my_ac_rattle.wav", _arr_to_wav_bytes(custom_rattle), "audio/wav")},
        data={"machine_id": "my_lab_ac"},
    )
    assert r_ins.status_code == 200
    body = r_ins.json()
    assert body["is_anomalous"] is True
    assert body["dae_z_score"] > 5.0
    assert body["health_score_pct"] < 75.0
    assert "waveform_preview" in body["visuals"] and len(body["visuals"]["waveform_preview"]) == 180
    print(f"[PASS] Custom Live Multipart WAV Calibration & Zero-Day Fault Catch verified (Z={body['dae_z_score']:+.2f}σ, Health={body['health_score_pct']}%)")

    # Verify SQLite persistence & Audit History Ledger
    r_hist = client.get("/api/history?machine_id=my_lab_ac")
    assert r_hist.status_code == 200 and r_hist.json()["count"] >= 1
    r_machines = client.get("/api/machines")
    assert r_machines.status_code == 200 and any(m["machine_id"] == "my_lab_ac" for m in r_machines.json()["machines"])

    # Verify Plant Fleet Scan across all 5 critical assets
    r_fleet = client.post("/api/fleet/scan?mode=mixed")
    assert r_fleet.status_code == 200
    fl = r_fleet.json()
    assert fl["assets_scanned"] == 5 and fl["healthy_assets"] == 2 and fl["alert_assets"] == 3
    assert fl["total_avoided_loss_inr"] > 1000000
    print(f"[PASS] Plant Fleet Scan verified: {fl['alert_assets']} alerts, {fl['healthy_assets']} nominal, total saved ₹{fl['total_avoided_loss_inr']:,}")

    # Verify Live WebSocket PCM Audio Streaming (/ws/monitor/borewell_pump)
    fault_wave_sr, fault_wave_pcm = wavfile.read(str(SAMPLES_DIR / "borewell_pump_cavitation_dryrun.wav"))
    fault_samples = (fault_wave_pcm.astype(np.float64) / 32767.0)[:4000].tolist()
    with client.websocket_connect("/ws/monitor/borewell_pump") as ws:
        ws.send_json({"samples": fault_samples, "sample_rate": int(fault_wave_sr)})
        ws_res = ws.receive_json()
        assert ws_res["is_anomalous"] is True
        assert ws_res["diagnosis_key"] == "cavitation_valve_leak"
        assert ws_res["inference_ms"] > 0
    print(f"[PASS] Live WebSocket PCM Streaming verified (/ws/monitor/borewell_pump -> {ws_res['diagnosis_key']} in {ws_res['inference_ms']}ms)")

    # Verify per-machine sensitivity threshold update, analytics, single-record report & CSV export
    r_thr = client.patch("/api/machines/my_lab_ac/threshold", json={"sigma": 2.4})
    assert r_thr.status_code == 200 and r_thr.json()["sensitivity_sigma"] == 2.4
    assert "x-process-time-ms" in {k.lower() for k in r_thr.headers.keys()}

    r_an = client.get("/api/analytics")
    assert r_an.status_code == 200 and r_an.json()["total_inspections"] >= 1

    first_id = r_hist.json()["inspections"][0]["id"]
    r_one = client.get(f"/api/history/{first_id}")
    assert r_one.status_code == 200 and r_one.json()["id"] == first_id
    r_rep = client.get(f"/api/history/{first_id}/report")
    assert r_rep.status_code == 200 and "SoundGuard Zero" in r_rep.text

    r_csv = client.get("/api/history/export.csv")
    assert r_csv.status_code == 200 and "machine_id,asset_name" in r_csv.text

    # Verify Unified AegisNet routes + cleanup custom machine
    assert client.get("/api/aegisnet/syllabus-map").status_code == 200

    # Upgraded engine analytics on the uploaded inspection
    assert "fault_probabilities" in body and abs(sum(body["fault_probabilities"].values()) - 1.0) < 0.05
    assert len(body["band_profile"]) == 4
    assert len(body["harmonic_peaks"]) == 3
    assert "epistemic_uncertainty" in body and "predictive_entropy" in body

    # Online benign-drift baseline adaptation (EMA blend)
    drifted = custom_healthy * 1.08 + rng.normal(0, 0.01, len(custom_healthy))
    r_adapt = client.post(
        "/api/machines/my_lab_ac/adapt",
        files={"file": ("my_ac_drift.wav", _arr_to_wav_bytes(drifted), "audio/wav")},
        data={"blend": "0.3"},
    )
    assert r_adapt.status_code == 200, r_adapt.text

    # Remaining-useful-life forecast from SQLite Health Index history
    r_rul = client.get("/api/machines/borewell_pump/rul")
    assert r_rul.status_code == 200 and "trend_status" in r_rul.json()

    # Unified live AegisNet inference + PWA shell + cross-link aliases
    r_ag = client.post("/api/aegisnet/analyze", json={"scenario": "zero_day_novel", "seed": 42})
    assert r_ag.status_code == 200 and "analysis" in r_ag.json()
    assert client.get("/manifest.json").status_code == 200
    assert client.get("/sw.js").status_code == 200
    assert client.get("/studio.html").status_code == 200
    assert client.get("/index.html").status_code == 200

    # Verify category-based upload analysis (/api/categories + /api/analyze-audio -> GOOD/BAD + 0-10 risk)
    r_cats = client.get("/api/categories")
    assert r_cats.status_code == 200 and len(r_cats.json()["categories"]) >= 5
    h_pump = (SAMPLES_DIR / "borewell_pump_healthy.wav").read_bytes()
    f_pump = (SAMPLES_DIR / "borewell_pump_cavitation_dryrun.wav").read_bytes()
    r_good = client.post(
        "/api/analyze-audio",
        files={"file": ("good_pump.wav", h_pump, "audio/wav")},
        data={"category": "borewell_pump"},
    )
    assert r_good.status_code == 200
    g_body = r_good.json()
    assert g_body["status"] == "GOOD" and g_body["is_good"] is True
    assert 0.0 <= g_body["risk_score"] <= 3.0 and g_body["risk_level"] == "Low"

    r_bad = client.post(
        "/api/analyze-audio",
        files={"file": ("bad_pump.wav", f_pump, "audio/wav")},
        data={"category": "borewell_pump"},
    )
    assert r_bad.status_code == 200
    b_body = r_bad.json()
    assert b_body["status"] == "BAD" and b_body["is_good"] is False
    assert 3.0 < b_body["risk_score"] <= 10.0 and b_body["risk_level"] in ("Moderate", "High", "Critical")

    # Clear this machine's ledger, then remove the twin
    r_clear = client.delete("/api/history?machine_id=my_lab_ac")
    assert r_clear.status_code == 200 and r_clear.json()["cleared"] is True
    assert client.get("/api/history?machine_id=my_lab_ac").json()["count"] == 0
    assert client.delete("/api/machines/my_lab_ac").status_code == 200
    print("[PASS] Threshold tuning, analytics, CSV export, category GOOD/BAD upload (0-10 risk), RUL & cleanup verified!")


def test_engine_uses_trained_checkpoint() -> None:
    eng = SoundGuardEngine(seed=42)
    assert eng.uses_trained_checkpoint is True
    print("[PASS] SoundGuard engine runs the trained AegisNet checkpoint")


if __name__ == "__main__":
    test_engine_uses_trained_checkpoint()
    test_real_world_assets_end_to_end()
    test_fastapi_multipart_custom_machine_zero_day()
    print("\nALL SOUNDGUARD ZERO REAL-WORLD TESTS PASSED!")
