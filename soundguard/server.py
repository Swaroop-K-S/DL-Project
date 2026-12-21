"""
SoundGuard Zero — Unified Full-Stack FastAPI Server.

Serves BOTH SoundGuard Zero (Real-World WAV/Mic Guard) AND AegisNet Research Lab
on one unified server with SQLite persistence, twin checkpointing, Fleet Scan, and
real-time WebSocket live audio monitoring!

Endpoints:
  GET    /                             - SoundGuard Zero Interactive UI
  GET    /studio                       - AegisNet Research Forensics Studio UI
  GET    /api/health                   - Server, SQLite, and calibrated twins status
  GET    /api/presets                  - 5 real-world industrial/clinical assets + WAV metadata
  GET    /api/audio/{filename}         - Stream playable 16-bit PCM WAV sample
  GET    /api/machines                 - List all persisted calibrated Machine Acoustic Twins
  DELETE /api/machines/{machine_id}    - Delete a custom calibrated twin
  GET    /api/history                  - Full SQLite inspection & audit history ledger
  POST   /api/presets/{asset_id}/run   - Inspect preset asset (mode=fault|healthy)
  POST   /api/fleet/scan               - Scan ALL 5 critical assets -> plant-wide risk & INR summary
  POST   /api/calibrate-wav            - Upload ANY real healthy .wav -> train & persist Twin live
  POST   /api/inspect-wav              - Upload ANY real .wav -> detect faults + log Deliverable
  POST   /api/report/download          - Download Markdown Ethical Hacking & Maintenance Deliverable
  WS     /ws/monitor/{machine_id}      - Live WebSocket PCM stream for real-time microphone monitoring
  GET    /api/aegisnet/metrics         - Full trained AegisNet evaluation metrics & benchmarks
  GET    /api/aegisnet/syllabus-map    - Complete Uploaded + Predicted 6-module engineering syllabus map
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse

from aegisnet.api import SYLLABUS_MAP, get_model_and_summary
from .audio_io import REAL_WORLD_ASSETS, TARGET_SR, synthesize_real_world_wav_suite
from .engine import SoundGuardEngine
from .storage import SoundGuardStore


ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT_DIR / "real_samples"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
APP_HTML_PATH = ROOT_DIR / "web" / "soundguard.html"
STUDIO_HTML_PATH = ROOT_DIR / "web" / "index.html"

app = FastAPI(
    title="SoundGuard Zero — Unified Acoustic Forensics & AegisNet Platform",
    version="0.0.0",
    description="Zero-shot acoustic fault & covert-tamper guard with SQLite persistence, live WebSockets, fleet scanning, and AegisNet DL Modules 1-5 + Ethical Hacking Mod 4.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_ENGINE: Optional[SoundGuardEngine] = None
_STORE: Optional[SoundGuardStore] = None


def get_store_and_engine() -> tuple[SoundGuardStore, SoundGuardEngine]:
    global _ENGINE, _STORE
    if _STORE is None:
        _STORE = SoundGuardStore(
            db_path=ARTIFACTS_DIR / "soundguard.db",
            twins_dir=ARTIFACTS_DIR / "twins",
        )
    if _ENGINE is None:
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        if not (SAMPLES_DIR / "borewell_pump_healthy.wav").exists():
            synthesize_real_world_wav_suite(SAMPLES_DIR)
        eng = SoundGuardEngine(seed=42, store=_STORE)
        # Ensure all 5 default real-world assets are calibrated & persisted
        for asset_id, meta in REAL_WORLD_ASSETS.items():
            if asset_id not in eng.twins:
                wav_bytes = (SAMPLES_DIR / str(meta["healthy_wav"])).read_bytes()
                eng.calibrate_machine(
                    machine_id=asset_id,
                    healthy_wav_bytes=wav_bytes,
                    asset_name=str(meta["name"]),
                    domain=str(meta["domain"]),
                    replacement_cost_inr=int(meta["replacement_cost_inr"]),
                    downtime_cost_per_day_inr=int(meta["downtime_cost_per_day_inr"]),
                )
        _ENGINE = eng
    return _STORE, _ENGINE


STANDALONE_THEME_CSS = """
<link rel="icon" href="/favicon.ico" type="image/svg+xml" />
<style id="standalone-theme-tokens">
  :root {
    --background: #0b1120;
    --content: #0f172a;
    --card: #131c31;
    --sidebar: #0f172a;
    --border: #24324d;
    --card-border: #24324d;
    --foreground: #f1f5f9;
    --muted-foreground: #94a3b8;
    --placeholder: #64748b;
    --code-foreground: #7dd3fc;
    --primary: #38bdf8;
    --primary-foreground: #082f49;
    --secondary: #1e293b;
    --secondary-foreground: #e2e8f0;
    --accent: #0ea5e9;
    --link: #38bdf8;
    --success: #22c55e;
    --warning: #f59e0b;
    --error: #f43f5e;
    --chart-1: #38bdf8;
    --chart-2: #22c55e;
    --chart-3: #f59e0b;
    --chart-4: #f43f5e;
  }
  body { font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif; }
</style>
"""


def _inject_standalone_theme(html: str) -> str:
    if 'id="standalone-theme-tokens"' in html:
        return html
    return html.replace("</head>", STANDALONE_THEME_CSS + "\n</head>", 1)


@app.get("/favicon.ico")
def favicon() -> HTMLResponse:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        '<rect width="32" height="32" rx="8" fill="#0b1120"/>'
        '<path d="M5 16h4l3-8 4 16 3-10 3 2h5" fill="none" stroke="#38bdf8" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )
    return HTMLResponse(content=svg, media_type="image/svg+xml")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if APP_HTML_PATH.exists():
        return HTMLResponse(_inject_standalone_theme(APP_HTML_PATH.read_text(encoding="utf-8")))
    return HTMLResponse("<h1>SoundGuard Zero API</h1><p>Open <a href='/docs'>/docs</a>.</p>")


@app.get("/studio", response_class=HTMLResponse)
def studio_ui() -> HTMLResponse:
    if STUDIO_HTML_PATH.exists():
        return HTMLResponse(_inject_standalone_theme(STUDIO_HTML_PATH.read_text(encoding="utf-8")))
    return HTMLResponse("<h1>AegisNet Studio</h1><p>Studio HTML not found.</p>")


@app.get("/api/health")
def health() -> Dict[str, object]:
    store, eng = get_store_and_engine()
    return {
        "status": "ok",
        "stage": "dev",
        "persistence": "sqlite+npz",
        "calibrated_machines": list(eng.twins.keys()),
        "total_inspections": len(store.list_history(limit=1000)),
    }


@app.get("/api/presets")
def list_presets() -> Dict[str, object]:
    get_store_and_engine()
    return {"assets": [{"id": aid, **meta} for aid, meta in REAL_WORLD_ASSETS.items()]}


import time as _time
from fastapi import Request
from pydantic import BaseModel, Field


class ThresholdUpdate(BaseModel):
    sigma: float = Field(default=3.2, ge=1.8, le=5.5, description="Standard-deviation anomaly cutoff multiplier")


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    t0 = _time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (_time.perf_counter() - t0) * 1000.0
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


@app.get("/api/machines")
def list_machines() -> Dict[str, object]:
    store, _ = get_store_and_engine()
    return {"machines": store.list_machines_meta()}


@app.patch("/api/machines/{machine_id}/threshold")
def update_machine_threshold(machine_id: str, body: ThresholdUpdate) -> Dict[str, object]:
    _, eng = get_store_and_engine()
    if machine_id not in eng.twins:
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not found.")
    return eng.set_sensitivity(machine_id=machine_id, sigma=body.sigma)


@app.delete("/api/machines/{machine_id}")
def delete_machine(machine_id: str) -> Dict[str, object]:
    if machine_id in REAL_WORLD_ASSETS:
        raise HTTPException(status_code=400, detail="Built-in preset assets cannot be deleted.")
    store, eng = get_store_and_engine()
    eng.twins.pop(machine_id, None)
    removed = store.delete_twin(machine_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not found.")
    return {"deleted": True, "machine_id": machine_id}


@app.get("/api/analytics")
def get_analytics() -> Dict[str, object]:
    store, _ = get_store_and_engine()
    return store.get_analytics()


@app.get("/api/history")
def inspection_history(
    limit: int = Query(default=25, ge=1, le=200),
    machine_id: Optional[str] = Query(default=None),
) -> Dict[str, object]:
    store, _ = get_store_and_engine()
    rows = store.list_history(limit=limit, machine_id=machine_id)
    return {"count": len(rows), "inspections": rows}


@app.get("/api/history/export.csv", response_class=PlainTextResponse)
def export_history_csv(limit: int = Query(default=200, ge=1, le=1000)) -> PlainTextResponse:
    store, _ = get_store_and_engine()
    csv_text = store.export_history_csv(limit=limit)
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="soundguard_audit_history.csv"'},
    )


@app.get("/api/history/{inspection_id}")
def get_single_inspection(inspection_id: int) -> Dict[str, object]:
    store, _ = get_store_and_engine()
    item = store.get_inspection(inspection_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Inspection #{inspection_id} not found.")
    return item


@app.get("/api/history/{inspection_id}/report", response_class=PlainTextResponse)
def get_single_inspection_report(inspection_id: int) -> PlainTextResponse:
    store, _ = get_store_and_engine()
    item = store.get_inspection(inspection_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Inspection #{inspection_id} not found.")
    return PlainTextResponse(
        content=str(item["markdown_report"]),
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{item["document_id"]}_Deliverable.md"'},
    )


@app.get("/api/audio/{filename}")
def stream_audio(filename: str) -> FileResponse:
    get_store_and_engine()
    safe_name = Path(filename).name
    fpath = SAMPLES_DIR / safe_name
    if not fpath.exists() or fpath.suffix.lower() != ".wav":
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(fpath, media_type="audio/wav", filename=safe_name)


@app.post("/api/presets/{asset_id}/run")
def run_preset(asset_id: str, mode: str = "fault") -> Dict[str, object]:
    if asset_id not in REAL_WORLD_ASSETS:
        raise HTTPException(status_code=404, detail=f"Unknown asset preset '{asset_id}'")
    _, eng = get_store_and_engine()
    meta = REAL_WORLD_ASSETS[asset_id]
    fname = meta["healthy_wav"] if mode == "healthy" else meta["fault_wav"]
    wav_bytes = (SAMPLES_DIR / str(fname)).read_bytes()
    return eng.inspect_audio(asset_id, wav_bytes, source=f"preset_{mode}")


@app.post("/api/fleet/scan")
def fleet_scan(mode: str = "mixed") -> Dict[str, object]:
    """
    Runs a live plant-wide acoustic health & security scan across all 5 critical assets.
    mode='all_fault' inspects every fault WAV; mode='mixed' simulates a realistic plant snapshot
    (2 nominal + 3 active alerts); mode='all_healthy' verifies baseline plant health.
    """
    _, eng = get_store_and_engine()
    results = []
    total_saved = 0
    critical_count = 0
    healthy_count = 0
    healthy_set = {"ev_motor", "oxygen_concentrator"} if mode == "mixed" else (set(REAL_WORLD_ASSETS.keys()) if mode == "all_healthy" else set())

    for asset_id, meta in REAL_WORLD_ASSETS.items():
        use_healthy = asset_id in healthy_set
        fname = meta["healthy_wav"] if use_healthy else meta["fault_wav"]
        wav_bytes = (SAMPLES_DIR / str(fname)).read_bytes()
        res = eng.inspect_audio(asset_id, wav_bytes, source=f"fleet_{mode}")
        total_saved += int(res["avoided_loss_inr"])
        if res["is_anomalous"]:
            critical_count += 1
        else:
            healthy_count += 1
        results.append({
            "machine_id": asset_id,
            "asset_name": res["asset_name"],
            "domain": res["domain"],
            "diagnosis_key": res["diagnosis_key"],
            "diagnosis_title": res["diagnosis_title"],
            "is_anomalous": res["is_anomalous"],
            "health_score_pct": res["health_score_pct"],
            "dae_z_score": res["dae_z_score"],
            "risk_score": res["risk_score"],
            "severity": res["severity"],
            "priority_tier": res["priority_tier"],
            "avoided_loss_inr": res["avoided_loss_inr"],
            "inference_ms": res["inference_ms"],
        })

    mean_health = round(sum(r["health_score_pct"] for r in results) / max(len(results), 1), 1)
    return {
        "mode": mode,
        "plant_health_pct": mean_health,
        "assets_scanned": len(results),
        "healthy_assets": healthy_count,
        "alert_assets": critical_count,
        "total_avoided_loss_inr": total_saved,
        "results": results,
    }


@app.post("/api/calibrate-wav")
async def calibrate_wav(
    file: UploadFile = File(...),
    machine_id: str = Form(default="custom_machine"),
    asset_name: str = Form(default="My Monitored Machine"),
    domain: str = Form(default="Field Operations"),
    replacement_cost_inr: int = Form(default=150000),
    downtime_cost_per_day_inr: int = Form(default=25000),
) -> Dict[str, object]:
    raw = await file.read()
    if len(raw) < 64:
        raise HTTPException(status_code=400, detail="Uploaded WAV file is too small or empty.")
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="WAV file exceeds 15 MB limit.")
    _, eng = get_store_and_engine()
    try:
        return eng.calibrate_machine(
            machine_id=machine_id,
            healthy_wav_bytes=raw,
            asset_name=asset_name,
            domain=domain,
            replacement_cost_inr=replacement_cost_inr,
            downtime_cost_per_day_inr=downtime_cost_per_day_inr,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse WAV audio: {exc}") from exc


@app.post("/api/inspect-wav")
async def inspect_wav(
    file: UploadFile = File(...),
    machine_id: str = Form(default="custom_machine"),
) -> Dict[str, object]:
    raw = await file.read()
    if len(raw) < 64:
        raise HTTPException(status_code=400, detail="Uploaded WAV file is too small or empty.")
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="WAV file exceeds 15 MB limit.")
    _, eng = get_store_and_engine()
    if machine_id not in eng.twins:
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not calibrated. Call /api/calibrate-wav first.")
    try:
        return eng.inspect_audio(machine_id, raw, source="wav_upload")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to analyze WAV audio: {exc}") from exc


@app.post("/api/report/download", response_class=PlainTextResponse)
async def download_report(
    file: UploadFile = File(...),
    machine_id: str = Form(default="borewell_pump"),
) -> str:
    raw = await file.read()
    _, eng = get_store_and_engine()
    if machine_id not in eng.twins:
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not calibrated.")
    res = eng.inspect_audio(machine_id, raw, source="report_download")
    return str(res["deliverable"]["markdown_report"])


@app.websocket("/ws/monitor/{machine_id}")
async def ws_live_monitor(websocket: WebSocket, machine_id: str) -> None:
    """
    Real-Time WebSocket Monitoring Endpoint:
    Accepts JSON payloads `{ "samples": [float, ...], "sample_rate": 8000 }` from the browser
    microphone ring buffer and streams back sub-50ms AegisNet diagnostic frames!
    """
    await websocket.accept()
    _, eng = get_store_and_engine()
    if machine_id not in eng.twins:
        await websocket.send_json({"error": f"Machine '{machine_id}' is not calibrated."})
        await websocket.close(code=1008)
        return
    try:
        while True:
            msg = await websocket.receive_text()
            payload = json.loads(msg)
            samples = np.asarray(payload.get("samples", []), dtype=np.float64)
            sr = int(payload.get("sample_rate", TARGET_SR))
            if len(samples) < 512:
                await websocket.send_json({"error": "Need at least 512 PCM samples per frame."})
                continue
            res = eng.inspect_waveform(machine_id=machine_id, waveform=samples, sr=sr, source="ws_live", log_to_store=False)
            await websocket.send_json({
                "machine_id": machine_id,
                "health_score_pct": res["health_score_pct"],
                "dae_z_score": res["dae_z_score"],
                "is_anomalous": res["is_anomalous"],
                "diagnosis_key": res["diagnosis_key"],
                "diagnosis_title": res["diagnosis_title"],
                "risk_score": res["risk_score"],
                "severity": res["severity"],
                "inference_ms": res["inference_ms"],
                "forensic_region": res["forensic_region"],
            })
    except WebSocketDisconnect:
        return


@app.get("/api/aegisnet/metrics")
def aegisnet_metrics() -> Dict[str, object]:
    _, summary = get_model_and_summary()
    return summary


@app.get("/api/aegisnet/syllabus-map")
def aegisnet_syllabus() -> Dict[str, object]:
    return {"modules": SYLLABUS_MAP}
