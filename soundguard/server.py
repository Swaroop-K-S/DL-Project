"""
SoundGuard Zero — FastAPI Real-World Audio Inspection Server.

Endpoints:
  GET  /                            - Interactive SoundGuard Zero Web App (Live Mic + Real WAV Upload)
  GET  /api/health                  - Server & calibrated twins status
  GET  /api/presets                 - 5 real-world industrial/clinical assets with playable WAV files
  GET  /api/audio/{filename}        - Stream playable 16-bit PCM WAV sample
  POST /api/presets/{asset_id}/run  - Calibrate healthy WAV & inspect fault (or healthy) WAV live
  POST /api/calibrate-wav           - Upload ANY real healthy .wav recording to train a custom Machine Twin live
  POST /api/inspect-wav             - Upload ANY real .wav recording to detect faults & generate Deliverable
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse

from .audio_io import REAL_WORLD_ASSETS, synthesize_real_world_wav_suite
from .engine import SoundGuardEngine


ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT_DIR / "real_samples"
APP_HTML_PATH = ROOT_DIR / "web" / "soundguard.html"

app = FastAPI(
    title="SoundGuard Zero — Real-World Acoustic Fault & Covert-Tamper Guard",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_ENGINE: SoundGuardEngine | None = None


def get_engine() -> SoundGuardEngine:
    global _ENGINE
    if _ENGINE is None:
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        # Ensure all 5 real playable WAV pairs exist on disk
        if not (SAMPLES_DIR / "borewell_pump_healthy.wav").exists():
            synthesize_real_world_wav_suite(SAMPLES_DIR)
        eng = SoundGuardEngine(seed=42)
        # Pre-calibrate all 5 real-world asset twins from their healthy WAV recordings
        for asset_id, meta in REAL_WORLD_ASSETS.items():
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
    return _ENGINE


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if APP_HTML_PATH.exists():
        return HTMLResponse(APP_HTML_PATH.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>SoundGuard Zero API</h1><p>Open <a href='/docs'>/docs</a> for multipart WAV endpoints.</p>")


@app.get("/api/health")
def health() -> Dict[str, object]:
    eng = get_engine()
    return {
        "status": "ok",
        "calibrated_machines": list(eng.twins.keys()),
        "samples_dir": str(SAMPLES_DIR),
    }


@app.get("/api/presets")
def list_presets() -> Dict[str, object]:
    get_engine()
    return {
        "assets": [
            {"id": aid, **meta} for aid, meta in REAL_WORLD_ASSETS.items()
        ]
    }


@app.get("/api/audio/{filename}")
def stream_audio(filename: str) -> FileResponse:
    get_engine()
    safe_name = Path(filename).name
    fpath = SAMPLES_DIR / safe_name
    if not fpath.exists() or fpath.suffix.lower() != ".wav":
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(fpath, media_type="audio/wav", filename=safe_name)


@app.post("/api/presets/{asset_id}/run")
def run_preset(asset_id: str, mode: str = "fault") -> Dict[str, object]:
    if asset_id not in REAL_WORLD_ASSETS:
        raise HTTPException(status_code=404, detail=f"Unknown asset preset '{asset_id}'")
    eng = get_engine()
    meta = REAL_WORLD_ASSETS[asset_id]
    fname = meta["healthy_wav"] if mode == "healthy" else meta["fault_wav"]
    wav_bytes = (SAMPLES_DIR / str(fname)).read_bytes()
    return eng.inspect_audio(asset_id, wav_bytes)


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
    eng = get_engine()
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
    eng = get_engine()
    if machine_id not in eng.twins:
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not calibrated. Call /api/calibrate-wav first.")
    try:
        return eng.inspect_audio(machine_id, raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to analyze WAV audio: {exc}") from exc


@app.post("/api/report/download", response_class=PlainTextResponse)
async def download_report(
    file: UploadFile = File(...),
    machine_id: str = Form(default="borewell_pump"),
) -> str:
    raw = await file.read()
    eng = get_engine()
    if machine_id not in eng.twins:
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not calibrated.")
    res = eng.inspect_audio(machine_id, raw)
    return str(res["deliverable"]["markdown_report"])
