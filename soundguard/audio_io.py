"""
Real-World Audio I/O, STFT Spectrogram Extraction, Acoustic Feature Telemetry,
and Playable Industrial/Clinical WAV Recording Generator for SoundGuard Zero.

Supports ingesting ANY real mono/stereo WAV recording (8/16/24/32-bit PCM or float),
resampling cleanly to 8000 Hz (0–4000 Hz Nyquist bandwidth), and generating real playable
16-bit PCM WAV files for 5 high-impact real-world assets:
  1. Agricultural Submersible Borewell Pump (Healthy vs Dry-Run Cavitation)
  2. Electric Vehicle Traction Motor (Healthy vs Inner-Race Bearing Spalling)
  3. Hospital ICU Oxygen Concentrator (Healthy vs Sieve-Bed Valve Leak)
  4. Smart-Grid Distribution Transformer (Healthy vs Partial-Discharge Electrical Arcing)
  5. Air-Gapped HSM Server Rack (Healthy vs Covert Ultrasonic Acoustic Exfiltration)
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


TARGET_SR = 8000
N_FFT = 128        # 64 freq bins (0..4000 Hz) -> pooled/mapped cleanly to 32 bands for AegisNet DAE/CNN
HOP_LENGTH = 64    # 8 ms temporal resolution


REAL_WORLD_ASSETS: Dict[str, Dict[str, object]] = {
    "borewell_pump": {
        "name": "Agricultural Submersible Borewell Pump (5 HP)",
        "domain": "Rural Agriculture & Irrigation",
        "replacement_cost_inr": 145000,
        "downtime_cost_per_day_inr": 18000,
        "healthy_wav": "borewell_pump_healthy.wav",
        "fault_wav": "borewell_pump_cavitation_dryrun.wav",
        "fault_type": "cavitation_valve_leak",
        "fault_title": "Dry-Run Cavitation & Impeller Vapor Collapse",
        "real_world_impact": "Prevents ₹1.45 Lakh motor coil burnout and crop irrigation loss within 4 minutes of groundwater drop.",
    },
    "ev_motor": {
        "name": "Electric Vehicle Traction Motor (BLDC 48V / 15 kW)",
        "domain": "Electric Mobility & Fleet Operations",
        "replacement_cost_inr": 210000,
        "downtime_cost_per_day_inr": 12000,
        "healthy_wav": "ev_motor_healthy.wav",
        "fault_wav": "ev_motor_bearing_spalling.wav",
        "fault_type": "bearing_mechanical_wear",
        "fault_title": "Inner-Race Bearing Spalling & Shaft Resonance Drift",
        "real_world_impact": "Catches micro-pitting weeks before sudden axle lockup on highways, avoiding ₹2.10 Lakh drivetrain failure.",
    },
    "oxygen_concentrator": {
        "name": "Hospital ICU PSA Oxygen Concentrator (10 LPM)",
        "domain": "Clinical Life-Safety & Healthcare",
        "replacement_cost_inr": 320000,
        "downtime_cost_per_day_inr": 85000,
        "healthy_wav": "oxygen_concentrator_healthy.wav",
        "fault_wav": "oxygen_concentrator_valve_leak.wav",
        "fault_type": "cavitation_valve_leak",
        "fault_title": "Pneumatic Sieve-Bed Valve Hiss Leak & Pressure Loss",
        "real_world_impact": "Protects non-verbal ICU patients from silent oxygen purity drop before SpO2 alarm escalation.",
    },
    "grid_transformer": {
        "name": "Distribution Substation Transformer (250 kVA)",
        "domain": "Power Grid & Utilities",
        "replacement_cost_inr": 850000,
        "downtime_cost_per_day_inr": 240000,
        "healthy_wav": "transformer_healthy.wav",
        "fault_wav": "transformer_electrical_arcing.wav",
        "fault_type": "electrical_arcing_transient",
        "fault_title": "Internal Winding Partial-Discharge Electrical Arcing",
        "real_world_impact": "Detects insulation breakdown bursts early, preventing ₹8.5 Lakh transformer explosion and neighborhood blackouts.",
    },
    "hsm_server_rack": {
        "name": "Air-Gapped Banking HSM Server Rack (#02)",
        "domain": "Critical Cybersecurity & FinTech",
        "replacement_cost_inr": 1200000,
        "downtime_cost_per_day_inr": 500000,
        "healthy_wav": "hsm_rack_healthy.wav",
        "fault_wav": "hsm_rack_ultrasonic_exfil.wav",
        "fault_type": "covert_acoustic_tamper",
        "fault_title": "Covert High-Band Fan-Acoustic 2-FSK Key Exfiltration",
        "real_world_impact": "Stops malware leaking private signing keys across air-gapped rooms where network firewalls are blind.",
    },
}


def load_wav_bytes(raw_bytes: bytes, target_sr: int = TARGET_SR, max_duration_sec: float = 4.0) -> Tuple[np.ndarray, int]:
    """
    Decode any standard PCM/float WAV byte stream to normalized float64 mono waveform at `target_sr`.
    """
    sr, data = wavfile.read(io.BytesIO(raw_bytes))
    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = np.mean(arr.astype(np.float64), axis=1)
    else:
        arr = arr.astype(np.float64)

    # Normalize integer PCM bit depths cleanly to [-1, 1]
    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        scale = max(abs(info.min), abs(info.max))
        arr = arr / float(scale)
    else:
        peak = float(np.max(np.abs(arr)))
        if peak > 1.0:
            arr = arr / peak

    if sr != target_sr:
        gcd = math.gcd(int(sr), int(target_sr))
        up = int(target_sr) // gcd
        down = int(sr) // gcd
        arr = resample_poly(arr, up, down)
        sr = target_sr

    # Trim very long recordings to first `max_duration_sec` for sub-second real-time analysis
    max_samples = int(max_duration_sec * sr)
    if len(arr) > max_samples:
        arr = arr[:max_samples]
    if len(arr) < N_FFT * 4:
        arr = np.pad(arr, (0, N_FFT * 4 - len(arr)))

    # Remove DC offset
    arr = arr - float(np.mean(arr))
    return arr, sr


def save_wav_file(waveform: np.ndarray, path: Path, sr: int = TARGET_SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Fixed headroom scaling keeps healthy & fault baseline amplitudes physically identical without clipping
    scaled = np.clip(waveform * 0.62, -0.95, 0.95)
    pcm16 = (scaled * 32767.0).astype(np.int16)
    wavfile.write(str(path), sr, pcm16)


def compute_real_spectrogram_32(
    waveform: np.ndarray,
    sr: int = TARGET_SR,
    max_frames: int = 80,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    """
    Compute 32-band STFT log-magnitude spectrogram (0..4000 Hz) + real physical acoustic features.
    Uses a 256-point Hann-windowed FFT (128 bins -> 32 crisp 125 Hz bands with 2x sharper low-freq
    harmonic separation) plus real-world microphone quality checks (silence & clipping detection).
    """
    n_fft = 256
    n_samples = len(waveform)
    if n_samples < n_fft:
        waveform = np.pad(waveform, (0, n_fft - n_samples))
        n_samples = len(waveform)

    hop = max(HOP_LENGTH, (n_samples - n_fft) // max(1, max_frames - 1))
    n_frames = max(1, 1 + (n_samples - n_fft) // hop)
    window = np.hanning(n_fft).astype(np.float64)

    spec_128 = np.zeros((n_fft // 2, n_frames), dtype=np.float64)
    for t in range(n_frames):
        s0 = t * hop
        frame = waveform[s0 : s0 + n_fft]
        if len(frame) < n_fft:
            frame = np.pad(frame, (0, n_fft - len(frame)))
        mag = np.abs(np.fft.rfft(frame * window))[: n_fft // 2]
        spec_128[:, t] = mag

    # Pool 4 adjacent FFT bins -> 32 crisp bands (125 Hz each up to 4000 Hz) with cleaner sidelobe rejection
    spec_32_lin = spec_128.reshape(32, 4, n_frames).mean(axis=1)
    spec_log = np.log1p(spec_32_lin * 3.8)
    spec_norm = np.clip(spec_log / 4.2, 0.0, 1.0)

    freqs_hz = np.linspace(62.5, (sr / 2.0) - 62.5, 32)
    times_sec = (np.arange(n_frames) * hop + n_fft / 2.0) / float(sr)

    # Real physical acoustic telemetry & audio health checks
    rms = float(np.sqrt(np.mean(waveform ** 2)) + 1e-9)
    rms_dbfs = round(20.0 * math.log10(rms), 2)
    peak = float(np.max(np.abs(waveform)) + 1e-9)
    crest_factor = round(peak / rms, 2)
    clipping_pct = round(float(np.mean(np.abs(waveform) >= 0.97) * 100.0), 2)
    is_silent = bool(rms < 1e-4)

    if is_silent:
        quality_status = "silent_input"
    elif clipping_pct > 2.5:
        quality_status = "clipped_input"
    else:
        quality_status = "good"

    mean_spectrum = np.mean(spec_32_lin, axis=1) + 1e-12
    spec_centroid_hz = round(float(np.sum(freqs_hz * mean_spectrum) / np.sum(mean_spectrum)), 1)
    peak_freq_hz = round(float(freqs_hz[int(np.argmax(mean_spectrum))]), 1)
    p_spec = mean_spectrum / np.sum(mean_spectrum)
    spec_entropy = round(float(-np.sum(p_spec * np.log(p_spec)) / math.log(len(p_spec))), 4)
    zcr = round(float(np.mean(waveform[:-1] * waveform[1:] < 0)), 4)

    acoustic_stats: Dict[str, object] = {
        "duration_sec": round(n_samples / float(sr), 3),
        "sample_rate_hz": int(sr),
        "rms_dbfs": rms_dbfs,
        "crest_factor": crest_factor,
        "clipping_pct": clipping_pct,
        "signal_quality": quality_status,
        "spectral_centroid_hz": spec_centroid_hz,
        "peak_freq_hz": peak_freq_hz,
        "spectral_entropy": spec_entropy,
        "zero_crossing_rate": zcr,
    }
    return spec_norm, freqs_hz, times_sec, acoustic_stats


def synthesize_real_world_wav_suite(output_dir: Path, seed: int = 2026) -> Dict[str, str]:
    """
    Generate realistic, audible 16-bit PCM WAV files for all 5 real-world industrial/clinical
    assets (both healthy calibration baseline and real-world fault/tamper recordings).
    """
    rng = np.random.default_rng(seed)
    sr = TARGET_SR
    dur = 1.6
    t = np.arange(int(sr * dur), dtype=np.float64) / sr
    generated: Dict[str, str] = {}

    def _motor_hum(f0: float, amps: Tuple[float, ...], noise: float = 0.03) -> np.ndarray:
        sig = np.zeros_like(t)
        for idx, a in enumerate(amps, start=1):
            sig += a * np.sin(2.0 * np.pi * (f0 * idx) * t + rng.uniform(0, 2 * np.pi))
        sig += 0.06 * np.sin(2.0 * np.pi * 50.0 * t)  # 50 Hz India AC grid hum!
        sig += rng.normal(0.0, noise, size=len(t))
        return sig

    # 1. Agricultural Submersible Borewell Pump (50 Hz India AC + 150 Hz impeller + water flow)
    pump_h = _motor_hum(148.0, (0.42, 0.22, 0.10), noise=0.035)
    # Dry-run cavitation: broadband high-frequency bubble-collapse crackle (1600-3400 Hz) + surging
    cav_env = 0.5 * (1.0 + np.sin(2.0 * np.pi * 3.5 * t)) * ((t > 0.25) & (t < 1.45))
    bp_noise = rng.normal(0.0, 1.0, size=len(t))
    # Modulate noise into 2200 Hz cavitation band
    cav_crack = cav_env * 0.48 * np.sin(2.0 * np.pi * 2350.0 * t) * (0.6 + 0.8 * np.abs(bp_noise))
    cav_crack += cav_env * 0.28 * np.sin(2.0 * np.pi * 3100.0 * t + 0.5 * bp_noise)
    pump_f = pump_h + cav_crack
    save_wav_file(pump_h, output_dir / "borewell_pump_healthy.wav", sr)
    save_wav_file(pump_f, output_dir / "borewell_pump_cavitation_dryrun.wav", sr)
    generated["borewell_pump"] = "borewell_pump_cavitation_dryrun.wav"

    # 2. EV Traction Motor (smooth 240 Hz PWM whine + harmonics -> inner-race bearing spalling + chirp)
    ev_h = _motor_hum(240.0, (0.45, 0.20, 0.09), noise=0.025)
    sel = (t >= 0.2) & (t <= 1.45)
    u = np.clip((t[sel] - 0.2) / 1.25, 0.0, 1.0)
    # Sweeping bearing resonance + repetitive ball-pass impacts (BPFI ~ 18 Hz)
    ev_f = ev_h.copy()
    phi_sweep = 2.0 * np.pi * (820.0 * (t[sel] - 0.2) + 0.5 * 950.0 * ((t[sel] - 0.2) ** 2) / 1.25)
    impacts = np.maximum(0.0, np.sin(2.0 * np.pi * 16.0 * t[sel])) ** 4
    ev_f[sel] += 0.44 * (0.4 + 0.6 * impacts) * np.sin(phi_sweep)
    save_wav_file(ev_h, output_dir / "ev_motor_healthy.wav", sr)
    save_wav_file(ev_f, output_dir / "ev_motor_bearing_spalling.wav", sr)
    generated["ev_motor"] = "ev_motor_bearing_spalling.wav"

    # 3. Hospital ICU Oxygen Concentrator (gentle 110 Hz compressor + 0.4 Hz sieve cycle -> valve hiss leak)
    oxy_h = _motor_hum(110.0, (0.38, 0.18, 0.08), noise=0.025) * (0.85 + 0.15 * np.sin(2.0 * np.pi * 0.8 * t))
    oxy_f = oxy_h.copy()
    leak_mask = (t >= 0.35) & (t <= 1.35)
    hiss = rng.normal(0.0, 1.0, size=np.sum(leak_mask))
    # High-frequency pneumatic valve hiss around 2600-3500 Hz
    t_l = t[leak_mask]
    oxy_f[leak_mask] += 0.45 * np.sin(2.0 * np.pi * 2850.0 * t_l) * (0.7 + 0.5 * hiss) + 0.30 * np.sin(2.0 * np.pi * 3400.0 * t_l) * hiss
    save_wav_file(oxy_h, output_dir / "oxygen_concentrator_healthy.wav", sr)
    save_wav_file(oxy_f, output_dir / "oxygen_concentrator_valve_leak.wav", sr)
    generated["oxygen_concentrator"] = "oxygen_concentrator_valve_leak.wav"

    # 4. Distribution Transformer (100 Hz magnetostriction hum + 200/300 Hz -> partial-discharge arcing bursts)
    xf_h = _motor_hum(100.0, (0.50, 0.24, 0.12), noise=0.02)
    xf_f = xf_h.copy()
    for pt in np.linspace(0.22, 1.38, 8):
        dt = t - pt
        arc = np.exp(-((dt / 0.008) ** 2)) * (
            0.55 * np.sin(2.0 * np.pi * 1250.0 * dt)
            + 0.48 * np.sin(2.0 * np.pi * 2150.0 * dt)
            + 0.42 * np.sin(2.0 * np.pi * 3200.0 * dt)
        )
        xf_f += arc
    save_wav_file(xf_h, output_dir / "transformer_healthy.wav", sr)
    save_wav_file(xf_f, output_dir / "transformer_electrical_arcing.wav", sr)
    generated["grid_transformer"] = "transformer_electrical_arcing.wav"

    # 5. Air-Gapped Banking HSM Server Rack (fan hum ~180 Hz -> covert 2-FSK near-ultrasonic exfiltration 2950/3350 Hz)
    hsm_h = _motor_hum(185.0, (0.36, 0.16, 0.09), noise=0.03)
    hsm_f = hsm_h.copy()
    bits = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1]
    t0, t1 = 0.24, 1.38
    bdur = (t1 - t0) / len(bits)
    for i, b in enumerate(bits):
        b0 = t0 + i * bdur
        b1 = b0 + bdur * 0.85
        sel_b = (t >= b0) & (t < b1)
        f_bit = 3350.0 if b == 1 else 2920.0
        env = np.sin(np.pi * np.clip((t[sel_b] - b0) / max(1e-6, b1 - b0), 0, 1))
        hsm_f[sel_b] += 0.46 * env * np.sin(2.0 * np.pi * f_bit * t[sel_b])
    save_wav_file(hsm_h, output_dir / "hsm_rack_healthy.wav", sr)
    save_wav_file(hsm_f, output_dir / "hsm_rack_ultrasonic_exfil.wav", sr)
    generated["hsm_server_rack"] = "hsm_rack_ultrasonic_exfil.wav"

    return generated
