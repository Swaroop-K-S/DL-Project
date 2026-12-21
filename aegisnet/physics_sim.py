"""
Cyber-Physical Acoustic & Vibration Telemetry Simulator (STFT Spectrogram Engine).

Simulates realistic industrial / data-center physical sensor streams (cooling fan acoustics,
motor shaft vibration, and power-rail electromagnetic emissions) under 5 operating regimes:
  0. healthy           - Normal multi-harmonic motor/fan operation with benign load drift
  1. acoustic_exfil    - Air-gapped ultrasonic/high-band FSK data exfiltration chirps
  2. stuxnet_sabotage  - Multi-stage RPM harmonic drift & resonant torque-pulse injection
  3. power_sidechannel - Periodic broadband transient spikes & switching-band covert modulation
  4. zero_day_novel    - UNSEEN chaotic sub-harmonic phase-coupled bearing tamper (held out
                         from supervised training to test Module 5 Denoising Autoencoder!)

Each sample returns:
  - waveform:    1D time-domain signal (variable length supported!)
  - spectrogram: 2D time-frequency magnitude matrix (F_bins x T_frames)
  - pixel_mask:  2D ground-truth anomaly segmentation mask (F_bins x T_frames) for
                 Module 3 Structured Output / Recurrent Pixel-Label Refinement
  - time_events: 1D temporal activity profile (T_frames,) for Module 4 Attention alignment
  - label:       integer class ID (0..4)
  - metadata:    physical asset context (asset name, RPM, SNR, attack window, etc.)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


SCENARIO_NAMES: Dict[int, str] = {
    0: "healthy",
    1: "acoustic_exfil",
    2: "stuxnet_sabotage",
    3: "power_sidechannel",
    4: "zero_day_novel",
}

SCENARIO_META: Dict[str, Dict[str, str]] = {
    "healthy": {
        "title": "Nominal SCADA Motor & Rack Operation",
        "asset": "Substation Turbine Cooling Unit #04 (SCADA-PLC-04)",
        "category": "Baseline Telemetry",
        "kill_chain_stage": "None (Nominal)",
        "business_domain": "Plant Continuity & Power Distribution",
    },
    "acoustic_exfil": {
        "title": "Air-Gapped Ultrasonic Fan-Acoustic Exfiltration",
        "asset": "Air-Gapped HSM Vault Server Rack #02 (RACK-SEC-02)",
        "category": "Covert Physical Side-Channel",
        "kill_chain_stage": "Exfiltration (MITRE ICS T0882 / Physical Acoustic)",
        "business_domain": "Cryptographic Key & IP Confidentiality",
    },
    "stuxnet_sabotage": {
        "title": "Multi-Stage Centrifuge / Rotor RPM Resonance Sabotage",
        "asset": "High-Speed Variable-Frequency Drive Motor #07 (VFD-07)",
        "category": "Cyber-Physical Process Manipulation",
        "kill_chain_stage": "Impair Process Control (MITRE ICS T0836 / T0855)",
        "business_domain": "Equipment Safety & Unplanned Outage Prevention",
    },
    "power_sidechannel": {
        "title": "Power-Rail Switching-Harmonic Covert Channel",
        "asset": "Smart-Grid Inverter Bus Controller #11 (INV-BUS-11)",
        "category": "Electromagnetic / Power Side-Channel",
        "kill_chain_stage": "Command & Control / Covert Collection (MITRE ICS T0801)",
        "business_domain": "Grid Telemetry Integrity & Regulatory Compliance",
    },
    "zero_day_novel": {
        "title": "Zero-Day Chaotic Sub-Harmonic Bearing Tamper (Unseen Class)",
        "asset": "Hospital Cryogenic Chiller Compressor #01 (MED-CRYO-01)",
        "category": "Unknown Zero-Day Cyber-Physical Anomaly",
        "kill_chain_stage": "Zero-Day Physical Sabotage (Unclassified Signature)",
        "business_domain": "Critical Life-Safety & Cold-Chain Continuity",
    },
}


@dataclass
class TelemetrySample:
    waveform: np.ndarray          # (N_samples,)
    spectrogram: np.ndarray       # (F_bins, T_frames) normalized log-magnitude [0, 1]
    pixel_mask: np.ndarray        # (F_bins, T_frames) binary/soft ground-truth anomaly mask
    time_events: np.ndarray       # (T_frames,) ground-truth temporal attack intensity [0, 1]
    label: int                    # 0..4
    scenario: str
    sample_rate: int
    freqs_hz: np.ndarray          # (F_bins,)
    times_sec: np.ndarray         # (T_frames,)
    metadata: Dict[str, object]


def compute_stft_spectrogram(
    waveform: np.ndarray,
    sample_rate: int = 2048,
    n_fft: int = 64,
    hop_length: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Short-Time Fourier Transform (STFT) log-magnitude spectrogram using Hann window.
    Directly connects to Module 3 Fourier analysis (FFT) and time-frequency representation.
    Returns:
      spec_norm: (F_bins, T_frames) normalized to [0, 1] with F_bins = n_fft // 2 (32 bins)
      freqs_hz:  (F_bins,)
      times_sec: (T_frames,)
    """
    window = np.hanning(n_fft).astype(np.float64)
    n_frames = max(1, 1 + (len(waveform) - n_fft) // hop_length)
    f_bins = n_fft // 2
    spec = np.zeros((f_bins, n_frames), dtype=np.float64)

    for t in range(n_frames):
        start = t * hop_length
        frame = waveform[start : start + n_fft]
        if len(frame) < n_fft:
            frame = np.pad(frame, (0, n_fft - len(frame)))
        fft_vals = np.fft.rfft(frame * window)
        mag = np.abs(fft_vals[:f_bins])
        spec[:, t] = np.log1p(mag * 4.0)

    # Normalize robustly while preserving energy scale differences via fixed ceiling
    spec_norm = np.clip(spec / 4.2, 0.0, 1.0)
    freqs_hz = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)[:f_bins]
    times_sec = (np.arange(n_frames) * hop_length + n_fft / 2.0) / sample_rate
    return spec_norm, freqs_hz, times_sec


def simulate_telemetry(
    scenario: str = "healthy",
    rng: np.random.Generator | None = None,
    duration_sec: float = 0.65625,   # yields 41 STFT frames at sr=2048, n_fft=64, hop=32 (or variable!)
    sample_rate: int = 2048,
    attack_intensity: float = 1.0,
    noise_level: float = 0.14,
) -> TelemetrySample:
    """
    Synthesize a physically plausible cyber-physical acoustic/vibration recording
    with exact pixel-level time-frequency anomaly masks and temporal event curves.
    Supports variable `duration_sec` to test Module 3 Variable-Size Adaptive Pooling!
    """
    if rng is None:
        rng = np.random.default_rng()

    n_samples = int(round(duration_sec * sample_rate))
    t = np.arange(n_samples, dtype=np.float64) / sample_rate

    # Baseline rotating machine harmonics (e.g., 120 Hz fundamental + 2nd & 3rd harmonics)
    base_f = float(rng.uniform(112.0, 132.0))
    load_mod = 1.0 + 0.08 * np.sin(2.0 * np.pi * rng.uniform(1.2, 2.5) * t + rng.uniform(0, 2 * np.pi))
    phase1 = rng.uniform(0, 2 * np.pi)
    phase2 = rng.uniform(0, 2 * np.pi)
    phase3 = rng.uniform(0, 2 * np.pi)

    baseline = (
        0.58 * load_mod * np.sin(2.0 * np.pi * base_f * t + phase1)
        + 0.30 * np.sin(2.0 * np.pi * (2.0 * base_f) * t + phase2)
        + 0.15 * np.sin(2.0 * np.pi * (3.0 * base_f) * t + phase3)
        + 0.09 * np.sin(2.0 * np.pi * 60.0 * t)  # AC mains hum
    )

    noise = rng.normal(0.0, noise_level, size=n_samples)
    attack_wave = np.zeros(n_samples, dtype=np.float64)

    # Compute STFT geometry early so we can also construct exact ground-truth masks
    n_fft = 64
    hop_length = 32
    base_spec, freqs_hz, times_sec = compute_stft_spectrogram(baseline + noise, sample_rate, n_fft, hop_length)
    f_bins, t_frames = base_spec.shape
    pixel_mask = np.zeros((f_bins, t_frames), dtype=np.float64)
    time_events = np.zeros(t_frames, dtype=np.float64)

    label_map = {v: k for k, v in SCENARIO_NAMES.items()}
    if scenario not in label_map:
        raise ValueError(f"Unknown scenario '{scenario}'. Valid: {list(label_map.keys())}")
    label = label_map[scenario]

    attack_details: Dict[str, object] = {
        "base_freq_hz": round(base_f, 1),
        "attack_intensity": round(float(attack_intensity), 2),
        "noise_level": round(float(noise_level), 3),
        "duration_sec": round(float(duration_sec), 3),
    }

    if scenario == "acoustic_exfil":
        # High-frequency covert 2-FSK ultrasonic bit packets hidden in 680-920 Hz band
        f_mark = float(rng.uniform(760.0, 840.0))
        f_space = float(rng.uniform(660.0, 725.0))
        start_frac = float(rng.uniform(0.18, 0.30))
        end_frac = float(rng.uniform(0.72, 0.88))
        n_bits = 10
        bits = rng.integers(0, 2, size=n_bits)
        t_start = start_frac * duration_sec
        t_end = end_frac * duration_sec
        bit_dur = (t_end - t_start) / n_bits

        for idx, b in enumerate(bits):
            b0 = t_start + idx * bit_dur
            b1 = b0 + bit_dur * 0.85
            sel = (t >= b0) & (t < b1)
            f_bit = f_mark if b == 1 else f_space
            env = np.sin(np.pi * np.clip((t[sel] - b0) / max(1e-6, (b1 - b0)), 0, 1))
            attack_wave[sel] += attack_intensity * 0.62 * env * np.sin(2.0 * np.pi * f_bit * t[sel])

            t_mask = (times_sec >= b0) & (times_sec <= b1)
            f_idx = int(np.argmin(np.abs(freqs_hz - f_bit)))
            f_lo = max(0, f_idx - 1)
            f_hi = min(f_bins, f_idx + 2)
            pixel_mask[f_lo:f_hi, t_mask] = 1.0
            time_events[t_mask] = 1.0

        attack_details.update({
            "carrier_mark_hz": round(f_mark, 1),
            "carrier_space_hz": round(f_space, 1),
            "bit_count": int(n_bits),
            "window_sec": [round(t_start, 3), round(t_end, 3)],
            "signature_desc": f"Covert 2-FSK ultrasonic packet bursts at {f_space:.0f}/{f_mark:.0f} Hz",
        })

    elif scenario == "stuxnet_sabotage":
        # Progressive mid-band RPM resonance sweep + dual harmonic drift (Stuxnet-style sabotage)
        t_start = float(rng.uniform(0.14, 0.25)) * duration_sec
        t_end = float(rng.uniform(0.78, 0.94)) * duration_sec
        sel = (t >= t_start) & (t <= t_end)
        progress = np.clip((t[sel] - t_start) / max(1e-6, (t_end - t_start)), 0.0, 1.0)
        # Chirp sweeps from ~310 Hz up to ~560 Hz with resonant envelope
        f0 = float(rng.uniform(295.0, 345.0))
        f1 = float(rng.uniform(520.0, 600.0))
        inst_freq = f0 + (f1 - f0) * progress
        phase_chirp = 2.0 * np.pi * (f0 * (t[sel] - t_start) + 0.5 * (f1 - f0) * ((t[sel] - t_start) ** 2) / max(1e-6, (t_end - t_start)))
        envelope = 0.45 + 0.55 * np.sin(np.pi * progress)
        attack_wave[sel] += attack_intensity * 0.72 * envelope * (
            np.sin(phase_chirp) + 0.35 * np.sin(1.5 * phase_chirp)
        )

        for ti, ts in enumerate(times_sec):
            if t_start <= ts <= t_end:
                p = (ts - t_start) / max(1e-6, (t_end - t_start))
                f_cur = f0 + (f1 - f0) * p
                f_idx = int(np.argmin(np.abs(freqs_hz - f_cur)))
                pixel_mask[max(0, f_idx - 1) : min(f_bins, f_idx + 2), ti] = 1.0
                time_events[ti] = 0.5 + 0.5 * math.sin(math.pi * p)

        attack_details.update({
            "sweep_start_hz": round(f0, 1),
            "sweep_end_hz": round(f1, 1),
            "window_sec": [round(t_start, 3), round(t_end, 3)],
            "signature_desc": f"Actuator RPM resonance chirp sweeping {f0:.0f}->{f1:.0f} Hz",
        })

    elif scenario == "power_sidechannel":
        # Periodic broadband impulsive switching spikes across 200-960 Hz (covert power-rail bursts)
        n_pulses = int(rng.integers(5, 8))
        pulse_times = np.linspace(0.12 * duration_sec, 0.88 * duration_sec, n_pulses)
        pulse_times += rng.uniform(-0.015, 0.015, size=n_pulses)

        for pt in pulse_times:
            dt = t - pt
            # Short broadband damped oscillation (5ms)
            burst = np.exp(-((dt / 0.0045) ** 2)) * (
                np.sin(2.0 * np.pi * 430.0 * dt)
                + 0.85 * np.sin(2.0 * np.pi * 640.0 * dt)
                + 0.75 * np.sin(2.0 * np.pi * 870.0 * dt)
            )
            attack_wave += attack_intensity * 0.95 * burst

            t_idx = int(np.argmin(np.abs(times_sec - pt)))
            t_lo = max(0, t_idx - 1)
            t_hi = min(t_frames, t_idx + 2)
            # Broadband vertical band across middle-to-high frequencies
            pixel_mask[10:29, t_lo:t_hi] = 1.0
            time_events[t_lo:t_hi] = 1.0

        attack_details.update({
            "pulse_count": n_pulses,
            "pulse_times_sec": [round(float(x), 3) for x in pulse_times],
            "signature_desc": f"{n_pulses} broadband power-rail switching bursts (320-920 Hz)",
        })

    elif scenario == "zero_day_novel":
        # NEVER SEEN during supervised training:
        # Dual opposing V-shaped chaotic frequency-modulated weave + sub-harmonic rumble (45 Hz)
        t_start = 0.16 * duration_sec
        t_end = 0.86 * duration_sec
        sel = (t >= t_start) & (t <= t_end)
        u = np.clip((t[sel] - t_start) / max(1e-6, (t_end - t_start)), 0.0, 1.0)
        # Chaotic sinusoidal FM around 540 Hz AND opposing mirror at 220 Hz + sub-harmonic wobble
        f_upper = 580.0 + 210.0 * np.sin(2.0 * np.pi * 2.2 * u)
        f_lower = 230.0 - 95.0 * np.sin(2.0 * np.pi * 2.2 * u)
        dt_step = 1.0 / sample_rate
        phi_u = np.cumsum(2.0 * np.pi * f_upper * dt_step)
        phi_l = np.cumsum(2.0 * np.pi * f_lower * dt_step)
        attack_wave[sel] += attack_intensity * (
            0.78 * np.sin(phi_u)
            + 0.65 * np.sin(phi_l)
            + 0.55 * np.sin(2.0 * np.pi * 42.0 * t[sel])
        )

        for ti, ts in enumerate(times_sec):
            if t_start <= ts <= t_end:
                ui = (ts - t_start) / max(1e-6, (t_end - t_start))
                fu = 580.0 + 210.0 * math.sin(2.0 * math.pi * 2.2 * ui)
                fl = 230.0 - 95.0 * math.sin(2.0 * math.pi * 2.2 * ui)
                for fx in (fu, fl, 42.0):
                    fi = int(np.argmin(np.abs(freqs_hz - fx)))
                    pixel_mask[max(0, fi - 1) : min(f_bins, fi + 2), ti] = 1.0
                time_events[ti] = 1.0

        attack_details.update({
            "window_sec": [round(t_start, 3), round(t_end, 3)],
            "signature_desc": "Zero-Day counter-phase FM harmonic weave + 42 Hz sub-harmonic bearing wobble",
        })

    else:
        attack_details["signature_desc"] = "Nominal rotating-machinery harmonics (no anomaly)"

    waveform = baseline + attack_wave + noise
    spectrogram, freqs_hz, times_sec = compute_stft_spectrogram(waveform, sample_rate, n_fft, hop_length)

    # Estimate attack-to-noise ratio (SNR in dB) for forensic evidence reporting
    sig_pow = float(np.mean(attack_wave ** 2))
    bg_pow = float(np.mean((baseline + noise) ** 2)) + 1e-12
    attack_snr_db = 10.0 * math.log10((sig_pow + 1e-9) / bg_pow)
    attack_details["attack_snr_db"] = round(attack_snr_db, 2)
    attack_details.update(SCENARIO_META[scenario])

    return TelemetrySample(
        waveform=waveform,
        spectrogram=spectrogram,
        pixel_mask=pixel_mask,
        time_events=time_events,
        label=label,
        scenario=scenario,
        sample_rate=sample_rate,
        freqs_hz=freqs_hz,
        times_sec=times_sec,
        metadata=attack_details,
    )


def generate_dataset(
    n_per_known_class: int = 70,
    n_zero_day: int = 35,
    seed: int = 42,
) -> Tuple[List[TelemetrySample], List[TelemetrySample], List[TelemetrySample]]:
    """
    Generate train, validation (known classes 0..3), and zero-day test sets (class 4).
    Note: Zero-day class is STRICTLY EXCLUDED from training so we authentically prove
    Module 5 Denoising Autoencoder's ability to detect never-before-seen cyber-physical attacks!
    """
    rng = np.random.default_rng(seed)
    train_samples: List[TelemetrySample] = []
    val_samples: List[TelemetrySample] = []
    zero_day_samples: List[TelemetrySample] = []

    known_scenarios = ["healthy", "acoustic_exfil", "stuxnet_sabotage", "power_sidechannel"]
    n_train = int(n_per_known_class * 0.78)

    for sc in known_scenarios:
        for i in range(n_per_known_class):
            intensity = float(rng.uniform(0.75, 1.25))
            noise = float(rng.uniform(0.10, 0.20))
            sample = simulate_telemetry(
                scenario=sc,
                rng=rng,
                attack_intensity=intensity,
                noise_level=noise,
            )
            if i < n_train:
                train_samples.append(sample)
            else:
                val_samples.append(sample)

    for _ in range(n_zero_day):
        zero_day_samples.append(
            simulate_telemetry(
                scenario="zero_day_novel",
                rng=rng,
                attack_intensity=float(rng.uniform(0.8, 1.2)),
                noise_level=float(rng.uniform(0.10, 0.18)),
            )
        )

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    return train_samples, val_samples, zero_day_samples
