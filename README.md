# SoundGuard Zero & AegisNet — Real-World Zero-Shot Acoustic Fault + Cyber-Physical Intrusion Forensics

> **Live Free HTTPS Demo (Works on Mobile & Desktop Mic):**
> - **SoundGuard Zero App:** https://swaroop-k-s.github.io/DL-Project/
> - **AegisNet Forensics Studio:** https://swaroop-k-s.github.io/DL-Project/studio.html

> **Engineering Capstone Project** uniting **Deep Learning** (Uploaded Modules 3 & 4 `24BECSE605` / `24BEAML503` + Predicted Modules 1, 2 & 5 based on Goodfellow–Bengio–Courville *Deep Learning*) with **Ethical Hacking Module 4 (Deliverables / CO4)**.

---

## Real-World Problem Solved

Critical machines across farms, EV fleets, hospitals, power grids, and air-gapped server rooms fail catastrophically or suffer stealth physical/side-channel attacks every day because industrial vibration sensors cost ₹2–5 Lakhs per machine and need labeled fault datasets for every brand and model — while network firewalls are completely blind to physical acoustic/EM channels.

**SoundGuard Zero (powered by AegisNet)** turns any microphone or `.wav`/`.mp3` recording into a universal, zero-setup acoustic guard:

1. **2-Second Zero-Shot Machine Calibration:** Trains a machine-specific **Denoising Autoencoder (Module 5)** live on 2 seconds of *any* machine's healthy sound — zero labeled fault data required.
2. **Real-Time Deep Time-Frequency Forensics:** Runs **8 kHz STFT + Gabor V1 FFT Filter Bank + Depthwise-Separable Conv2D + Locally Connected Frequency Bands + 3-Step Recurrent Pixel-Label Segmentation (Module 3)** fused with **Bidirectional Leaky-Gated GRU + Bahdanau Attention + 1D Temporal Conv (Module 4)** and **Bayesian MC-Dropout Uncertainty (Module 2)**.
3. **Automated Engineering & Ethical Hacking Deliverable (CO4):** Translates raw neural-network tensors into an executive-ready **Machine Health Index (0–100%)**, **Avoided Loss Estimate (₹)**, **Quantitative Risk-Prioritization Score (0–10)**, **4-Pillar Business Objectives Alignment**, **Remediation Table**, and **6-Slide Presentation Outline**.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Real Audio (.WAV / Live Mic)"] --> STFT["STFT Log-Spectrogram (32 Freq Bands x T Frames)"]
    STFT --> GAB["Mod 3: Gabor V1 Bank (0/45/90/135 deg via FFT Conv)"]
    STFT --> DAE["Mod 5: Healthy-Only Denoising Autoencoder"]
    GAB --> SEP["Mod 3: Depthwise-Separable Conv2D (98 params)"]
    SEP --> LOC["Mod 3: Locally Connected Freq Layer"]
    SEP --> POOL["Mod 3: Adaptive Variable-Size Pooling"]
    LOC --> BIGRU["Mod 4: Bidirectional Leaky-Gated GRU + Bahdanau Attention"]
    LOC --> TCONV["Mod 4: 1D Temporal Conv"]
    BIGRU --> FUSE["Mod 1 & 2: Regularized MLP + MC-Dropout Uncertainty"]
    TCONV --> FUSE
    POOL --> FUSE
    DAE --> RES["Pixel Residual |X - X_hat| + Zero-Day Z-Score"]
    RES --> REF["Mod 3: Recurrent Pixel-Label Refiner (3 iters)"]
    FUSE --> OS["Mod 5: Open-Set Zero-Day Decision Fusion"]
    RES --> OS
    OS --> DELIV["Ethical Hacking Mod 4: Auto-Deliverable Engine + INR Cost Impact"]
    REF --> DELIV
```

---

## Verified Benchmark Results

### 1. Real-World WAV Calibration & Fault/Tamper Detection (`python3 tests/test_soundguard.py`)
| Real-World Asset | Healthy Health | Detected Fault / Tamper | Zero-Day DAE Z | Risk Score | Est. Avoided Loss |
|---|---:|---|---:|---:|---:|
| **5 HP Agricultural Borewell Pump** | `98.4%` (`+0.02σ`) | Dry-Run Cavitation | `+185.29σ` | `9.40/10` | **₹1,30,250** |
| **EV Traction BLDC Motor** | `98.4%` (`+0.03σ`) | Inner-Race Bearing Spalling | `+39.64σ` | `9.12/10` | **₹1,60,500** |
| **ICU PSA Oxygen Concentrator** | `96.4%` (`+0.61σ`) | Pneumatic Valve Leak | `+319.48σ` | `9.40/10` | **₹3,78,000** |
| **250 kVA Grid Transformer** | `98.0%` (`+0.14σ`) | Partial-Discharge Arcing | `+80.78σ` | `9.74/10` | **₹10,32,500** |
| **Air-Gapped Banking HSM Rack** | `98.5%` (`-0.04σ`) | Covert Acoustic 2-FSK | `+42.17σ` | `9.71/10` | **₹17,80,000** |
| **Custom Uploaded AC Compressor** | Calibrated Live | Unseen Blade-Rattle Zero-Day | `+45.76σ` | `8.0%` health | Multipart WAV Verified |

### 2. Core AegisNet Deep Learning Benchmarks (`python3 -m aegisnet.train && python3 tests/test_aegisnet.py`)
- **Known-Class Validation Accuracy & Macro-F1:** `100.00%` (`68/68`)
- **Unseen Zero-Day Open-Set AUROC & Recall:** `1.0000` / `100.00%` (`40/40` unseen attacks caught via healthy-only DAE + open-set hypersphere + MC-Dropout epistemic uncertainty `0.740`)
- **Module 3 FFT vs Direct 2D Convolution:** Exact numerical match (`< 5×10⁻¹⁴` error) with **`54.30×` speedup** at `21×21` kernels
- **Module 3 Parameter Efficiency:** Separable Conv uses **`98` params** vs **`1,008`** Standard Conv2D (`10.29×` reduction) vs **`68.86M`** Fully Connected (`702,696×` reduction)
- **Module 4 BPTT & Eigenvalue Stability:** 12 analytical BPTT finite-difference gradient checks `< 1e-4` relative error; 40-step gradient norms prove Vanishing (`ρ=0.68 → 0.000`), Exploding (`ρ=2.45 → 157.6`), vs AegisNet `BiLeakyGRU` (`ρ=0.95 → 0.203`, stable)

---

## Repository Structure

```text
DL-Project/
├── aegisnet/                         # Core DL Modules 1-5 + Ethical Hacking Mod 4 engine
│   ├── cnn_layers.py                 # Mod 3: Gabor V1, FFT/Direct Conv, Separable, LocallyConnected, AdaptivePool, RecurrentRefiner
│   ├── sequence_models.py            # Mod 1,2,4,5: BiLeakyGRU + BPTT, Bahdanau Attn, MHSA, TemporalConv1D, DAE, AdamW, MC-Dropout
│   ├── physics_sim.py                # Cyber-physical STFT spectrogram simulator
│   ├── model.py                      # Unified 3-phase training, open-set zero-day fusion & benchmarks
│   ├── deliverable_engine.py         # Ethical Hacking Mod 4: Exec Summary, Risk Model, Business Alignment, Remediation, 6-Slide Deck
│   ├── api.py                        # AegisNet FastAPI inference server
│   ├── train.py                      # CLI training & benchmark runner
│   └── cli.py                        # Live terminal viva demo
├── soundguard/                       # Real-World Product: SoundGuard Zero
│   ├── audio_io.py                   # Real WAV loader/resampler, 32-band STFT & playable WAV generator
│   ├── engine.py                     # Zero-shot self-calibrating Machine Acoustic Twin engine
│   └── server.py                     # FastAPI multipart WAV upload & live monitoring server
├── web/
│   ├── soundguard.html               # Interactive SoundGuard Zero App (Playable Presets + .WAV/.MP3 Upload + Live Mic)
│   └── index.html                    # Interactive AegisNet Forensics & Deep Learning Studio
├── real_samples/                     # 10 real playable 16-bit PCM WAV recordings (5 assets x healthy/fault)
├── artifacts/                        # Trained checkpoint (model_checkpoint.npz) & evaluation_summary.json
├── docs/
│   └── CAPSTONE_REPORT_AND_VIVA_GUIDE.md  # Full Capstone Report, Predicted Syllabus Map & Viva Q&A
├── tests/
│   ├── test_aegisnet.py              # Mathematical, BPTT gradient-check, zero-day & API test suite
│   └── test_soundguard.py            # Real WAV calibration, fault diagnosis & multipart upload test suite
├── AegisNet_Interactive_Lab.ipynb    # Runnable Jupyter / Google Colab notebook
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch SoundGuard Zero (Real-World Playable Presets + .WAV/.MP3 Upload + Live Mic)
uvicorn soundguard.server:app --host 0.0.0.0 --port 8000
# Open http://localhost:8000

# 3. Or launch the AegisNet Deep Learning Forensics Studio
uvicorn aegisnet.api:app --host 0.0.0.0 --port 8001
# Open http://localhost:8001

# 4. Run full verification test suites
python3 tests/test_aegisnet.py
python3 tests/test_soundguard.py

# 5. Live CLI viva demo (saves complete Ethical Hacking Deliverable to Markdown)
python3 -m aegisnet.cli --scenario zero_day_novel --duration 0.85 --out zero_day_report.md
```

See [docs/CAPSTONE_REPORT_AND_VIVA_GUIDE.md](docs/CAPSTONE_REPORT_AND_VIVA_GUIDE.md) for the complete syllabus-to-code mapping (Uploaded + Predicted Modules) and Viva Defense Q&A.
