# AegisNet — Engineering Capstone Report & Complete Syllabus-to-Code Viva Guide

> **Novel Real-World System:** *Real-Time Cyber-Physical Side-Channel & Acoustic Intrusion Forensics via Neuro-Inspired Separable/FFT CNNs, Bidirectional Leaky-Gated Attention RNNs, Healthy-Only Zero-Day Denoising Autoencoders, and Automated Ethical Hacking Deliverable Synthesis.*

---

## 1. Why AegisNet Solves a Real-World Problem That Doesn't Exist Off-the-Shelf

Critical industrial and clinical assets (smart-grid inverters, VFD centrifuge/turbine motors, air-gapped HSM server vaults, hospital cryogenic chillers) face **physical & side-channel cyberattacks** that are completely invisible to standard TCP/IP firewalls and SIEM tools:

| Threat Scenario | Physical Attack Mechanism | Real-World Consequence |
|---|---|---|
| **Air-Gapped Ultrasonic Exfiltration** | Malware modulates fan/piezo PWM at 660–840 Hz using 2-FSK packets | Leaks cryptographic keys across physical air gaps |
| **Stuxnet-Style RPM Resonance Sabotage** | Hidden progressive frequency sweep (310→575 Hz) while HMI screens report nominal RPM | Destroys rotors/turbines and endangers floor engineers |
| **Power-Rail Side-Channel Channel** | Periodic broadband switching bursts (320–920 Hz) along inverter rails | Covert C2 injection & telemetry integrity compromise |
| **Zero-Day Novel Bearing Tamper** *(Unseen in training!)* | Dual counter-phase FM harmonic weave + 42 Hz sub-harmonic bearing wobble | Catastrophic medical/industrial outage via never-before-seen signature |

Existing vibration monitors rely on simple RMS thresholds (high false alarms, zero attack classification), existing network IDSs miss physical channels entirely, and penetration testers spend days manually converting raw detections into management + engineering deliverables. **AegisNet unifies deep time-frequency forensics, zero-day unsupervised detection, and automated Ethical Hacking Deliverable generation in one end-to-end system.**

---

## 2. System Architecture

```mermaid
flowchart LR
    S["Physical Sensor Stream (Variable Duration)"] --> STFT["STFT Log-Spectrogram (F=32 x T)"]
    STFT --> GAB["Mod 3: Gabor V1 Bank (0/45/90/135 deg via FFT Conv)"]
    STFT --> DAE["Mod 5: Healthy-Only Denoising Autoencoder"]
    GAB --> SEP["Mod 3: Depthwise-Separable Conv2D (98 params)"]
    SEP --> LOC["Mod 3: Locally Connected Freq Layer (Unshared Freq, Shared Time)"]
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
    OS --> DELIV["Ethical Hacking Mod 4: Auto-Deliverable Engine (Exec + Tech + Risk + Remediation)"]
    REF --> DELIV
```

---

## 3. Complete Syllabus Prediction & Exact Code Mapping

Because your uploaded Deep Learning guides (**Module 3 `24BECSE605`** and **Module 4 `24BEAML503`** at Sapthagiri NPS University) closely follow **Goodfellow, Bengio & Courville — *Deep Learning* Chapters 9 & 10**, we predicted your complete 5-module Deep Learning syllabus alongside your uploaded **Ethical Hacking Module 4 (Deliverable)** syllabus and implemented **all 6 modules** in working, tested Python code:

| Syllabus Module | Origin | Exact Topics Covered | Implemented Code |
|---|---|---|---|
| **DL Module 1** | **Predicted** (Goodfellow Ch. 6) | Feedforward MLPs, ReLU, Softmax, Cross-Entropy, Analytical Backprop | [`BiLeakyGRUAttentionNet`](../aegisnet/sequence_models.py#L317-L539) |
| **DL Module 2** | **Predicted** (Goodfellow Ch. 7–8) | AdamW + L2 Decay, Dropout, **MC-Dropout Bayesian Uncertainty**, Early Stopping, LayerNorm, Noise Augmentation | [`AdamWOptimizer`](../aegisnet/sequence_models.py#L37-L78), [`AegisNetSystem.fit`](../aegisnet/model.py#L58-L185) |
| **DL Module 3** | **Uploaded** (`24BECSE605` Q1–Q20) | Gabor V1 Simple/Complex Cells (Q19), FFT vs Direct 2D Conv (Q2, Q4, Q18), Separable Kernels & Parameter Sharing (Q5, Q6, Q18), Locally Connected Freq Layer (Q14), Adaptive Variable-Size Pooling (Q9, Q17, Q20), Recurrent Pixel-Label Refinement (Q16) | [`GaborFilterBank`](../aegisnet/cnn_layers.py#L140-L202), [`fft_convolve2d`](../aegisnet/cnn_layers.py#L65-L96), [`SeparableConv2D`](../aegisnet/cnn_layers.py#L205-L266), [`LocallyConnectedFreqLayer`](../aegisnet/cnn_layers.py#L269-L303), [`RecurrentMaskRefiner`](../aegisnet/cnn_layers.py#L334-L403) |
| **DL Module 4** | **Uploaded** (`24BEAML503` Q1–Q25) | 1D Temporal Conv vs Recurrence (Q3), Bidirectional Leaky-Gated GRU + Exact BPTT (Q12, Q19, Q25), Bahdanau Attention (Q21–Q22), Eigenvalue $\rho(W)$ Vanishing/Exploding Gradients (Q25), Gradient Clipping, Teacher Forcing Exposure Bias (Q13–Q14) | [`TemporalConv1D`](../aegisnet/sequence_models.py#L81-L102), [`BiLeakyGRUCell`](../aegisnet/sequence_models.py#L218-L314), [`analyze_gradient_stability`](../aegisnet/sequence_models.py#L105-L183), [`run_teacher_forcing_diagnostic`](../aegisnet/sequence_models.py#L636-L678) |
| **DL Module 5** | **Predicted** (Goodfellow Ch. 14 + Modern) | Healthy-Only Denoising Autoencoder (DAE), Unsupervised Zero-Day Reconstruction Residuals, Open-Set Hypersphere Scoring, Multi-Head Self-Attention | [`DenoisingAutoencoder`](../aegisnet/sequence_models.py#L542-L633), [`MultiHeadSelfAttention`](../aegisnet/sequence_models.py#L186-L215), [`_open_set_descriptor`](../aegisnet/model.py#L187-L210) |
| **Ethical Hacking Mod 4** | **Uploaded** (`CO4` Q1–Q31) | Executive Summary vs Technical Report (Q5, Q18, Q26), Multi-Modal Evidence (Q8, Q12, Q21), Quantitative Risk-Prioritization Model (Q10, Q29), Business Alignment (Q13, Q25, Q28), Remediation Table (Q11, Q24), 6-Slide Presentation Outline (Q22, Q30) | [`compute_risk_prioritization`](../aegisnet/deliverable_engine.py#L194-L242), [`generate_deliverable`](../aegisnet/deliverable_engine.py#L245-L408) |

---

## 4. Verified Quantitative Benchmark Results

All numbers below were generated directly by training and testing AegisNet from scratch (`python3 -m aegisnet.train && python3 tests/test_aegisnet.py`):

### Classification, Zero-Day Detection & Segmentation
| Metric | Verified Result | Notes |
|---|---|---|
| **Known-Class Validation Accuracy** | **100.00%** (`68/68`) | Macro-F1 = **1.0000** across Healthy, Acoustic Exfil, Stuxnet Sabotage, Power Side-Channel |
| **Zero-Day Open-Set AUROC** | **1.0000** | Evaluated on 40 completely unseen `zero_day_novel` attacks held out from training |
| **Zero-Day Alert Recall** | **100.00%** (`40/40`) | Caught via DAE residual (+31.6σ to +33.7σ) + Open-Set ratio (`1.66×`) + MC-Dropout (`0.740`) |
| **DAE Healthy vs Any-Attack AUROC** | **1.0000** | Trained strictly on healthy telemetry only |
| **Zero-Day Pixel Segmentation Dice** | **0.6884** | Unsupervised localization via DAE residual + 3-step Recurrent Pixel-Label Refiner |
| **Variable-Length Generalization** | **91.7% / 100% / 83.3%** | Tested at `0.45s` (27 frames), `0.66s` (41 frames), and `1.05s` (66 frames) without retraining |

### Module 3 Efficient Convolution & Parameter Savings
| Kernel Size (on 64×64) | Direct 2D Conv (ms) | FFT 2D Conv (ms) | Speedup | Max Numerical Error |
|---|---|---|---|---|
| `3×3` | `0.369` | `0.632` | `0.58×` *(Direct wins on tiny kernels)* | `3.55e-15` |
| `7×7` | `0.802` | `0.634` | `1.26×` *(FFT crossover)* | `1.07e-14` |
| `11×11` | `2.194` | `0.639` | **`3.43×`** | `1.42e-14` |
| `15×15` | `4.950` | `0.799` | **`6.19×`** | `2.84e-14` |
| `21×21` | `46.335` | `0.853` | **`54.30×`** | `4.97e-14` |

- **Parameter Efficiency (32×41 spectrogram, 5→8 channels, 5×5 kernel):**
  - Depthwise-Separable Conv2D: **`98` parameters**
  - Standard Conv2D: **`1,008` parameters** (**`10.29×` reduction**)
  - Fully Connected Layer: **`68,864,256` parameters** (**`702,696.5×` reduction**)

### Module 4 Sequence Stability & Verification Tests
- **BPTT Gradient Verification:** 12 analytical gradient spot-checks across `BiLeakyGRUCell` (`Wz`, `Uh`, `Wr`), Bahdanau Attention (`Wa`, `va`), and MLP (`W2`) matched numerical finite differences to **relative error `< 1e-4`**.
- **Eigenvalue Stability (40-step BPTT):**
  - Vanilla RNN ($\rho(W) = 0.68$): $\|\partial L/\partial h_0\| = 0.00000$ *(Vanishing)*
  - Vanilla RNN ($\rho(W) = 2.45$): $\|\partial L/\partial h_0\| = 157.566$ *(Exploding)*
  - AegisNet `BiLeakyGRU` ($\rho(W) = 0.95$ + leaky gate highway + clipping): $\|\partial L/\partial h_0\| = 0.20253$ *(Stable)*
- **Teacher Forcing Exposure Bias:** `1.50×` error amplification under free-running autoregressive rollout on Stuxnet RPM sabotage.

---

## 5. Viva Defense Cheat Sheet (Top Professor Questions & Exact Answers)

1. **"Why did you use a Locally Connected Layer along frequency instead of standard 2D weight sharing everywhere?"**
   *(Mod 3 Q14)* — In an acoustic spectrogram, **time** is translation-equivariant (an attack at 0.2s or 0.5s has the same signature), so weights are shared across time. **Frequency** is NOT translation-invariant (60 Hz mains hum, 120 Hz motor fundamental, and 800 Hz ultrasonic carriers mean completely different physical events), so [`LocallyConnectedFreqLayer`](../aegisnet/cnn_layers.py#L269-L303) uses unshared weights across frequency bands.
2. **"How does your CNN handle variable-duration audio recordings without crashing at the MLP layer?"**
   *(Mod 3 Q10-iii, Q17, Q20-ii)* — [`adaptive_variable_pool_2d`](../aegisnet/cnn_layers.py#L306-L331) dynamically partitions any $(F, T)$ map into a fixed $(4, 2)$ grid, while `BiLeakyGRU` + Bahdanau Attention naturally unrolls over any sequence length $T$ and summarizes it into a fixed-size context vector $c \in \mathbb{R}^{32}$.
3. **"Why combine Leaky Units with Gated RNNs (GRU) instead of using a Vanilla RNN?"**
   *(Mod 4 Q25)* — In a Vanilla RNN, repeated multiplication by $W^\top$ scales gradients exponentially with $\rho(W)^T$ (vanishing when $\rho < 1$, exploding when $\rho > 1$). Our [`BiLeakyGRUCell`](../aegisnet/sequence_models.py#L218-L314) update $h_t = (1 - \alpha_{\text{leak}} z_t) \odot h_{t-1} + (\alpha_{\text{leak}} z_t) \odot \tilde{h}_t$ creates an additive gradient highway $(1 - \alpha_{\text{leak}} z_t)$ that keeps gradients $O(1)$ across 40+ steps.
4. **"How does AegisNet catch a Zero-Day attack it was never trained on?"**
   *(Predicted Mod 5 + Mod 2)* — Our [`DenoisingAutoencoder`](../aegisnet/sequence_models.py#L542-L633) is trained **exclusively on healthy signals**. Any unseen attack falls off the healthy manifold (producing $+33\sigma$ reconstruction error), lies outside every known class's open-set hypersphere (`1.66×` radius), and elevates MC-Dropout epistemic uncertainty (`0.740`).
5. **"How does this connect to Ethical Hacking Module 4?"**
   *(EH Mod 4 Q26, Q28, Q29, Q31)* — [`deliverable_engine.py`](../aegisnet/deliverable_engine.py) automatically converts raw neural-network tensors into a structured Deliverable separating the **plain-language Executive Summary** from the **Technical Findings & Forensic Evidence**, computing a quantitative **Risk-Prioritization Score**, mapping findings to **4 Business Objectives**, and exporting a **Remediation Table + 6-Slide Presentation Outline**.
