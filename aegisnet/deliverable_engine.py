"""
Ethical Hacking Module 4 (Deliverable — CO4 / QUESTION_BANK_MODULE_4) Auto-Synthesis Engine.

Automatically transforms raw AegisNet Deep Learning forensic outputs (CNN segmentation masks,
BiLeakyGRU+Attention peak timestamps, Denoising Autoencoder zero-day Z-scores, and MC-Dropout
uncertainty) into a complete, structured Ethical Hacking Deliverable covering all 31 Question
Bank concepts:
  - Overall Document Structure (Q4, Q9, Q27, Q31)
  - Executive Summary for Management in plain business language (Q5, Q18, Q23, Q26)
  - Technical Findings with Multi-Modal Forensic Evidence (Q6, Q7, Q8, Q12, Q20, Q21)
  - Quantitative Risk-Prioritization Model (Q10, Q29)
  - Business Objectives Alignment Framework (Q13, Q19, Q25, Q28)
  - Actionable Remediation Table (Q11, Q24)
  - Executive Presentation Outline (Q14, Q22, Q30)
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List


SCENARIO_PLAYBOOKS: Dict[str, Dict[str, object]] = {
    "healthy": {
        "finding_id": "AEGIS-OBS-000",
        "severity_base": 0.5,
        "physical_impact": 0.5,
        "exploitability": 0.5,
        "executive_plain": (
            "All monitored acoustic, vibration, and electromagnetic sensor streams remain strictly "
            "within normal baseline tolerances. No unauthorized covert transmissions or physical "
            "process tampering were detected during this capture window."
        ),
        "technical_desc": (
            "Baseline multi-harmonic rotating-machinery signatures (fundamental ~120 Hz + 2nd/3rd "
            "harmonics + 60 Hz mains hum) match the Denoising Autoencoder's healthy manifold with "
            "low reconstruction error and zero coherent segmented anomaly clusters."
        ),
        "business_impact": "Zero disruption to plant operations, safety margins, or data confidentiality.",
        "alignment": {
            "Operational Continuity": "Nominal — 100% equipment availability maintained.",
            "Physical & Life Safety": "Nominal — no resonant stress or unsafe actuator excursion.",
            "IP & Key Confidentiality": "Nominal — no covert air-gap acoustic/RF leakage observed.",
            "Regulatory Compliance (IEC 62443 / ISO 27001)": "Compliant — continuous passive telemetry verified.",
        },
        "containment": "No containment required; continue automated continuous monitoring.",
        "remediation": "Archive telemetry baseline fingerprint for seasonal drift recalibration.",
        "owner": "OT Monitoring Operations",
        "sla": "Routine (Quarterly Baseline Audit)",
        "verification": "Confirm DAE reconstruction MSE remains below 3.2-sigma healthy threshold.",
    },
    "acoustic_exfil": {
        "finding_id": "AEGIS-CRIT-101",
        "severity_base": 8.6,
        "physical_impact": 6.5,
        "exploitability": 8.4,
        "executive_plain": (
            "An unauthorized hidden audio signal was detected coming from an air-gapped secure "
            "server rack. Malware appears to be modulating cooling-fan or buzzer vibrations at "
            "high frequencies to secretly transmit sensitive cryptographic keys or intellectual "
            "property across physical air gaps — completely bypassing network firewalls."
        ),
        "technical_desc": (
            "Gabor 0-deg horizontal orientation filters and Locally Connected high-frequency band "
            "detectors isolated narrowband 2-FSK carrier hopping bursts in the upper acoustic band. "
            "Bidirectional Leaky-GRU Bahdanau attention locked tightly onto the active bit-packet "
            "transmission window, corroborated by elevated Denoising Autoencoder residuals."
        ),
        "business_impact": (
            "Severe confidentiality breach: loss of HSM signing keys, proprietary blueprints, or "
            "regulated customer secrets despite strict network air-gapping, carrying high financial "
            "and legal penalties."
        ),
        "alignment": {
            "Operational Continuity": "Low immediate downtime, but requires emergency rack isolation.",
            "Physical & Life Safety": "Low direct physical hazard; hardware remains mechanically safe.",
            "IP & Key Confidentiality": "CRITICAL — active covert exfiltration across air-gap boundary.",
            "Regulatory Compliance (IEC 62443 / ISO 27001)": "Non-Compliant — mandatory 72-hour breach disclosure risk.",
        },
        "containment": (
            "Physically isolate RACK-SEC-02, sweep room for unauthorized microphones/smartphones, "
            "and place acoustic masking / Faraday baffles around the HSM enclosure."
        ),
        "remediation": (
            "Audit rack firmware/BMC & fan-controller PWM drivers; rotate all HSM keys; enforce "
            "hardware-locked constant-RPM fan controllers and ultrasonic room jammer monitors."
        ),
        "owner": "SecOps & Physical Infrastructure Security Lead",
        "sla": "Immediate (< 4 hours)",
        "verification": "Zero segmented high-band FSK energy across 24-hour post-remediation capture.",
    },
    "stuxnet_sabotage": {
        "finding_id": "AEGIS-CRIT-202",
        "severity_base": 9.4,
        "physical_impact": 9.8,
        "exploitability": 7.8,
        "executive_plain": (
            "Dangerous unauthorized speed changes were detected inside a high-speed industrial "
            "motor. Even if control-room dashboards report normal numbers, physical vibration "
            "sensors show the machine being pushed through damaging resonant frequencies — a classic "
            "sabotage pattern capable of destroying expensive machinery and endangering staff."
        ),
        "technical_desc": (
            "Gabor 45-deg diagonal filters detected a progressive mid-band frequency chirp sweep "
            "indicative of unauthorized Variable-Frequency Drive (VFD) RPM ramping. Recurrent "
            "pixel-label refinement segmented the diagonal sweep trajectory cleanly, while "
            "Teacher-Forcing vs Autoregressive rollout confirmed severe dynamical-system divergence."
        ),
        "business_impact": (
            "Catastrophic equipment destruction, prolonged unplanned plant outage (crores/millions "
            "in replacement + lost production), and direct mechanical safety hazard to floor engineers."
        ),
        "alignment": {
            "Operational Continuity": "CRITICAL — imminent unplanned shutdown or mechanical failure.",
            "Physical & Life Safety": "CRITICAL — structural resonance risks rotor fracture / operator injury.",
            "IP & Key Confidentiality": "Moderate — indicates compromised PLC/VFD programming credentials.",
            "Regulatory Compliance (IEC 62443 / OSHA)": "CRITICAL — mandatory industrial safety incident review.",
        },
        "containment": (
            "Trigger hardware emergency safe-stop interlock on VFD-07, switch PLC to manual local "
            "override, and disconnect engineering workstation from OT VLAN."
        ),
        "remediation": (
            "Reflash PLC ladder logic & VFD firmware from cryptographically signed offline golden "
            "images; enforce independent hardware RPM limit relays and IEC 62443 zone segmentation."
        ),
        "owner": "OT Control Systems Engineering & Plant Safety Officer",
        "sla": "Emergency (< 1 hour)",
        "verification": "Steady-state harmonic lock verified on independent out-of-band accelerometer.",
    },
    "power_sidechannel": {
        "finding_id": "AEGIS-HIGH-303",
        "severity_base": 8.0,
        "physical_impact": 7.4,
        "exploitability": 7.6,
        "executive_plain": (
            "Abnormal rhythmic electrical switching bursts were detected on a smart-grid power "
            "inverter controller. Attackers use these short broadband power spikes either to spy on "
            "internal operations (side-channel leakage) or to inject hidden control signals along "
            "shared power rails, threatening grid stability and telemetry trustworthiness."
        ),
        "technical_desc": (
            "Gabor 90-deg vertical impulse filters and 1D Temporal Convolutions captured periodic "
            "broadband switching transients spanning 320-920 Hz. Bahdanau attention spikes aligned "
            "precisely with each burst event, and DAE residuals isolated vertical impulsive bands."
        ),
        "business_impact": (
            "Compromised grid telemetry integrity, accelerated capacitor/inverter degradation, and "
            "potential covert command-and-control bridge into power distribution controllers."
        ),
        "alignment": {
            "Operational Continuity": "HIGH — power-quality distortion risks downstream breaker trips.",
            "Physical & Life Safety": "Moderate — thermal/electrical stress on power electronics.",
            "IP & Key Confidentiality": "HIGH — side-channel power profiling can leak secrets/state.",
            "Regulatory Compliance (NERC CIP / IEC 62443)": "HIGH — grid telemetry integrity violation.",
        },
        "containment": (
            "Engage EMI line filter / power-bus isolation on INV-BUS-11 and capture full PCAP + "
            "firmware memory snapshot from the inverter controller."
        ),
        "remediation": (
            "Install hardware power-line conditioning filters, patch inverter RTOS firmware, and "
            "enable randomized switching dithering to defeat side-channel modulation."
        ),
        "owner": "Grid Cybersecurity & Power Electronics Team",
        "sla": "Urgent (< 12 hours)",
        "verification": "Broadband impulsive transient count reduced to zero across load-step tests.",
    },
    "zero_day_novel": {
        "finding_id": "AEGIS-ZDAY-999",
        "severity_base": 9.6,
        "physical_impact": 9.5,
        "exploitability": 8.8,
        "executive_plain": (
            "AegisNet flagged a NEVER-BEFORE-SEEN physical anomaly on a critical hospital cryogenic "
            "compressor. Although this attack signature does not match any known threat database, "
            "our unsupervised AI baseline detected severe abnormal vibration and frequency weaving "
            "that strongly indicates a novel zero-day cyber-physical tampering attempt or imminent "
            "critical bearing failure."
        ),
        "technical_desc": (
            "Module 5 Denoising Autoencoder reported extreme out-of-manifold reconstruction residuals "
            "combined with high Open-Set latent centroid distance and elevated MC-Dropout epistemic "
            "uncertainty. Module 3 Recurrent Pixel-Label Refinement segmented dual counter-phase FM "
            "harmonic tracks plus a 42 Hz sub-harmonic bearing wobble without prior supervised labels."
        ),
        "business_impact": (
            "Extreme risk to life-safety critical cold-chain infrastructure (cryogenic medical "
            "storage / MRI cooling) coupled with unknown adversary capability requiring immediate "
            "incident response and forensic signature capture."
        ),
        "alignment": {
            "Operational Continuity": "CRITICAL — failure of MED-CRYO-01 disrupts clinical operations.",
            "Physical & Life Safety": "CRITICAL — loss of cryogenic temperature endangers patient care.",
            "IP & Key Confidentiality": "HIGH — unknown zero-day TTP suggests advanced persistent threat.",
            "Regulatory Compliance (HIPAA / Medical Device IEC 80001)": "CRITICAL — immediate escalation.",
        },
        "containment": (
            "Fail over to redundant backup cryogenic compressor immediately; quarantine MED-CRYO-01 "
            "controller and preserve raw waveform + firmware images for Tier-3 threat forensics."
        ),
        "remediation": (
            "Conduct full mechanical bearing inspection + firmware reverse engineering; enroll "
            "verified zero-day spectrogram signature into AegisNet supervised retraining pipeline."
        ),
        "owner": "CISO Incident Response & Biomedical Engineering Lead",
        "sla": "Emergency (< 30 minutes)",
        "verification": "Backup unit verified nominal; forensic root-cause sign-off before return to service.",
    },
}


def compute_risk_prioritization(analysis: Dict[str, object]) -> Dict[str, object]:
    """
    Ethical Hacking Module 4 Q10 & Q29: Quantitative Risk-Prioritization Model.
    Combines:
      - Base Physical & Business Impact (0-10)
      - Exploitability / Stealth Factor (0-10)
      - Model Confidence & DAE Anomaly Z-Score
      - Zero-Day Novelty Escalation Bonus
    """
    scenario = str(analysis["predicted_scenario"])
    pb = SCENARIO_PLAYBOOKS[scenario]

    if scenario == "healthy":
        return {
            "composite_score": 0.4,
            "severity_label": "Informational",
            "priority_tier": "P3 - Monitor",
            "physical_impact_score": 0.5,
            "exploitability_score": 0.5,
            "confidence_factor": round(float(analysis["confidence"]), 3),
            "zero_day_escalation": 0.0,
            "formula": "Risk = 0.45*Impact + 0.30*Exploitability + 0.25*(10*Confidence) + ZeroDayBonus",
        }

    impact = float(pb["physical_impact"])
    exploit = float(pb["exploitability"])
    conf = float(analysis["confidence"])
    zd_bonus = 0.7 if analysis["is_zero_day_alert"] else 0.0
    dae_boost = min(0.5, max(0.0, (float(analysis["dae_z_score"]) - 3.2) * 0.04))

    raw = 0.45 * impact + 0.30 * exploit + 0.25 * (10.0 * conf) + zd_bonus + dae_boost
    score = round(min(10.0, max(1.0, raw)), 2)

    if score >= 8.8:
        sev, tier = "Critical", "P0 - Immediate Emergency"
    elif score >= 7.2:
        sev, tier = "High", "P1 - Urgent (Same-Day)"
    elif score >= 4.5:
        sev, tier = "Medium", "P2 - Scheduled Fix"
    else:
        sev, tier = "Low", "P3 - Routine"

    return {
        "composite_score": score,
        "severity_label": sev,
        "priority_tier": tier,
        "physical_impact_score": impact,
        "exploitability_score": exploit,
        "confidence_factor": round(conf, 3),
        "zero_day_escalation": round(zd_bonus + dae_boost, 2),
        "formula": "Risk = min(10, 0.45*Impact + 0.30*Exploitability + 0.25*(10*Conf) + ZeroDayBonus + DAEBoost)",
    }


def generate_deliverable(analysis: Dict[str, object]) -> Dict[str, object]:
    """
    Synthesizes a complete, structured Ethical Hacking Deliverable (CO4) from live AegisNet inference.
    Returns both structured JSON sections AND a publication-ready Markdown report.
    """
    scenario = str(analysis["predicted_scenario"])
    pb = SCENARIO_PLAYBOOKS[scenario]
    risk = compute_risk_prioritization(analysis)
    meta = analysis["metadata"]
    region = analysis["forensic_region"]
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    evidence_items: List[Dict[str, str]] = [
        {
            "evidence_type": "Module 3 Segmented Time-Frequency Mask",
            "value": (
                f"Band {region['freq_range_hz'][0]:.0f}–{region['freq_range_hz'][1]:.0f} Hz | "
                f"Window {region['time_window_sec'][0]:.3f}–{region['time_window_sec'][1]:.3f} s | "
                f"Mask Coverage {analysis['anomalous_area_pct']:.1f}%"
            ),
            "source_layer": "Gabor V1 + SeparableConv2D + RecurrentMaskRefiner (3 iterations)",
        },
        {
            "evidence_type": "Module 4 Temporal Attention Proof",
            "value": (
                f"Peak Bahdanau Attention at t = {region['peak_attention_sec']:.3f} s "
                f"(weight α = {region['peak_attention_weight']:.4f})"
            ),
            "source_layer": "Bidirectional Leaky-GRU + Bahdanau Additive Attention",
        },
        {
            "evidence_type": "Module 5 Zero-Day Manifold Deviation",
            "value": (
                f"DAE Top-K MSE = {analysis['dae_anomaly_score']:.5f} vs threshold "
                f"{analysis['dae_threshold']:.5f} (Z = {analysis['dae_z_score']:+.2f}σ; "
                f"Open-Set Ratio = {analysis['open_set_dist_ratio']:.2f}x)"
            ),
            "source_layer": "Healthy-Only Denoising Autoencoder + Latent Hypersphere Monitor",
        },
        {
            "evidence_type": "Module 2 Bayesian Epistemic Uncertainty",
            "value": (
                f"MC-Dropout Uncertainty = {analysis['epistemic_uncertainty']:.3f} | "
                f"Predictive Entropy = {analysis['predictive_entropy']:.3f} | "
                f"Signal Attack SNR = {meta.get('attack_snr_db', 0.0)} dB"
            ),
            "source_layer": "12-Pass Stochastic MC-Dropout MLP Head",
        },
    ]

    remediation_table = [
        {
            "finding_id": pb["finding_id"],
            "vulnerability": meta.get("title", scenario),
            "severity": f"{risk['severity_label']} ({risk['composite_score']}/10)",
            "business_impact": pb["business_impact"],
            "immediate_containment": pb["containment"],
            "corrective_action": pb["remediation"],
            "owner": pb["owner"],
            "sla": pb["sla"],
            "verification": pb["verification"],
        }
    ]

    presentation_outline = [
        {
            "slide": 1,
            "title": "Executive Threat Snapshot & Risk Posture",
            "audience": "CISO / Plant Director / Board",
            "talking_points": [
                f"Asset: {meta.get('asset', 'Monitored OT Asset')} — Status: {risk['severity_label']} ({risk['priority_tier']})",
                f"Plain-language impact: {pb['executive_plain']}",
            ],
        },
        {
            "slide": 2,
            "title": "Why Traditional Network Firewalls Missed This",
            "audience": "Security & OT Leadership",
            "talking_points": [
                f"Attack vector: {meta.get('category', 'Cyber-Physical Side-Channel')} ({meta.get('kill_chain_stage', 'N/A')})",
                "Operates across physical acoustic/vibration/power channels rather than standard TCP/IP packets.",
            ],
        },
        {
            "slide": 3,
            "title": "Forensic Visual Evidence (AegisNet AI Proof)",
            "audience": "Engineering & Incident Response",
            "talking_points": [
                f"Spectrogram segmentation pinpointed {region['freq_range_hz'][0]:.0f}-{region['freq_range_hz'][1]:.0f} Hz during {region['time_window_sec'][0]:.3f}-{region['time_window_sec'][1]:.3f} s.",
                f"BiLeakyGRU Attention peaked at t={region['peak_attention_sec']:.3f} s; DAE residual Z={analysis['dae_z_score']:+.2f}σ.",
            ],
        },
        {
            "slide": 4,
            "title": "Quantitative Risk Prioritization & Business Alignment",
            "audience": "Risk Committee & Management",
            "talking_points": [
                f"Composite Risk Score: {risk['composite_score']}/10 (Impact {risk['physical_impact_score']}, Exploitability {risk['exploitability_score']}).",
                f"Primary business pillar affected: {meta.get('business_domain', 'Operations')}.",
            ],
        },
        {
            "slide": 5,
            "title": "Immediate Containment & Permanent Remediation Plan",
            "audience": "OT Operations & SecOps",
            "talking_points": [
                f"Containment ({pb['sla']}): {pb['containment']}",
                f"Permanent Fix ({pb['owner']}): {pb['remediation']}",
            ],
        },
        {
            "slide": 6,
            "title": "Verification Metrics & Continuous Hardening Roadmap",
            "audience": "All Stakeholders",
            "talking_points": [
                f"Closure Criteria: {pb['verification']}",
                "Continuous passive AegisNet monitoring + quarterly baseline manifold recalibration.",
            ],
        },
    ]

    # Render full Markdown deliverable document (Mod 4 Q31 complete document structure)
    md_lines = [
        f"# AegisNet Cyber-Physical Penetration & Forensics Deliverable",
        f"**Document ID:** `{pb['finding_id']}` | **Generated:** {now_iso} | **Classification:** CONFIDENTIAL",
        f"**Monitored Asset:** {meta.get('asset', 'Industrial OT Asset')} | **Risk Tier:** **{risk['priority_tier']}** (`{risk['composite_score']}/10` — {risk['severity_label']})",
        "",
        "---",
        "",
        "## 1. Executive Summary (Management View)",
        str(pb["executive_plain"]),
        "",
        f"- **Business Impact:** {pb['business_impact']}",
        f"- **Recommended Leadership Action ({pb['sla']}):** {pb['containment']}",
        f"- **AI Detection Confidence:** {analysis['confidence']*100:.1f}% (Zero-Day Novelty Flag: `{'ACTIVE' if analysis['is_zero_day_alert'] else 'Inactive'}`)",
        "",
        "## 2. Technical Finding & Forensic Evidence",
        f"### {pb['finding_id']}: {meta.get('title', scenario)}",
        f"- **Kill-Chain Mapping:** {meta.get('kill_chain_stage', 'N/A')}",
        f"- **Technical Analysis:** {pb['technical_desc']}",
        "",
        "| Evidence Type | Measured Forensic Value | AegisNet Source Layer |",
        "|---|---|---|",
    ]
    for ev in evidence_items:
        md_lines.append(f"| {ev['evidence_type']} | {ev['value']} | {ev['source_layer']} |")

    md_lines.extend([
        "",
        "## 3. Quantitative Risk-Prioritization Model",
        f"- **Composite Risk Score:** **{risk['composite_score']} / 10.0** ({risk['severity_label']} — `{risk['priority_tier']}`)",
        f"- **Model Formula:** `{risk['formula']}`",
        f"- **Components:** Physical Impact = `{risk['physical_impact_score']}`, Exploitability = `{risk['exploitability_score']}`, Model Confidence = `{risk['confidence_factor']}`, Zero-Day/DAE Escalation = `+{risk['zero_day_escalation']}`",
        "",
        "## 4. Alignment with Organizational Business Objectives",
        "| Business Objective Pillar | Assessment & Impact Alignment |",
        "|---|---|",
    ])
    for pillar, desc in pb["alignment"].items():
        md_lines.append(f"| **{pillar}** | {desc} |")

    md_lines.extend([
        "",
        "## 5. Actionable Remediation Table",
        "| ID | Finding | Severity | Immediate Containment | Corrective Action | Owner | SLA | Verification |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for row in remediation_table:
        md_lines.append(
            f"| {row['finding_id']} | {row['vulnerability']} | {row['severity']} | "
            f"{row['immediate_containment']} | {row['corrective_action']} | {row['owner']} | {row['sla']} | {row['verification']} |"
        )

    md_lines.extend([
        "",
        "## 6. Stakeholder Presentation Outline (6-Slide Deck)",
    ])
    for sl in presentation_outline:
        md_lines.append(f"### Slide {sl['slide']}: {sl['title']} *(Audience: {sl['audience']})*")
        for tp in sl["talking_points"]:
            md_lines.append(f"- {tp}")

    markdown_report = "\n".join(md_lines)

    return {
        "document_id": pb["finding_id"],
        "generated_at": now_iso,
        "asset": meta.get("asset", "Industrial OT Asset"),
        "scenario_title": meta.get("title", scenario),
        "executive_summary": {
            "plain_language_brief": pb["executive_plain"],
            "business_impact": pb["business_impact"],
            "recommended_action": pb["containment"],
            "sla": pb["sla"],
        },
        "technical_finding": {
            "finding_id": pb["finding_id"],
            "category": meta.get("category", "Cyber-Physical"),
            "kill_chain_stage": meta.get("kill_chain_stage", "N/A"),
            "description": pb["technical_desc"],
            "evidence": evidence_items,
        },
        "risk_prioritization": risk,
        "business_alignment": pb["alignment"],
        "remediation_table": remediation_table,
        "presentation_outline": presentation_outline,
        "markdown_report": markdown_report,
    }
