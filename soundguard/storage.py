"""
Persistent Storage Layer for SoundGuard Zero (SQLite + NumPy Twin Weight Checkpoints).

Persists:
  1. Calibrated Machine Acoustic Twins (`artifacts/twins/<machine_id>.npz` + metadata table)
     so custom user-calibrated machines survive server restarts.
  2. Full Inspection & Audit History Ledger (`inspections` table) tracking Health Index,
     DAE Z-Score, Risk Score, Avoided Loss (INR), and complete Deliverable reports over time.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
from typing import Dict, List, Optional

import numpy as np

from aegisnet.sequence_models import DenoisingAutoencoder


class SoundGuardStore:
    """Thread-safe WAL-enabled SQLite + NPZ persistence for SoundGuard Zero."""

    def __init__(self, db_path: Path, twins_dir: Path):
        self.db_path = db_path
        self.twins_dir = twins_dir
        self._lock = threading.RLock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.twins_dir.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS machines (
                    machine_id TEXT PRIMARY KEY,
                    asset_name TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    replacement_cost_inr INTEGER NOT NULL,
                    downtime_cost_per_day_inr INTEGER NOT NULL,
                    calibrated_at TEXT NOT NULL,
                    calibration_loss_end REAL NOT NULL,
                    healthy_dae_mse REAL NOT NULL,
                    zero_day_threshold_mse REAL NOT NULL,
                    baseline_stats_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    machine_id TEXT NOT NULL,
                    asset_name TEXT NOT NULL,
                    source TEXT NOT NULL,
                    diagnosis_key TEXT NOT NULL,
                    diagnosis_title TEXT NOT NULL,
                    is_anomalous INTEGER NOT NULL,
                    health_score_pct REAL NOT NULL,
                    dae_z_score REAL NOT NULL,
                    risk_score REAL NOT NULL,
                    severity TEXT NOT NULL,
                    avoided_loss_inr INTEGER NOT NULL,
                    inference_ms REAL NOT NULL,
                    document_id TEXT NOT NULL,
                    markdown_report TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_inspections_machine_id
                    ON inspections(machine_id, id DESC);
                CREATE INDEX IF NOT EXISTS idx_inspections_severity
                    ON inspections(severity, id DESC);
                """
            )

    def save_twin(
        self,
        machine_id: str,
        asset_name: str,
        domain: str,
        replacement_cost_inr: int,
        downtime_cost_per_day_inr: int,
        calibrated_at: str,
        calibration_loss_end: float,
        dae: DenoisingAutoencoder,
        baseline_gabor_energy: np.ndarray,
        baseline_stats: Dict[str, float],
    ) -> None:
        safe_id = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in machine_id)
        npz_path = self.twins_dir / f"{safe_id}.npz"
        np.savez_compressed(
            npz_path,
            We=dae.params["We"],
            be=dae.params["be"],
            Wd=dae.params["Wd"],
            bd=dae.params["bd"],
            stats=np.array([dae.healthy_mean_err, dae.healthy_std_err, dae.threshold_zero_day], dtype=np.float64),
            gabor=baseline_gabor_energy.astype(np.float64),
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO machines (
                    machine_id, asset_name, domain, replacement_cost_inr,
                    downtime_cost_per_day_inr, calibrated_at, calibration_loss_end,
                    healthy_dae_mse, zero_day_threshold_mse, baseline_stats_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(machine_id) DO UPDATE SET
                    asset_name=excluded.asset_name,
                    domain=excluded.domain,
                    replacement_cost_inr=excluded.replacement_cost_inr,
                    downtime_cost_per_day_inr=excluded.downtime_cost_per_day_inr,
                    calibrated_at=excluded.calibrated_at,
                    calibration_loss_end=excluded.calibration_loss_end,
                    healthy_dae_mse=excluded.healthy_dae_mse,
                    zero_day_threshold_mse=excluded.zero_day_threshold_mse,
                    baseline_stats_json=excluded.baseline_stats_json
                """,
                (
                    machine_id,
                    asset_name,
                    domain,
                    int(replacement_cost_inr),
                    int(downtime_cost_per_day_inr),
                    calibrated_at,
                    float(calibration_loss_end),
                    float(dae.healthy_mean_err),
                    float(dae.threshold_zero_day),
                    json.dumps(baseline_stats),
                ),
            )

    def load_all_twins(self) -> List[Dict[str, object]]:
        out: List[Dict[str, object]] = []
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM machines ORDER BY calibrated_at DESC").fetchall()
        for row in rows:
            mid = str(row["machine_id"])
            safe_id = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in mid)
            npz_path = self.twins_dir / f"{safe_id}.npz"
            if not npz_path.exists():
                continue
            arrs = np.load(npz_path)
            dae = DenoisingAutoencoder(n_freq=32, latent_dim=arrs["be"].shape[0])
            dae.params["We"] = arrs["We"]
            dae.params["be"] = arrs["be"]
            dae.params["Wd"] = arrs["Wd"]
            dae.params["bd"] = arrs["bd"]
            st = arrs["stats"]
            dae.healthy_mean_err, dae.healthy_std_err, dae.threshold_zero_day = float(st[0]), float(st[1]), float(st[2])
            out.append({
                "machine_id": mid,
                "asset_name": str(row["asset_name"]),
                "domain": str(row["domain"]),
                "replacement_cost_inr": int(row["replacement_cost_inr"]),
                "downtime_cost_per_day_inr": int(row["downtime_cost_per_day_inr"]),
                "calibrated_at": str(row["calibrated_at"]),
                "calibration_loss_end": float(row["calibration_loss_end"]),
                "dae": dae,
                "baseline_gabor_energy": arrs["gabor"],
                "baseline_stats": json.loads(str(row["baseline_stats_json"])),
            })
        return out

    def list_machines_meta(self) -> List[Dict[str, object]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.*,
                       (SELECT COUNT(*) FROM inspections i WHERE i.machine_id = m.machine_id) AS inspection_count,
                       (SELECT health_score_pct FROM inspections i WHERE i.machine_id = m.machine_id ORDER BY id DESC LIMIT 1) AS last_health_pct,
                       (SELECT severity FROM inspections i WHERE i.machine_id = m.machine_id ORDER BY id DESC LIMIT 1) AS last_severity
                FROM machines m
                ORDER BY m.calibrated_at DESC
                """
            ).fetchall()
        return [
            {
                "machine_id": str(r["machine_id"]),
                "asset_name": str(r["asset_name"]),
                "domain": str(r["domain"]),
                "replacement_cost_inr": int(r["replacement_cost_inr"]),
                "downtime_cost_per_day_inr": int(r["downtime_cost_per_day_inr"]),
                "calibrated_at": str(r["calibrated_at"]),
                "healthy_dae_mse": round(float(r["healthy_dae_mse"]), 6),
                "zero_day_threshold_mse": round(float(r["zero_day_threshold_mse"]), 6),
                "baseline_stats": json.loads(str(r["baseline_stats_json"])),
                "inspection_count": int(r["inspection_count"]),
                "last_health_pct": r["last_health_pct"],
                "last_severity": r["last_severity"],
            }
            for r in rows
        ]

    def delete_twin(self, machine_id: str) -> bool:
        safe_id = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in machine_id)
        npz_path = self.twins_dir / f"{safe_id}.npz"
        if npz_path.exists():
            npz_path.unlink()
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM machines WHERE machine_id = ?", (machine_id,))
            return cur.rowcount > 0

    def log_inspection(self, record: Dict[str, object], source: str = "api") -> int:
        deliv = record["deliverable"]
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO inspections (
                    created_at, machine_id, asset_name, source, diagnosis_key,
                    diagnosis_title, is_anomalous, health_score_pct, dae_z_score,
                    risk_score, severity, avoided_loss_inr, inference_ms,
                    document_id, markdown_report
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(deliv["generated_at"]),
                    str(record["machine_id"]),
                    str(record["asset_name"]),
                    source,
                    str(record["diagnosis_key"]),
                    str(record["diagnosis_title"]),
                    1 if record["is_anomalous"] else 0,
                    float(record["health_score_pct"]),
                    float(record["dae_z_score"]),
                    float(record["risk_score"]),
                    str(record["severity"]),
                    int(record["avoided_loss_inr"]),
                    float(record.get("inference_ms", 0.0)),
                    str(deliv["document_id"]),
                    str(deliv["markdown_report"]),
                ),
            )
            return int(cur.lastrowid)

    def list_history(self, limit: int = 30, machine_id: Optional[str] = None) -> List[Dict[str, object]]:
        with self._connect() as conn:
            if machine_id:
                rows = conn.execute(
                    "SELECT * FROM inspections WHERE machine_id = ? ORDER BY id DESC LIMIT ?",
                    (machine_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM inspections ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "created_at": str(r["created_at"]),
                "machine_id": str(r["machine_id"]),
                "asset_name": str(r["asset_name"]),
                "source": str(r["source"]),
                "diagnosis_key": str(r["diagnosis_key"]),
                "diagnosis_title": str(r["diagnosis_title"]),
                "is_anomalous": bool(r["is_anomalous"]),
                "health_score_pct": float(r["health_score_pct"]),
                "dae_z_score": float(r["dae_z_score"]),
                "risk_score": float(r["risk_score"]),
                "severity": str(r["severity"]),
                "avoided_loss_inr": int(r["avoided_loss_inr"]),
                "inference_ms": float(r["inference_ms"]),
                "document_id": str(r["document_id"]),
                "markdown_report": str(r["markdown_report"]),
            }
            for r in rows
        ]

    def get_inspection(self, inspection_id: int) -> Optional[Dict[str, object]]:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
        if r is None:
            return None
        return {
            "id": int(r["id"]),
            "created_at": str(r["created_at"]),
            "machine_id": str(r["machine_id"]),
            "asset_name": str(r["asset_name"]),
            "source": str(r["source"]),
            "diagnosis_key": str(r["diagnosis_key"]),
            "diagnosis_title": str(r["diagnosis_title"]),
            "is_anomalous": bool(r["is_anomalous"]),
            "health_score_pct": float(r["health_score_pct"]),
            "dae_z_score": float(r["dae_z_score"]),
            "risk_score": float(r["risk_score"]),
            "severity": str(r["severity"]),
            "avoided_loss_inr": int(r["avoided_loss_inr"]),
            "inference_ms": float(r["inference_ms"]),
            "document_id": str(r["document_id"]),
            "markdown_report": str(r["markdown_report"]),
        }

    def update_machine_threshold(self, machine_id: str, new_threshold_mse: float, dae: DenoisingAutoencoder, baseline_gabor: np.ndarray) -> bool:
        safe_id = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in machine_id)
        npz_path = self.twins_dir / f"{safe_id}.npz"
        if npz_path.exists():
            np.savez_compressed(
                npz_path,
                We=dae.params["We"],
                be=dae.params["be"],
                Wd=dae.params["Wd"],
                bd=dae.params["bd"],
                stats=np.array([dae.healthy_mean_err, dae.healthy_std_err, new_threshold_mse], dtype=np.float64),
                gabor=baseline_gabor.astype(np.float64),
            )
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE machines SET zero_day_threshold_mse = ? WHERE machine_id = ?",
                (float(new_threshold_mse), machine_id),
            )
            return cur.rowcount > 0

    def get_analytics(self) -> Dict[str, object]:
        with self._connect() as conn:
            totals = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_inspections,
                    SUM(CASE WHEN is_anomalous = 1 THEN 1 ELSE 0 END) AS total_alerts,
                    AVG(health_score_pct) AS avg_health_pct,
                    AVG(inference_ms) AS avg_inference_ms,
                    COALESCE(SUM(avoided_loss_inr), 0) AS cumulative_avoided_inr
                FROM inspections
                """
            ).fetchone()
            by_machine = conn.execute(
                """
                SELECT
                    machine_id,
                    asset_name,
                    COUNT(*) AS runs,
                    AVG(health_score_pct) AS avg_health,
                    MAX(risk_score) AS max_risk,
                    SUM(CASE WHEN is_anomalous = 1 THEN 1 ELSE 0 END) AS alerts
                FROM inspections
                GROUP BY machine_id, asset_name
                ORDER BY runs DESC
                """
            ).fetchall()
            recent_trend = conn.execute(
                "SELECT id, created_at, machine_id, health_score_pct, dae_z_score, risk_score FROM inspections ORDER BY id DESC LIMIT 20"
            ).fetchall()

        total_n = int(totals["total_inspections"] or 0)
        alerts_n = int(totals["total_alerts"] or 0)
        return {
            "total_inspections": total_n,
            "total_alerts": alerts_n,
            "alert_rate_pct": round((alerts_n / max(total_n, 1)) * 100.0, 1),
            "avg_health_pct": round(float(totals["avg_health_pct"] or 100.0), 1),
            "avg_inference_ms": round(float(totals["avg_inference_ms"] or 0.0), 2),
            "cumulative_avoided_inr": int(totals["cumulative_avoided_inr"] or 0),
            "by_machine": [
                {
                    "machine_id": str(r["machine_id"]),
                    "asset_name": str(r["asset_name"]),
                    "runs": int(r["runs"]),
                    "avg_health_pct": round(float(r["avg_health"]), 1),
                    "max_risk": round(float(r["max_risk"]), 2),
                    "alerts": int(r["alerts"]),
                }
                for r in by_machine
            ],
            "recent_trend": [
                {
                    "id": int(r["id"]),
                    "created_at": str(r["created_at"]),
                    "machine_id": str(r["machine_id"]),
                    "health_score_pct": float(r["health_score_pct"]),
                    "dae_z_score": float(r["dae_z_score"]),
                    "risk_score": float(r["risk_score"]),
                }
                for r in reversed(recent_trend)
            ],
        }

    def export_history_csv(self, limit: int = 200) -> str:
        import csv
        import io as _io

        rows = self.list_history(limit=limit)
        buf = _io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "id", "created_at", "machine_id", "asset_name", "source",
            "diagnosis_key", "diagnosis_title", "is_anomalous", "health_score_pct",
            "dae_z_score", "risk_score", "severity", "avoided_loss_inr",
            "inference_ms", "document_id",
        ])
        for r in rows:
            writer.writerow([
                r["id"], r["created_at"], r["machine_id"], r["asset_name"], r["source"],
                r["diagnosis_key"], r["diagnosis_title"], r["is_anomalous"], r["health_score_pct"],
                r["dae_z_score"], r["risk_score"], r["severity"], r["avoided_loss_inr"],
                r["inference_ms"], r["document_id"],
            ])
        return buf.getvalue()

    def clear_history(self, machine_id: Optional[str] = None) -> int:
        with self._lock, self._connect() as conn:
            if machine_id:
                cur = conn.execute("DELETE FROM inspections WHERE machine_id = ?", (machine_id,))
            else:
                cur = conn.execute("DELETE FROM inspections")
            return int(cur.rowcount)

    def forecast_rul(self, machine_id: str, critical_health_pct: float = 35.0) -> Dict[str, object]:
        """
        Forecasts Remaining Useful Life (RUL) from historical Health Index trajectory in SQLite
        using least-squares trend regression over the most recent inspections.
        """
        rows = self.list_history(limit=24, machine_id=machine_id)
        chron = list(reversed(rows))
        n = len(chron)
        if n == 0:
            return {
                "machine_id": machine_id,
                "samples": 0,
                "current_health_pct": None,
                "slope_per_inspection": 0.0,
                "trend_status": "insufficient_data",
                "estimated_inspections_to_critical": None,
                "projected_next_5": [],
                "history_health": [],
            }

        y = np.array([float(r["health_score_pct"]) for r in chron], dtype=np.float64)
        cur_h = float(y[-1])
        if n < 2:
            return {
                "machine_id": machine_id,
                "samples": 1,
                "current_health_pct": round(cur_h, 1),
                "slope_per_inspection": 0.0,
                "trend_status": "critical" if cur_h <= critical_health_pct else "stable",
                "estimated_inspections_to_critical": 0 if cur_h <= critical_health_pct else None,
                "projected_next_5": [round(cur_h, 1)] * 5,
                "history_health": [round(float(v), 1) for v in y],
            }

        x = np.arange(n, dtype=np.float64)
        # Weight recent observations higher for responsive degradation tracking
        weights = np.linspace(0.5, 1.5, n)
        slope, intercept = np.polyfit(x, y, 1, w=weights)
        slope_f = float(slope)

        if cur_h <= critical_health_pct:
            status = "critical"
            runs_left: Optional[int] = 0
        elif slope_f < -1.5:
            status = "degrading"
            runs_left = max(1, int(round((cur_h - critical_health_pct) / abs(slope_f))))
        elif slope_f > 1.5:
            status = "recovering"
            runs_left = None
        else:
            status = "stable"
            runs_left = None

        next_x = np.arange(n, n + 5, dtype=np.float64)
        proj = np.clip(slope * next_x + intercept, 5.0, 99.5)

        return {
            "machine_id": machine_id,
            "samples": n,
            "current_health_pct": round(cur_h, 1),
            "slope_per_inspection": round(slope_f, 2),
            "trend_status": status,
            "estimated_inspections_to_critical": runs_left,
            "projected_next_5": [round(float(v), 1) for v in proj],
            "history_health": [round(float(v), 1) for v in y],
        }
