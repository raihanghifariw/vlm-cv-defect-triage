"""
SQLite Persistence Layer (docs/sqlite_persistence.md)

Thread-safe WAL-mode SQLite database for inspection results and feedback.
Schema is created automatically on first import.

Tables:
  inspections        — one row per VLM analysis
  feedback           — one row per operator Confirm/Reject
  inspections_archive — rows older than N days (auto-archived)

Usage:
    from db import write_inspection, write_feedback, read_recent, query_metrics
    row_id = write_inspection(kpi_report, vlm_result, cv_result, filename, model)
    write_feedback(row_id, filename, "UNCERTAIN", "DEFECT", "broken_wire", "", "QC-01", 0.089, 1.0)
    rows   = read_recent(50)
    metrics = query_metrics(days=7)
"""

import json
import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "inspection_history.db"

# ── Schema ───────────────────────────────────────────────────────────────────

_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS inspections (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp         TEXT    NOT NULL,
    filename          TEXT    NOT NULL,
    final_verdict     TEXT    NOT NULL CHECK(final_verdict IN ('PASS','DEFECT','UNCERTAIN')),
    severity          TEXT,
    jenis_cacat       TEXT,
    vlm_prob          REAL,
    calibrated_conf   REAL    DEFAULT 0.0,
    confidence_tier   TEXT,
    cv_score          REAL    DEFAULT 0.0,
    cv_override       INTEGER DEFAULT 0,
    risk_score        REAL    DEFAULT 0.0,
    risk_tier         TEXT,
    reasoning_quality REAL    DEFAULT 0.0,
    fpy_impact_pct    REAL    DEFAULT 0.0,
    latency_ms        REAL,
    parse_success     INTEGER DEFAULT 1,
    keyword_ok        INTEGER DEFAULT 0,
    kpi_flags_json    TEXT,
    action_plan_json  TEXT,
    alasan_teknis     TEXT,
    rekomendasi       TEXT,
    model             TEXT,
    station_id        TEXT    DEFAULT 'default',
    cv_source         TEXT    DEFAULT 'cv_anomaly'
);

CREATE TABLE IF NOT EXISTS feedback (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id   INTEGER REFERENCES inspections(id),
    timestamp       TEXT    NOT NULL,
    filename        TEXT    NOT NULL,
    vlm_verdict     TEXT,
    human_label     TEXT    NOT NULL,
    defect_type     TEXT,
    notes           TEXT,
    operator_id     TEXT,
    cv_score        REAL,
    vlm_raw_prob    REAL
);

CREATE TABLE IF NOT EXISTS inspections_archive (
    id                INTEGER PRIMARY KEY,
    timestamp         TEXT,
    filename          TEXT,
    final_verdict     TEXT,
    severity          TEXT,
    jenis_cacat       TEXT,
    vlm_prob          REAL,
    calibrated_conf   REAL,
    confidence_tier   TEXT,
    cv_score          REAL,
    cv_override       INTEGER,
    risk_score        REAL,
    risk_tier         TEXT,
    reasoning_quality REAL,
    fpy_impact_pct    REAL,
    latency_ms        REAL,
    parse_success     INTEGER,
    keyword_ok        INTEGER,
    kpi_flags_json    TEXT,
    action_plan_json  TEXT,
    alasan_teknis     TEXT,
    rekomendasi       TEXT,
    model             TEXT,
    station_id        TEXT,
    cv_source         TEXT
);

CREATE INDEX IF NOT EXISTS idx_inspections_timestamp ON inspections(timestamp);
CREATE INDEX IF NOT EXISTS idx_inspections_verdict   ON inspections(final_verdict);
CREATE INDEX IF NOT EXISTS idx_feedback_filename     ON feedback(filename);
CREATE INDEX IF NOT EXISTS idx_feedback_inspection   ON feedback(inspection_id);
"""

# ── Connection ────────────────────────────────────────────────────────────────

def get_conn() -> sqlite3.Connection:
    """Return a WAL-mode connection with row_factory. Creates schema on first call."""
    db_path = DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA_SQL)
    conn.commit()
    return conn


# Module-level singleton connection (thread-safe via WAL)
_conn: Optional[sqlite3.Connection] = None


def _get() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = get_conn()
    return _conn


# ── Write ─────────────────────────────────────────────────────────────────────

def write_inspection(
    kpi_report,
    vlm_result,
    cv_result: dict,
    filename: str,
    model: str,
    station_id: str = "default",
) -> int:
    """Insert one inspection record. Returns the new row id.

    kpi_report: KPIReport from heuristic_engine.evaluate()
    vlm_result: VLMResult from vlm_engine.analyze_image()
    cv_result:  dict from cv_anomaly.score_image() or patchcore_engine.score()
    """
    conn = _get()
    ts   = datetime.now().isoformat(timespec="seconds")

    cv_override = int(any(
        "CV_ANOMALY_OVERRIDE" in f for f in getattr(kpi_report, "kpi_flags", [])
    ))

    row = (
        ts,
        str(filename),
        str(getattr(kpi_report, "final_verdict", "UNCERTAIN")),
        str(getattr(kpi_report, "severity", "")),
        getattr(vlm_result, "jenis_cacat", None),
        float(getattr(vlm_result, "probabilitas", 0.0)),
        float(getattr(kpi_report, "calibrated_confidence", 0.0)),
        str(getattr(kpi_report, "confidence_tier", "")),
        float(cv_result.get("anomaly_score", 0.0)),
        cv_override,
        float(getattr(kpi_report, "risk_score", 0.0)),
        str(getattr(kpi_report, "risk_tier", "")),
        float(getattr(kpi_report, "reasoning_quality", 0.0)),
        float(getattr(kpi_report, "fpy_impact_pct", 0.0)),
        float(getattr(vlm_result, "latency_ms", 0.0)),
        int(getattr(vlm_result, "parse_success", True)),
        int(getattr(kpi_report, "keyword_compliance", False)),
        json.dumps(getattr(kpi_report, "kpi_flags", [])),
        json.dumps(getattr(kpi_report, "action_plan", [])),
        getattr(vlm_result, "alasan_teknis", None),
        getattr(vlm_result, "rekomendasi_tindakan", None),
        str(model),
        str(station_id),
        str(cv_result.get("source", "cv_anomaly")),
    )

    with conn:
        cur = conn.execute(
            """INSERT INTO inspections (
                timestamp, filename, final_verdict, severity, jenis_cacat,
                vlm_prob, calibrated_conf, confidence_tier,
                cv_score, cv_override, risk_score, risk_tier,
                reasoning_quality, fpy_impact_pct, latency_ms,
                parse_success, keyword_ok, kpi_flags_json, action_plan_json,
                alasan_teknis, rekomendasi, model, station_id, cv_source
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            row,
        )
        row_id = cur.lastrowid

    logger.debug("DB write_inspection id=%d verdict=%s", row_id, kpi_report.final_verdict)
    return row_id


def write_feedback(
    inspection_id: int,
    filename: str,
    vlm_verdict: str,
    human_label: str,
    defect_type: str = "",
    notes: str = "",
    operator_id: str = "unknown",
    cv_score: float = 0.0,
    vlm_raw_prob: float = 0.0,
) -> None:
    """Insert one operator feedback record."""
    conn = _get()
    ts   = datetime.now().isoformat(timespec="seconds")
    with conn:
        conn.execute(
            """INSERT INTO feedback (
                inspection_id, timestamp, filename, vlm_verdict, human_label,
                defect_type, notes, operator_id, cv_score, vlm_raw_prob
            ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (inspection_id, ts, filename, vlm_verdict, human_label,
             defect_type, notes, operator_id, cv_score, vlm_raw_prob),
        )
    logger.debug("DB write_feedback inspection_id=%d label=%s", inspection_id, human_label)


# ── Read ──────────────────────────────────────────────────────────────────────

def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    for key in ("kpi_flags_json", "action_plan_json"):
        if d.get(key):
            try:
                d[key.replace("_json", "")] = json.loads(d[key])
            except (json.JSONDecodeError, TypeError):
                d[key.replace("_json", "")] = []
    return d


def read_recent(n: int = 100) -> list[dict]:
    """Return the N most recent inspection records as list of dicts."""
    conn = _get()
    rows = conn.execute(
        "SELECT * FROM inspections ORDER BY id DESC LIMIT ?", (n,)
    ).fetchall()
    return [_row_to_dict(r) for r in rows]


def read_session(since_timestamp: str) -> list[dict]:
    """Return all inspections since a given ISO timestamp (for session restore)."""
    conn = _get()
    rows = conn.execute(
        "SELECT * FROM inspections WHERE timestamp >= ? ORDER BY id ASC",
        (since_timestamp,),
    ).fetchall()
    return [_row_to_dict(r) for r in rows]


def read_feedback(limit: int = 500) -> list[dict]:
    """Return recent feedback records."""
    conn = _get()
    rows = conn.execute(
        "SELECT * FROM feedback ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    return [dict(r) for r in rows]


# ── Metrics ───────────────────────────────────────────────────────────────────

def query_metrics(days: int = 7) -> dict:
    """Compute real metrics from DB over the last N days.

    Returns dict with:
        total, defect_count, pass_count, uncertain_count,
        defect_rate, uncertain_rate, cv_override_rate,
        p50_latency_ms, p95_latency_ms,
        macro_f1 (from feedback corrections),
        false_negative_rate (DEFECT in feedback but PASS in VLM),
        keyword_compliance_rate,
        parse_failure_rate
    """
    conn = _get()
    since = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")

    rows = conn.execute(
        "SELECT * FROM inspections WHERE timestamp >= ?", (since,)
    ).fetchall()

    if not rows:
        return {"total": 0, "days": days, "error": "no_data"}

    total        = len(rows)
    defects      = sum(1 for r in rows if r["final_verdict"] == "DEFECT")
    passes       = sum(1 for r in rows if r["final_verdict"] == "PASS")
    uncertain    = sum(1 for r in rows if r["final_verdict"] == "UNCERTAIN")
    cv_overrides = sum(1 for r in rows if r["cv_override"] == 1)
    parse_fails  = sum(1 for r in rows if r["parse_success"] == 0)
    kw_ok        = sum(1 for r in rows if r["keyword_ok"] == 1)

    latencies = sorted([r["latency_ms"] for r in rows if r["latency_ms"] and r["latency_ms"] > 0])
    import statistics
    p50 = statistics.median(latencies) if latencies else 0.0
    p95 = latencies[int(len(latencies) * 0.95)] if latencies else 0.0

    # F1 from feedback (feedback.human_label vs inspections.final_verdict)
    fb_rows = conn.execute(
        """SELECT f.human_label, i.final_verdict
           FROM feedback f JOIN inspections i ON f.inspection_id = i.id
           WHERE f.timestamp >= ?""",
        (since,),
    ).fetchall()

    macro_f1  = None
    fn_rate   = None
    if len(fb_rows) >= 5:
        import numpy as np
        y_true = [1 if r["human_label"] == "DEFECT" else 0 for r in fb_rows]
        y_pred = [1 if r["final_verdict"] == "DEFECT" else 0 for r in fb_rows]
        y_true = [t for t in y_true]
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        macro_f1 = round(2 * prec * rec / (prec + rec), 4) if (prec + rec) > 0 else 0.0
        fn_rate  = round(fn / max(sum(y_true), 1), 4)

    return {
        "days":                    days,
        "total":                   total,
        "defect_count":            defects,
        "pass_count":              passes,
        "uncertain_count":         uncertain,
        "defect_rate":             round(defects / total, 4),
        "uncertain_rate":          round(uncertain / total, 4),
        "cv_override_rate":        round(cv_overrides / total, 4),
        "parse_failure_rate":      round(parse_fails / total, 4),
        "keyword_compliance_rate": round(kw_ok / total, 4),
        "p50_latency_ms":          round(p50, 1),
        "p95_latency_ms":          round(p95, 1),
        "macro_f1":                macro_f1,
        "false_negative_rate":     fn_rate,
        "feedback_count":          len(fb_rows),
    }


# ── Archive ───────────────────────────────────────────────────────────────────

def archive_old_records(days: int = 90) -> int:
    """Move inspection records older than N days to inspections_archive.
    Returns number of rows archived.
    """
    conn  = _get()
    cutoff = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
    with conn:
        conn.execute(
            """INSERT OR IGNORE INTO inspections_archive
               SELECT * FROM inspections WHERE timestamp < ?""",
            (cutoff,),
        )
        cur = conn.execute(
            "DELETE FROM inspections WHERE timestamp < ?", (cutoff,)
        )
        count = cur.rowcount
    if count > 0:
        logger.info("Archived %d inspection records older than %d days", count, days)
    return count


def db_size_mb() -> float:
    """Return current DB file size in MB."""
    if DB_PATH.exists():
        return round(DB_PATH.stat().st_size / (1024 * 1024), 2)
    return 0.0


def maybe_archive(max_mb: float = 500.0, days: int = 90) -> int:
    """Auto-archive if DB exceeds max_mb. Returns archived count."""
    if db_size_mb() > max_mb:
        logger.info("DB size %.1fMB > %.0fMB limit — archiving records > %d days", db_size_mb(), max_mb, days)
        return archive_old_records(days)
    return 0


# ── History record converter (for session history table) ─────────────────────

def inspection_row_to_history_entry(row: dict) -> dict:
    """Convert a DB inspection row to the format expected by st.session_state.history."""
    from datetime import datetime as dt
    ts = row.get("timestamp", "")
    try:
        ts_fmt = dt.fromisoformat(ts).strftime("%H:%M:%S")
    except Exception:
        ts_fmt = ts[-8:] if len(ts) >= 8 else ts

    return {
        "timestamp":   ts_fmt,
        "filename":    row.get("filename", ""),
        "verdict":     row.get("final_verdict", ""),
        "defect_type": row.get("jenis_cacat") or "-",
        "severity":    row.get("severity") or "N/A",
        "probability": f"{row.get('vlm_prob', 0.0):.0%}",
        "confidence":  row.get("confidence_tier") or "",
        "fpy_impact":  f"{row.get('fpy_impact_pct', 0.0):.3f}%",
        "latency_ms":  f"{row.get('latency_ms', 0.0):.0f}",
        "parse_ok":    "✅" if row.get("parse_success", 1) else "❌",
        "kw_ok":       "✅" if row.get("keyword_ok", 0) else "❌",
        "proc_ms":     "—",
    }
