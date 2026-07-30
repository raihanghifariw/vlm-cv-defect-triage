# SQLite Persistence

**Horizon:** Month 3–4
**Priority:** HIGH — currently all inspection history is lost on Streamlit restart
**Impact:** Enables real evaluate.py metrics (not simulated), persistent operator history, and rollback/audit capability

---

## Problem with Current State

- `st.session_state.history` is lost every time Streamlit restarts or the browser refreshes
- `evaluate.py` simulates predictions (80/90% random noise) because no real prediction log exists
- `logs/inspection_log.jsonl` exists but is a flat file — no query capability
- No audit trail: if a DEFECT was missed, there is no record to investigate

---

## Design

### Database Schema

```sql
-- inspection_history.db

CREATE TABLE inspections (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT NOT NULL,
    filename        TEXT NOT NULL,
    final_verdict   TEXT NOT NULL CHECK(final_verdict IN ('PASS','DEFECT','UNCERTAIN')),
    severity        TEXT,
    jenis_cacat     TEXT,
    vlm_prob        REAL,
    calibrated_conf REAL,
    confidence_tier TEXT,
    cv_score        REAL,
    cv_override     INTEGER DEFAULT 0,
    risk_score      REAL,
    risk_tier       TEXT,
    reasoning_quality REAL,
    fpy_impact_pct  REAL,
    latency_ms      REAL,
    parse_success   INTEGER DEFAULT 1,
    keyword_ok      INTEGER DEFAULT 0,
    kpi_flags_json  TEXT,   -- JSON array of flag strings
    action_plan_json TEXT,  -- JSON array of action strings
    alasan_teknis   TEXT,
    rekomendasi     TEXT,
    model           TEXT,
    station_id      TEXT DEFAULT 'default'
);

CREATE TABLE feedback (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id   INTEGER REFERENCES inspections(id),
    timestamp       TEXT NOT NULL,
    filename        TEXT NOT NULL,
    vlm_verdict     TEXT,
    human_label     TEXT NOT NULL,
    defect_type     TEXT,
    notes           TEXT,
    operator_id     TEXT,
    cv_score        REAL,
    vlm_raw_prob    REAL
);

CREATE INDEX idx_inspections_timestamp ON inspections(timestamp);
CREATE INDEX idx_inspections_verdict   ON inspections(final_verdict);
CREATE INDEX idx_feedback_filename     ON feedback(filename);
```

---

## New Module: modules/db.py

```python
"""
SQLite persistence layer for inspection results and feedback.
Thread-safe via WAL journal mode. Creates DB on first import.
"""
import sqlite3, json
from pathlib import Path
from typing import Optional

DB_PATH = Path(__file__).parent.parent / "inspection_history.db"

def get_conn() -> sqlite3.Connection:
    """Return a WAL-mode connection. Creates schema on first call."""

def write_inspection(kpi_report, vlm_result, cv_result: dict,
                     filename: str, model: str, station_id: str = "default") -> int:
    """Insert one inspection record. Returns row id."""

def write_feedback(inspection_id: int, filename: str, vlm_verdict: str,
                   human_label: str, defect_type: str, notes: str,
                   operator_id: str, cv_score: float, vlm_raw_prob: float) -> None:
    """Insert one feedback record."""

def read_recent(n: int = 100) -> list[dict]:
    """Read the N most recent inspection records as list of dicts."""

def read_session(since_timestamp: str) -> list[dict]:
    """Read all inspections since a timestamp (for session history restore)."""

def query_metrics(days: int = 7) -> dict:
    """Compute real metrics from DB: macro F1, defect rate, P95 latency, etc."""

def archive_old_records(days: int = 90) -> int:
    """Move records older than N days to inspections_archive table. Returns count."""
```

---

## Integration Points

### app.py — replace st.session_state with DB

```python
# Current (lost on restart):
st.session_state.history.append({...})

# Target (Month 3):
from db import write_inspection, read_recent
row_id = write_inspection(kpi_report, vlm_result, cv_result, filename, config["model"])
# Restore session history from DB on app start
if not st.session_state.get("history_loaded"):
    st.session_state.history = read_recent(200)
    st.session_state.history_loaded = True
```

### evaluate.py — replace simulation with real DB query

```python
# Current (simulated predictions):
y_pred = []
for label in y_true:
    if label == "DEFECT":
        y_pred.append("DEFECT" if rng.random() > 0.20 else "PASS")

# Target (Month 4):
from db import query_metrics
metrics = query_metrics(days=30)
# metrics contains: macro_f1, defect_rate, p95_latency, fn_rate, fp_rate
# derived from actual inspection records vs feedback corrections
```

### feedback_log.jsonl — write to both JSONL and DB

```python
# _write_feedback() in app.py — Month 3
_write_feedback_jsonl(...)   # keep JSONL for ML training pipeline
from db import write_feedback as _db_feedback
_db_feedback(inspection_id=row_id, ...)   # also write to DB for queries
```

---

## Migration from JSONL to DB

For existing `logs/inspection_log.jsonl` records:

```python
# scripts/migrate_jsonl_to_db.py
python scripts/migrate_jsonl_to_db.py
# Reads all existing JSONL records and inserts into DB
# Idempotent: skips records already in DB by timestamp+filename
```

---

## evaluate.py Changes

New `--mode realmetrics` mode that reads from DB instead of simulating:

```powershell
# Real metrics from last 30 days of inspections vs feedback corrections
python evaluate.py --mode realmetrics --days 30

# Compare real vs simulated
python evaluate.py --mode realmetrics --compare-simulated
```

Output includes:
- Macro F1 from actual predictions vs human-confirmed feedback labels
- False negative rate: DEFECT in feedback that was PASS in VLM verdict
- Calibration error: ECE from calibrated_confidence vs actual outcomes

---

## Monitoring Tab Integration

`render_monitoring_tab()` in app.py currently reads from JSONL files. After Month 3, it queries DB instead:

```python
# Much faster, supports aggregation queries
from db import query_metrics
metrics = query_metrics(days=1)   # today's stats
```

---

## Acceptance Criteria

- Session history survives Streamlit restart (data visible in History tab)
- write_inspection() completes in < 50ms
- DB file < 1GB for 1 year of production use (100 inspections/day)
- evaluate.py --mode realmetrics produces non-simulated F1 when >= 50 feedback records
- archive_old_records() runs automatically on app startup if DB > 500MB
- JSONL files continue to be written (backward compatibility, ML pipeline)

---

## Implementation Roadmap

| Phase | Milestone | Effort |
|-------|-----------|--------|
| Month 3 | modules/db.py schema + write_inspection() + read_recent() | 2 days |
| Month 3 | app.py: restore session history on startup | 1 day |
| Month 4 | write_feedback() to DB + feedback_log.jsonl sync | 1 day |
| Month 4 | evaluate.py --mode realmetrics | 3 days |
| Month 4 | scripts/migrate_jsonl_to_db.py | 1 day |
| Month 5 | Monitoring tab reads from DB instead of JSONL | 2 days |
| Month 6 | archive_old_records() on startup + storage monitoring | 1 day |
