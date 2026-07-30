"""
Migrate inspection_log.jsonl → inspection_history.db (docs/sqlite_persistence.md)

Idempotent: skips records already in DB by (timestamp, filename).

Usage:
    python scripts/migrate_jsonl_to_db.py
    python scripts/migrate_jsonl_to_db.py --log logs/inspection_log.jsonl
    python scripts/migrate_jsonl_to_db.py --dry-run
"""

import sys
import json
import argparse
import logging
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR / "modules"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [MIGRATE] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_LOG = ROOT_DIR / "logs" / "inspection_log.jsonl"


def _load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                logger.warning("Line %d malformed — skipping: %s", i, exc)
    return records


def _existing_keys(conn) -> set:
    """Return set of (timestamp, filename) already in DB."""
    rows = conn.execute("SELECT timestamp, filename FROM inspections").fetchall()
    return {(r["timestamp"], r["filename"]) for r in rows}


def migrate(log_path: Path, dry_run: bool = False) -> int:
    """Read JSONL log and insert missing records into DB. Returns count inserted."""
    if not log_path.exists():
        logger.error("Log file not found: %s", log_path)
        return 0

    import sqlite3
    from db import get_conn, DB_PATH

    records = _load_jsonl(log_path)
    logger.info("Loaded %d records from %s", len(records), log_path)

    conn     = get_conn()
    existing = _existing_keys(conn)
    logger.info("DB already has %d existing records", len(existing))

    inserted = 0
    skipped  = 0

    for rec in records:
        ts       = rec.get("timestamp", "")
        filename = rec.get("filename", "")
        key      = (ts, filename)

        if key in existing:
            skipped += 1
            continue

        # Map JSONL fields → DB columns
        row = (
            ts,
            filename,
            rec.get("final_verdict", "UNCERTAIN"),
            rec.get("severity", ""),
            rec.get("jenis_cacat"),
            float(rec.get("vlm_prob", 0.0)),
            float(rec.get("calibrated_confidence", 0.0)),
            rec.get("confidence_tier", ""),
            float(rec.get("cv_score", 0.0)),
            int(bool(rec.get("cv_override", False))),
            float(rec.get("risk_score", 0.0)),
            rec.get("risk_tier", ""),
            float(rec.get("reasoning_quality", 0.0)),
            0.0,   # fpy_impact_pct not in old log schema
            float(rec.get("latency_ms", 0.0)),
            int(bool(rec.get("parse_success", True))),
            int(bool(rec.get("keyword_compliance", False))),
            json.dumps([]),
            json.dumps([]),
            None,  # alasan_teknis
            None,  # rekomendasi
            rec.get("model", ""),
            "default",
            rec.get("cv_source", "cv_anomaly"),
        )

        if not dry_run:
            try:
                with conn:
                    conn.execute(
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
            except sqlite3.IntegrityError as exc:
                logger.warning("Insert failed for %s: %s", filename, exc)
                continue

        inserted += 1
        existing.add(key)

    if dry_run:
        logger.info("DRY RUN — would insert %d records (%d skipped)", inserted, skipped)
    else:
        logger.info("Inserted %d records | Skipped %d duplicates", inserted, skipped)
        logger.info("DB path: %s", DB_PATH)

    return inserted


def main():
    parser = argparse.ArgumentParser(description="Migrate inspection_log.jsonl → SQLite DB")
    parser.add_argument("--log",     type=Path, default=DEFAULT_LOG)
    parser.add_argument("--dry-run", action="store_true", help="Count records without inserting")
    args = parser.parse_args()
    migrate(args.log, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
