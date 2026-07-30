"""
Risk Engine — Phase 1 (docs/risk_engine.md)

Converts a KPIReport into a quantified risk_score [0,1] and risk_tier string,
and writes one JSONL record per DEFECT/UNCERTAIN inspection to logs/risk_log.jsonl.

Risk score formula:
    risk_score = severity_weight * calibrated_confidence * cv_boost
    (batch_amplifier added in Phase 2, Month 4)

Severity weights:
    CRITICAL  = 1.0
    MAJOR     = 0.6
    MINOR     = 0.2
    UNCERTAIN = 0.4   (unknown risk, conservatively high)
    N/A / PASS = 0.0

CV boost:
    cv_boost = 1.0 + min(cv_score * 2.0, 0.5)   → range [1.0, 1.5]

Risk tiers:
    >= 0.80   CRITICAL RISK   stop line immediately
    0.60-0.79 HIGH RISK       halt batch, 100% manual inspection
    0.40-0.59 MEDIUM RISK     flag for audit, 50% sampling
    0.20-0.39 LOW RISK        log and monitor
    < 0.20    NEGLIGIBLE      no action required

Batch risk (for watchdog/batch mode):
    batch_risk = max(scores)*0.6 + mean(scores)*0.4
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

ROOT_DIR  = Path(__file__).parent.parent
LOG_PATH  = ROOT_DIR / "logs" / "risk_log.jsonl"

_SEVERITY_WEIGHT = {
    "CRITICAL":  1.0,
    "MAJOR":     0.6,
    "MINOR":     0.2,
    "UNCERTAIN": 0.4,
    "UNKNOWN":   0.4,
    "N/A":       0.0,
}

_TIER_THRESHOLDS = [
    (0.80, "CRITICAL RISK"),
    (0.60, "HIGH RISK"),
    (0.40, "MEDIUM RISK"),
    (0.20, "LOW RISK"),
    (0.00, "NEGLIGIBLE"),
]


def _cv_boost(cv_score: float) -> float:
    return 1.0 + min(cv_score * 2.0, 0.5)


def _tier(risk_score: float) -> str:
    for threshold, label in _TIER_THRESHOLDS:
        if risk_score >= threshold:
            return label
    return "NEGLIGIBLE"


def score(
    final_verdict: str,
    severity: str,
    calibrated_confidence: float,
    cv_score: float = 0.0,
) -> dict:
    """Compute risk_score and risk_tier for a single inspection.

    Args:
        final_verdict:         PASS / DEFECT / UNCERTAIN
        severity:              CRITICAL / MAJOR / MINOR / N/A
        calibrated_confidence: output of confidence_engine.calibrate()
        cv_score:              anomaly_score from cv_anomaly.score_image()

    Returns dict:
        risk_score    float [0,1]
        risk_tier     str
        severity_weight float
        cv_boost      float
    """
    # PASS units always get NEGLIGIBLE risk
    if final_verdict == "PASS":
        return {
            "risk_score":      0.0,
            "risk_tier":       "NEGLIGIBLE",
            "severity_weight": 0.0,
            "cv_boost":        1.0,
        }

    sev_key = severity if severity in _SEVERITY_WEIGHT else (
        "UNCERTAIN" if final_verdict == "UNCERTAIN" else "UNKNOWN"
    )
    sw   = _SEVERITY_WEIGHT[sev_key]
    cvb  = _cv_boost(cv_score)
    raw  = sw * calibrated_confidence * cvb
    rs   = round(min(1.0, raw), 4)
    tier = _tier(rs)

    logger.debug(
        "Risk: verdict=%s sev=%s conf=%.3f cv_boost=%.3f -> score=%.4f [%s]",
        final_verdict, sev_key, calibrated_confidence, cvb, rs, tier,
    )

    return {
        "risk_score":      rs,
        "risk_tier":       tier,
        "severity_weight": sw,
        "cv_boost":        round(cvb, 3),
    }


def batch_score(risk_scores: list[float]) -> float:
    """Aggregate individual risk scores into a batch risk score.

    batch_risk = max(scores)*0.6 + mean(scores)*0.4
    Returns 0.0 for empty list.
    """
    if not risk_scores:
        return 0.0
    import statistics
    mx   = max(risk_scores)
    mean = statistics.mean(risk_scores)
    return round(mx * 0.6 + mean * 0.4, 4)


def write_risk_log(
    filename: str,
    final_verdict: str,
    severity: str,
    jenis_cacat: Optional[str],
    risk_score: float,
    risk_tier: str,
    cv_score: float,
    calibrated_confidence: float,
    model: str = "",
) -> None:
    """Append one record to logs/risk_log.jsonl.

    Only writes for DEFECT or UNCERTAIN verdicts (PASS is not logged).
    Creates the logs/ directory if it does not exist.
    """
    if final_verdict == "PASS":
        return

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp":            datetime.now().isoformat(timespec="seconds"),
        "filename":             filename,
        "final_verdict":        final_verdict,
        "severity":             severity,
        "jenis_cacat":          jenis_cacat,
        "risk_score":           risk_score,
        "risk_tier":            risk_tier,
        "cv_score":             round(cv_score, 5),
        "calibrated_confidence": round(calibrated_confidence, 4),
        "model":                model,
    }

    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        logger.debug("risk_log written: %s [%s]", filename, risk_tier)
    except OSError as exc:
        logger.error("Failed to write risk_log.jsonl: %s", exc)


def read_risk_log(max_records: int = 500) -> list[dict]:
    """Read the most recent N records from risk_log.jsonl.

    Returns empty list if file does not exist.
    """
    if not LOG_PATH.exists():
        return []
    records = []
    try:
        with open(LOG_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    except OSError as exc:
        logger.error("Failed to read risk_log.jsonl: %s", exc)
    return records[-max_records:]
