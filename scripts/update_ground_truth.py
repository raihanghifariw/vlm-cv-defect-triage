"""
Nightly Ground Truth Updater (learning_engine.md — Step 2)

Reads data/feedback/feedback_log.jsonl, updates eval_labels.json
with human-confirmed labels, copies images to eval_set/, and writes
updated metrics to logs/learning_progress.json.

Usage:
    python scripts/update_ground_truth.py

Schedule via Windows Task Scheduler at 02:00 AM daily.
"""

import sys
import json
import shutil
import logging
from pathlib import Path
from datetime import datetime
from collections import Counter

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR / "modules"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [GT-UPDATE] %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

FEEDBACK_PATH = ROOT_DIR / "data" / "feedback" / "feedback_log.jsonl"
GT_PATH       = ROOT_DIR / "data" / "ground_truth" / "eval_labels.json"
EVAL_SET_DIR  = ROOT_DIR / "data" / "eval_set"
PROGRESS_LOG  = ROOT_DIR / "logs" / "learning_progress.json"
LOGS_DIR      = ROOT_DIR / "logs"

LOGS_DIR.mkdir(parents=True, exist_ok=True)
EVAL_SET_DIR.mkdir(parents=True, exist_ok=True)


def load_feedback() -> list[dict]:
    if not FEEDBACK_PATH.exists():
        logger.warning("feedback_log.jsonl not found: %s", FEEDBACK_PATH)
        return []
    records = []
    with open(FEEDBACK_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    logger.warning("Skipping malformed line: %s", exc)
    logger.info("Loaded %d feedback records", len(records))
    return records


def load_gt() -> list[dict]:
    if not GT_PATH.exists():
        return []
    with open(GT_PATH, encoding="utf-8") as f:
        return json.load(f)


def update_gt(feedback: list[dict], existing_gt: list[dict]) -> list[dict]:
    """Merge human-confirmed labels into ground truth. Human label wins over existing."""
    gt_map = {r["filename"]: r for r in existing_gt}
    updated = 0
    added   = 0
    for fb in feedback:
        filename = fb.get("filename", "")
        label    = fb.get("human_label", "")
        if not filename or not label:
            continue
        if filename in gt_map:
            if gt_map[filename].get("status_cacat") != label:
                gt_map[filename]["status_cacat"]    = label
                gt_map[filename]["last_updated"]    = fb.get("timestamp", "")
                gt_map[filename]["confirmed_by"]    = fb.get("operator_id", "unknown")
                gt_map[filename]["defect_type"]     = fb.get("defect_type", "")
                updated += 1
        else:
            gt_map[filename] = {
                "filename":     filename,
                "status_cacat": label,
                "defect_type":  fb.get("defect_type", ""),
                "source":       "feedback",
                "last_updated": fb.get("timestamp", ""),
                "confirmed_by": fb.get("operator_id", "unknown"),
            }
            added += 1
    logger.info("GT update: %d updated, %d new records", updated, added)
    return list(gt_map.values())


def copy_images_to_eval_set(feedback: list[dict]):
    """Copy confirmed images to data/eval_set/ if they exist in watchdog_inbox."""
    inbox = ROOT_DIR / "watchdog_inbox"
    copied = 0
    for fb in feedback:
        filename = fb.get("filename", "")
        src = inbox / filename
        if src.exists():
            dst = EVAL_SET_DIR / filename
            if not dst.exists():
                shutil.copy2(src, dst)
                copied += 1
    logger.info("Copied %d images to eval_set/", copied)


def write_progress(feedback: list[dict], gt: list[dict]):
    """Write summary metrics to logs/learning_progress.json."""
    label_counts = Counter(r.get("human_label", "UNKNOWN") for r in feedback)
    correction_count = sum(
        1 for r in feedback
        if r.get("human_label") != r.get("vlm_verdict")
    )
    progress = {
        "timestamp":           datetime.now().isoformat(timespec="seconds"),
        "total_feedback":      len(feedback),
        "label_distribution":  dict(label_counts),
        "correction_count":    correction_count,
        "correction_rate":     round(correction_count / max(len(feedback), 1), 4),
        "total_gt_records":    len(gt),
        "next_recalibration":  "every 500 feedback records (recalibrate_confidence.py)",
        "next_fine_tune":      "at 2000 confirmed samples with >= 400 DEFECT",
    }
    with open(PROGRESS_LOG, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2)
    logger.info("Progress written: total=%d corrections=%d", len(feedback), correction_count)
    return progress


def main():
    logger.info("=== Ground Truth Update Started ===")

    feedback    = load_feedback()
    if not feedback:
        logger.info("No feedback records — nothing to update")
        return

    existing_gt = load_gt()
    updated_gt  = update_gt(feedback, existing_gt)

    GT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GT_PATH, "w", encoding="utf-8") as f:
        json.dump(updated_gt, f, indent=2, ensure_ascii=False)
    logger.info("eval_labels.json saved: %d records", len(updated_gt))

    copy_images_to_eval_set(feedback)
    progress = write_progress(feedback, updated_gt)

    logger.info("=== Ground Truth Update Complete ===")
    logger.info("Summary: total_feedback=%d correction_rate=%.1f%%",
                progress["total_feedback"], progress["correction_rate"] * 100)


if __name__ == "__main__":
    main()
