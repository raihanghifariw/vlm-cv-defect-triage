"""
Confidence Recalibration Script (learning_engine.md — Step 3 + confidence_engine.md — Phase 2)

Triggered automatically after every 500 new feedback records.
Fits a Platt scaler (logistic regression) on (vlm_raw_prob, human_label) pairs
from feedback_log.jsonl and saves the fitted scaler to modules/confidence_scaler.pkl.

Requirements:
    pip install scikit-learn

Usage:
    python scripts/recalibrate_confidence.py
    python scripts/recalibrate_confidence.py --min-samples 200  # lower threshold for testing
"""

import sys
import json
import pickle
import logging
import argparse
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR / "modules"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [RECALIBRATE] %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

FEEDBACK_PATH  = ROOT_DIR / "data" / "feedback" / "feedback_log.jsonl"
SCALER_PATH    = ROOT_DIR / "modules" / "confidence_scaler.pkl"
METADATA_PATH  = ROOT_DIR / "modules" / "confidence_scaler_meta.json"
MIN_SAMPLES    = 200


def load_feedback_pairs(min_samples: int) -> tuple[list, list]:
    """Extract (vlm_raw_prob, binary_label) pairs from feedback log.

    binary_label: 1 = DEFECT, 0 = PASS (UNCERTAIN excluded from calibration)
    Returns (X, y) or raises if insufficient data.
    """
    if not FEEDBACK_PATH.exists():
        raise FileNotFoundError(f"feedback_log.jsonl not found: {FEEDBACK_PATH}")

    X, y = [], []
    skipped = 0
    with open(FEEDBACK_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            label = r.get("human_label", "")
            prob  = r.get("vlm_raw_prob")
            if label not in ("DEFECT", "PASS") or prob is None:
                skipped += 1
                continue
            X.append([float(prob)])
            y.append(1 if label == "DEFECT" else 0)

    logger.info("Loaded %d pairs (%d skipped — UNCERTAIN or missing prob)", len(X), skipped)

    if len(X) < min_samples:
        raise ValueError(
            f"Insufficient data for calibration: {len(X)} pairs < {min_samples} minimum. "
            f"Collect more feedback first."
        )
    return X, y


def fit_platt_scaler(X: list, y: list):
    """Fit logistic regression Platt scaler and return the fitted estimator."""
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score
        import numpy as np
    except ImportError:
        raise ImportError("scikit-learn required: pip install scikit-learn")

    X_arr = np.array(X)
    y_arr = np.array(y)

    # Platt scaling: single-feature logistic regression on raw VLM probability
    scaler = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    scaler.fit(X_arr, y_arr)

    # Cross-validation accuracy
    cv_scores = cross_val_score(scaler, X_arr, y_arr, cv=min(5, len(X) // 10 + 1), scoring="roc_auc")
    logger.info("Platt scaler CV ROC-AUC: %.3f ± %.3f", cv_scores.mean(), cv_scores.std())

    return scaler, {"cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
                    "cv_roc_auc_std":  round(float(cv_scores.std()), 4)}


def save_scaler(scaler, metrics: dict, n_samples: int):
    """Serialize scaler to pkl and write metadata sidecar."""
    from datetime import datetime
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    logger.info("Scaler saved to %s", SCALER_PATH)

    meta = {
        "trained_at":      datetime.now().isoformat(timespec="seconds"),
        "n_samples":       n_samples,
        "cv_roc_auc_mean": metrics["cv_roc_auc_mean"],
        "cv_roc_auc_std":  metrics["cv_roc_auc_std"],
        "scaler_path":     str(SCALER_PATH),
        "notes":           "Platt scaling (logistic regression) on VLM raw probability",
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    logger.info("Metadata saved to %s", METADATA_PATH)


def main():
    parser = argparse.ArgumentParser(description="Recalibrate confidence Platt scaler")
    parser.add_argument("--min-samples", type=int, default=MIN_SAMPLES)
    args = parser.parse_args()

    logger.info("=== Confidence Recalibration Started ===")
    logger.info("Minimum samples required: %d", args.min_samples)

    X, y = load_feedback_pairs(args.min_samples)
    logger.info("Training on %d samples", len(X))

    scaler, metrics = fit_platt_scaler(X, y)
    save_scaler(scaler, metrics, len(X))

    # Reload module-level scaler in confidence_engine if it's already imported
    try:
        import confidence_engine
        confidence_engine.reload_scaler()
        logger.info("confidence_engine scaler reloaded in-process")
    except Exception as exc:
        logger.debug("Could not reload in-process (normal if run standalone): %s", exc)

    logger.info("=== Recalibration Complete | ROC-AUC=%.3f ===", metrics["cv_roc_auc_mean"])


if __name__ == "__main__":
    main()
