"""
PatchCore Training CLI (docs/patchcore_engine.md)

Usage:
    python scripts/train_patchcore.py --all
    python scripts/train_patchcore.py --category PCB_Solder
    python scripts/train_patchcore.py --eval --category PCB_Solder --gt data/ground_truth/eval_labels.json
    python scripts/train_patchcore.py --set-threshold 0.28 --category PCB_Solder
"""

import sys
import json
import argparse
import logging
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR / "modules"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [PATCHCORE] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

GOOD_DIRS = {
    "PCB_Solder":         ROOT_DIR / "data" / "MANUFACTURING_DEFECTS" / "1_PCB_Solder" / "good",
    "Display_Glass":      ROOT_DIR / "data" / "MANUFACTURING_DEFECTS" / "2_Display_Glass" / "good",
    "Mechanical_Housing": ROOT_DIR / "data" / "MANUFACTURING_DEFECTS" / "3_Mechanical_Housing" / "good",
}
MODELS_DIR = ROOT_DIR / "data" / "models"


def train_category(category: str) -> dict:
    from patchcore_engine import PatchCoreTrainer, CATEGORY_MODEL_MAP
    good_dir   = GOOD_DIRS[category]
    model_path = MODELS_DIR / CATEGORY_MODEL_MAP[category]

    if not good_dir.exists():
        logger.warning("Good images dir not found: %s — skipping", good_dir)
        return {}

    n_good = sum(1 for _ in good_dir.glob("*.jpg")) + sum(1 for _ in good_dir.glob("*.png"))
    logger.info("Training %s | good images: %d", category, n_good)

    if n_good < 3:
        logger.error("Need at least 3 good images to train PatchCore. Found: %d", n_good)
        return {}

    trainer = PatchCoreTrainer()
    meta = trainer.fit(good_dir, model_path)
    logger.info(
        "✓ %s | images=%d coreset=%d  → %s",
        category, meta["n_images"], meta["coreset_size"], model_path.name,
    )
    return meta


def eval_category(category: str, gt_path: Path) -> dict:
    """Evaluate PatchCore on labeled eval set and compute optimal threshold."""
    import cv2
    import numpy as np
    from patchcore_engine import PatchCoreScorer, CATEGORY_MODEL_MAP

    model_path = MODELS_DIR / CATEGORY_MODEL_MAP[category]
    if not model_path.exists():
        logger.error("Model not trained yet: %s", model_path)
        return {}

    if not gt_path.exists():
        logger.error("GT file not found: %s", gt_path)
        return {}

    with open(gt_path, encoding="utf-8") as f:
        gt_records = json.load(f)

    scorer = PatchCoreScorer(model_path)
    y_true, y_scores = [], []

    eval_dir = ROOT_DIR / "data" / "eval_set"
    for rec in gt_records:
        img_path = eval_dir / rec.get("filename", "")
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        res    = scorer.score(img)
        y_true.append(1 if rec.get("status_cacat") == "DEFECT" else 0)
        y_scores.append(res["anomaly_score"])

    if len(y_true) < 5:
        logger.warning("Only %d eval images found — results may be unreliable", len(y_true))
        return {}

    y_true   = np.array(y_true)
    y_scores = np.array(y_scores)

    # Grid search for F1-optimal threshold
    best_f1, best_thresh = 0.0, scorer._threshold
    thresholds = np.linspace(y_scores.min(), y_scores.max(), 50)
    for t in thresholds:
        preds = (y_scores > t).astype(int)
        tp = int(((preds == 1) & (y_true == 1)).sum())
        fp = int(((preds == 1) & (y_true == 0)).sum())
        fn = int(((preds == 0) & (y_true == 1)).sum())
        prec   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1     = 2 * prec * recall / (prec + recall) if (prec + recall) > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_thresh = f1, float(t)

    logger.info(
        "Eval %s | n=%d F1=%.3f threshold=%.4f",
        category, len(y_true), best_f1, best_thresh,
    )

    # Save threshold back into pkl
    import pickle
    with open(model_path, "rb") as f:
        payload = pickle.load(f)
    payload["threshold"] = best_thresh
    with open(model_path, "wb") as f:
        pickle.dump(payload, f)
    logger.info("Threshold %.4f saved to %s", best_thresh, model_path.name)

    return {"f1": round(best_f1, 4), "threshold": round(best_thresh, 4), "n_eval": len(y_true)}


def main():
    parser = argparse.ArgumentParser(description="PatchCore training CLI")
    parser.add_argument("--all",  action="store_true", help="Train all 3 categories")
    parser.add_argument("--category", choices=list(GOOD_DIRS.keys()), help="Single category")
    parser.add_argument("--eval", action="store_true", help="Evaluate and set threshold")
    parser.add_argument("--gt",   type=Path, default=ROOT_DIR / "data" / "ground_truth" / "eval_labels.json")
    parser.add_argument("--set-threshold", type=float, help="Manually set threshold for category")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    cats = list(GOOD_DIRS.keys()) if args.all else ([args.category] if args.category else [])
    if not cats:
        parser.print_help()
        return

    for cat in cats:
        if args.set_threshold is not None:
            import pickle
            from patchcore_engine import CATEGORY_MODEL_MAP
            mpath = MODELS_DIR / CATEGORY_MODEL_MAP[cat]
            if mpath.exists():
                with open(mpath, "rb") as f:
                    p = pickle.load(f)
                p["threshold"] = args.set_threshold
                with open(mpath, "wb") as f:
                    pickle.dump(p, f)
                logger.info("Threshold set to %.4f for %s", args.set_threshold, cat)
            else:
                logger.error("Model not found for %s — train first", cat)
            continue

        meta = train_category(cat)
        if meta and args.eval:
            eval_category(cat, args.gt)

    logger.info("=== Done ===")


if __name__ == "__main__":
    main()
