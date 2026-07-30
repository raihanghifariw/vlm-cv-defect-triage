"""
Template Building CLI (docs/template_matching.md)

Usage:
    python scripts/build_templates.py --all
    python scripts/build_templates.py --category PCB_Solder
    python scripts/build_templates.py --stats
    python scripts/build_templates.py --set-threshold 0.68 --category Display_Glass
"""

import sys
import json
import argparse
import logging
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR / "modules"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [TEMPLATES] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

GOOD_DIRS = {
    "PCB_Solder":         ROOT_DIR / "data" / "MANUFACTURING_DEFECTS" / "1_PCB_Solder" / "good",
    "Display_Glass":      ROOT_DIR / "data" / "MANUFACTURING_DEFECTS" / "2_Display_Glass" / "good",
    "Mechanical_Housing": ROOT_DIR / "data" / "MANUFACTURING_DEFECTS" / "3_Mechanical_Housing" / "good",
}
TEMPLATE_DIR = ROOT_DIR / "data" / "templates"


def build_one(category: str) -> dict:
    from template_matching import build_template, _template_path
    good_dir = GOOD_DIRS[category]
    if not good_dir.exists():
        logger.warning("Good images dir not found: %s — skipping", good_dir)
        return {}

    n = sum(len(list(good_dir.glob(e))) for e in ("*.jpg", "*.png", "*.bmp"))
    if n < 3:
        logger.error("Need at least 3 good images for %s, found %d", category, n)
        return {}

    meta = build_template(good_dir, category=category)
    logger.info(
        "✓ %-22s | n=%3d | mean_SSIM=%.4f ± %.4f | recommended_thresh=%.3f",
        category, meta["n_images"],
        meta["mean_ssim"], meta["std_ssim"],
        meta["recommended_threshold"],
    )
    return meta


def show_stats():
    from template_matching import SSIM_THRESHOLDS, _meta_path, _template_path
    print(f"\n{'Category':<24} {'Template':<8} {'n_img':<6} {'mean_SSIM':<12} {'threshold'}")
    print("-" * 65)
    for cat in GOOD_DIRS:
        tpath = _template_path(cat)
        mpath = _meta_path(cat)
        if tpath.exists() and mpath.exists():
            with open(mpath, encoding="utf-8") as f:
                m = json.load(f)
            print(
                f"{cat:<24} {'OK':<8} {m['n_images']:<6} "
                f"{m['mean_ssim']:.4f} ± {m['std_ssim']:.4f}   "
                f"{m['threshold_used']:.3f}"
            )
        else:
            print(f"{cat:<24} {'MISSING':<8} —")
    print()


def set_threshold(category: str, threshold: float):
    from template_matching import SSIM_THRESHOLDS, _meta_path
    SSIM_THRESHOLDS[category] = threshold
    mpath = _meta_path(category)
    if mpath.exists():
        with open(mpath, encoding="utf-8") as f:
            m = json.load(f)
        m["threshold_used"] = threshold
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(m, f, indent=2)
        logger.info("Threshold updated to %.3f for %s", threshold, category)
    else:
        logger.warning("Metadata not found for %s — build template first", category)


def main():
    parser = argparse.ArgumentParser(description="Build SSIM templates per category")
    parser.add_argument("--all",   action="store_true", help="Build all 3 categories")
    parser.add_argument("--category", choices=list(GOOD_DIRS.keys()))
    parser.add_argument("--stats", action="store_true", help="Show template statistics")
    parser.add_argument("--set-threshold", type=float)
    args = parser.parse_args()

    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)

    if args.stats:
        show_stats()
        return

    if args.set_threshold is not None and args.category:
        set_threshold(args.category, args.set_threshold)
        return

    cats = list(GOOD_DIRS.keys()) if args.all else ([args.category] if args.category else [])
    if not cats:
        parser.print_help()
        return

    for cat in cats:
        build_one(cat)

    logger.info("=== Done ===")


if __name__ == "__main__":
    main()
