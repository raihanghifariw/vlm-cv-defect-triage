"""
Generate YOLO-format dataset from augmented_ground_truth.json (docs/two_stage_pipeline.md)

Converts augmentation_params (scratch endpoints, contamination circles,
component shift bboxes) into YOLO .txt label files for YOLO-nano fine-tuning.

Usage:
    python scripts/generate_yolo_dataset.py
    python scripts/generate_yolo_dataset.py --gt data/ground_truth/augmented_ground_truth.json
    python scripts/generate_yolo_dataset.py --split 0.8   # 80% train, 20% val
"""

import sys
import json
import shutil
import argparse
import logging
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR / "modules"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [YOLO-GEN] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_GT   = ROOT_DIR / "data" / "ground_truth" / "augmented_ground_truth.json"
AUGMENTED    = ROOT_DIR / "data" / "augmented"
YOLO_DIR     = ROOT_DIR / "data" / "yolo_dataset"
CLASS_NAMES  = ["defect"]   # single class for now


def bbox_xywh_to_yolo(bbox, img_w: int, img_h: int) -> tuple:
    """Convert [x, y, w, h] pixel bbox to YOLO normalised cx, cy, w, h."""
    x, y, w, h = bbox
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    nw = w / img_w
    nh = h / img_h
    return round(cx, 6), round(cy, 6), round(nw, 6), round(nh, 6)


def extract_bbox_from_aug_params(aug_params: dict, img_w: int, img_h: int) -> list:
    """Extract bounding boxes from augmentation_params dict.

    Returns list of (cx, cy, w, h) normalised tuples (YOLO format).
    """
    if not aug_params:
        return []

    bboxes = []

    # Scratch: list of {start: [x,y], end: [x,y]}
    if "scratches" in aug_params:
        for sc in aug_params.get("scratches", []):
            xs = [sc["start"][0], sc["end"][0]]
            ys = [sc["start"][1], sc["end"][1]]
            pad = 10
            x1 = max(0, min(xs) - pad)
            y1 = max(0, min(ys) - pad)
            bw = max(xs) - min(xs) + 2 * pad
            bh = max(ys) - min(ys) + 2 * pad
            bboxes.append(bbox_xywh_to_yolo([x1, y1, bw, bh], img_w, img_h))

    # Contamination / solder_bridge: {center: [cx,cy], radius: r}
    if "center" in aug_params and "radius" in aug_params:
        cx, cy = aug_params["center"]
        r      = aug_params["radius"]
        pad    = 8
        x1 = max(0, cx - r - pad)
        y1 = max(0, cy - r - pad)
        bboxes.append(bbox_xywh_to_yolo([x1, y1, (r + pad) * 2, (r + pad) * 2], img_w, img_h))

    # Component shift: {original_bbox: [x,y,w,h]}
    if "original_bbox" in aug_params:
        bboxes.append(bbox_xywh_to_yolo(aug_params["original_bbox"][:4], img_w, img_h))

    return bboxes


def generate(gt_path: Path, split: float = 0.8):
    """Convert GT JSON → YOLO dataset with train/val split."""
    import cv2, numpy as np, random

    if not gt_path.exists():
        logger.error("GT file not found: %s", gt_path)
        return

    with open(gt_path, encoding="utf-8") as f:
        records = json.load(f)

    # Only DEFECT records with augmentation_params
    defect_records = [
        r for r in records
        if r.get("status_cacat") == "DEFECT" and r.get("augmentation_params")
    ]
    logger.info("Found %d DEFECT records with augmentation params", len(defect_records))

    if not defect_records:
        logger.error("No annotated DEFECT records found in %s", gt_path)
        return

    # Create directory structure
    for split_name in ("train", "val"):
        (YOLO_DIR / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (YOLO_DIR / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    random.seed(42)
    random.shuffle(defect_records)
    n_train = int(len(defect_records) * split)
    splits  = {"train": defect_records[:n_train], "val": defect_records[n_train:]}

    written = {"train": 0, "val": 0}

    for split_name, recs in splits.items():
        for rec in recs:
            filename   = rec.get("filename", "")
            aug_params = rec.get("augmentation_params", {})

            # Find image in augmented dir
            img_path = AUGMENTED / filename
            if not img_path.exists():
                logger.debug("Image not found: %s — skipping", img_path)
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]

            bboxes = extract_bbox_from_aug_params(aug_params, w, h)
            if not bboxes:
                continue

            # Copy image
            dst_img = YOLO_DIR / "images" / split_name / filename
            shutil.copy2(img_path, dst_img)

            # Write label file
            dst_lbl = YOLO_DIR / "labels" / split_name / (Path(filename).stem + ".txt")
            lines   = [f"0 {cx} {cy} {bw} {bh}" for cx, cy, bw, bh in bboxes]
            dst_lbl.write_text("\n".join(lines), encoding="utf-8")
            written[split_name] += 1

    logger.info("Written: train=%d  val=%d", written["train"], written["val"])

    # Write dataset YAML
    yaml_path = ROOT_DIR / "data" / "yolo_dataset.yaml"
    yaml_content = (
        f"path: {YOLO_DIR}\n"
        f"train: images/train\n"
        f"val:   images/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {CLASS_NAMES}\n"
    )
    yaml_path.write_text(yaml_content, encoding="utf-8")
    logger.info("YOLO dataset config: %s", yaml_path)
    logger.info(
        "\nTo train YOLO-nano:\n"
        "  yolo detect train data=%s model=yolov8n.pt epochs=50 imgsz=640",
        yaml_path,
    )


def main():
    parser = argparse.ArgumentParser(description="Generate YOLO dataset from augmented GT")
    parser.add_argument("--gt",    type=Path, default=DEFAULT_GT)
    parser.add_argument("--split", type=float, default=0.8, help="Train fraction (default 0.8)")
    args = parser.parse_args()
    generate(args.gt, args.split)


if __name__ == "__main__":
    main()
