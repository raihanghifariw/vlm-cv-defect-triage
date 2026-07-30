"""
Detector Engine — Stage 1 of the two-stage pipeline (docs/two_stage_pipeline.md)

Provides a DetectionResult dataclass and run_detector() that:
  - Path A (Month 6): wraps Grounding DINO for zero-shot detection
  - Path B (Month 8): wraps fine-tuned YOLO-nano via ultralytics
  - Fallback: returns has_det=False so the pipeline silently uses full-image VLM

The caller (app.py run_full_analysis) checks `det_result.has_det` to decide
whether to send a crop or the full image to the VLM.

Usage:
    from detector_engine import run_detector, DetectionResult
    det = run_detector(img_bgr, config)
    if det.has_det:
        crop = det.best_crop
        bbox = det.best_bbox
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

ROOT_DIR   = Path(__file__).parent.parent
YOLO_MODEL = ROOT_DIR / "models" / "yolo_defect.pt"

# Minimum detection confidence to accept a box
DET_THRESHOLD = 0.30
# Minimum box area as fraction of image (filters out tiny spurious detections)
MIN_BOX_AREA_RATIO = 0.005


# ── Output dataclass ─────────────────────────────────────────────────────────

@dataclass
class DetectionResult:
    """Stage 1 detector output."""
    boxes:     list = field(default_factory=list)
    # each box: {"bbox": [x, y, w, h], "conf": float, "class": str}
    best_crop: Optional[np.ndarray] = None   # BGR crop of highest-conf box
    best_bbox: Optional[tuple]      = None   # (x, y, w, h) of best_crop
    det_score: float                = 0.0    # max confidence across boxes
    has_det:   bool                 = False  # any box above threshold?
    source:    str                  = "none" # "yolo" | "grounding_dino" | "none"


# ── Box utilities ─────────────────────────────────────────────────────────────

def _crop_from_bbox(img: np.ndarray, bbox: tuple, pad_ratio: float = 0.10) -> np.ndarray:
    """Crop image to bbox with optional padding. Clamps to image bounds."""
    x, y, w, h = [int(v) for v in bbox]
    H, W = img.shape[:2]
    pad_x = int(w * pad_ratio)
    pad_y = int(h * pad_ratio)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(W, x + w + pad_x)
    y2 = min(H, y + h + pad_y)
    return img[y1:y2, x1:x2]


def _filter_boxes(boxes: list, img_h: int, img_w: int) -> list:
    """Remove boxes below area threshold."""
    total = img_h * img_w
    return [
        b for b in boxes
        if b["bbox"][2] * b["bbox"][3] >= total * MIN_BOX_AREA_RATIO
    ]


# ── Path A: Grounding DINO (zero-shot, Month 6) ──────────────────────────────

_GDINO_MODEL  = None   # singleton

GDINO_CAPTION = (
    "manufacturing defect . scratch . contamination . crack . "
    "solder bridge . broken wire . gap . missing component . bubble"
)
GDINO_BOX_THRESH  = 0.25
GDINO_TEXT_THRESH = 0.25


def _run_grounding_dino(img_bgr: np.ndarray, threshold: float = DET_THRESHOLD) -> list:
    """Run Grounding DINO zero-shot. Returns list of box dicts.
    Silently returns [] if groundingdino package is not installed.
    """
    global _GDINO_MODEL
    try:
        import torch
        from groundingdino.util.inference import load_model, load_image, predict
        from groundingdino.util import box_ops
    except ImportError:
        logger.debug("groundingdino not installed — Stage 1 DINO unavailable")
        return []

    if _GDINO_MODEL is None:
        cfg  = ROOT_DIR / "models" / "GroundingDINO_SwinT_OGC.cfg.py"
        ckpt = ROOT_DIR / "models" / "groundingdino_swint_ogc.pth"
        if not ckpt.exists():
            logger.warning("Grounding DINO checkpoint not found: %s", ckpt)
            return []
        _GDINO_MODEL = load_model(str(cfg), str(ckpt))
        logger.info("Grounding DINO model loaded")

    # Convert BGR → PIL-style tensor
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    import torchvision.transforms.functional as F
    import PIL.Image
    pil = PIL.Image.fromarray(rgb)
    transform_img = F.to_tensor(pil).unsqueeze(0)

    with torch.no_grad():
        boxes_t, logits, _ = predict(
            model=_GDINO_MODEL,
            image=transform_img,
            caption=GDINO_CAPTION,
            box_threshold=max(threshold, GDINO_BOX_THRESH),
            text_threshold=GDINO_TEXT_THRESH,
        )

    H, W = img_bgr.shape[:2]
    boxes_xyxy = box_ops.box_cxcywh_to_xyxy(boxes_t) * torch.tensor([W, H, W, H])
    result = []
    for box, logit in zip(boxes_xyxy.tolist(), logits.tolist()):
        x1, y1, x2, y2 = [max(0, int(v)) for v in box]
        result.append({
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "conf": round(float(logit), 4),
            "class": "defect_candidate",
        })
    logger.debug("Grounding DINO: %d boxes found", len(result))
    return result


# ── Path B: YOLO-nano (fine-tuned, Month 8) ───────────────────────────────────

_YOLO_MODEL = None   # singleton


def _run_yolo(img_bgr: np.ndarray, threshold: float = DET_THRESHOLD) -> list:
    """Run fine-tuned YOLO-nano. Returns list of box dicts.
    Silently returns [] if ultralytics or model checkpoint is not available.
    """
    global _YOLO_MODEL
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.debug("ultralytics not installed — YOLO Stage 1 unavailable")
        return []

    if not YOLO_MODEL.exists():
        logger.debug("YOLO checkpoint not found: %s", YOLO_MODEL)
        return []

    if _YOLO_MODEL is None:
        _YOLO_MODEL = YOLO(str(YOLO_MODEL))
        logger.info("YOLO model loaded: %s", YOLO_MODEL.name)

    results = _YOLO_MODEL.predict(img_bgr, conf=threshold, verbose=False)
    boxes   = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            boxes.append({
                "bbox": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                "conf": round(float(box.conf[0]), 4),
                "class": r.names[int(box.cls[0])],
            })
    logger.debug("YOLO: %d boxes found", len(boxes))
    return boxes


# ── Public run_detector() ────────────────────────────────────────────────────

def run_detector(img_bgr: np.ndarray, config: dict) -> DetectionResult:
    """Run Stage 1 detection. Tries YOLO first (faster), falls back to DINO.

    Returns DetectionResult with has_det=False when:
      - `enable_detector` is False in config (sidebar toggle)
      - Neither model is installed or available
      - All boxes are below the confidence threshold
    """
    if not config.get("enable_detector", False):
        return DetectionResult()

    threshold = float(config.get("det_threshold", DET_THRESHOLD))
    H, W      = img_bgr.shape[:2]

    # Try YOLO first (fast, fine-tuned)
    boxes  = _run_yolo(img_bgr, threshold)
    source = "yolo"

    # Fall back to Grounding DINO if YOLO unavailable
    if not boxes:
        boxes  = _run_grounding_dino(img_bgr, threshold)
        source = "grounding_dino"

    if not boxes:
        return DetectionResult(source="none")

    # Filter tiny boxes
    boxes = _filter_boxes(boxes, H, W)
    if not boxes:
        return DetectionResult(source=source)

    # Keep only boxes above threshold
    boxes = [b for b in boxes if b["conf"] >= threshold]
    if not boxes:
        return DetectionResult(source=source)

    # Sort by confidence descending
    boxes.sort(key=lambda b: b["conf"], reverse=True)
    best = boxes[0]
    crop = _crop_from_bbox(img_bgr, best["bbox"])

    return DetectionResult(
        boxes     = boxes,
        best_crop = crop,
        best_bbox = tuple(best["bbox"]),
        det_score = best["conf"],
        has_det   = True,
        source    = source,
    )


# ── Overlay helper ────────────────────────────────────────────────────────────

def draw_detections(img_bgr: np.ndarray, det: DetectionResult) -> np.ndarray:
    """Draw all detected boxes on image for UI display."""
    if not det.has_det:
        return img_bgr
    out = img_bgr.copy()
    for box in det.boxes:
        x, y, w, h = [int(v) for v in box["bbox"]]
        conf  = box["conf"]
        color = (0, 220, 0)   # green
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            out, f"{conf:.2f}", (x, max(0, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
        )
    return out
