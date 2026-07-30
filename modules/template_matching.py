"""
Template Matching Engine (docs/template_matching.md)

Builds a median "good" template per category from clean reference images.
At inference, computes SSIM between the input and template to produce a
structural anomaly score — complementary to PatchCore.

PatchCore:          best for texture anomalies (grid, fabric)
Template Matching:  best for structural anomalies (missing part, misalignment)

Usage:
    from template_matching import build_template, score_template, detect_category

    # Build (offline, once per category)
    build_template(
        Path("data/MANUFACTURING_DEFECTS/1_PCB_Solder/good"),
        Path("data/templates/PCB_Solder_template.npy"),
    )

    # Inference
    result = score_template(img_bgr, "PCB_Solder")
    # result: {ssim_score, is_anomalous, anomaly_map, diff_overlay, threshold, source}
"""

import json
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

TEMPLATE_DIR = Path(__file__).parent.parent / "data" / "templates"
TEMPLATE_SIZE = (256, 256)   # all templates resized to this

# Category thresholds — lower = more sensitive (flags when SSIM drops below)
SSIM_THRESHOLDS: dict[str, float] = {
    "PCB_Solder":          0.72,
    "Display_Glass":       0.80,
    "Mechanical_Housing":  0.70,
    "default":             0.75,
}

# Mapping: category name → template file stem
CATEGORY_TEMPLATE_MAP = {
    "PCB_Solder":         "PCB_Solder_template",
    "Display_Glass":      "Display_Glass_template",
    "Mechanical_Housing": "Mechanical_Housing_template",
}

# Same filename aliases as patchcore_engine for consistency
CATEGORY_ALIASES = {
    "1_pcb_solder": "PCB_Solder",  "pcb": "PCB_Solder",
    "solder": "PCB_Solder",        "transistor": "PCB_Solder",
    "2_display_glass": "Display_Glass", "display": "Display_Glass",
    "glass": "Display_Glass",      "grid": "Display_Glass",
    "3_mechanical": "Mechanical_Housing", "mechanical": "Mechanical_Housing",
    "housing": "Mechanical_Housing", "screw": "Mechanical_Housing",
    "cable": "Mechanical_Housing", "connector": "Mechanical_Housing",
}

# ── scikit-image lazy import ─────────────────────────────────────────────────

def _ssim(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    """Return (score, diff_map) using skimage if available, else fallback."""
    try:
        from skimage.metrics import structural_similarity
        score, diff = structural_similarity(
            a, b, full=True, data_range=255
        )
        return float(score), diff.astype(np.float32)
    except ImportError:
        # Pure-NumPy SSIM approximation (less accurate but no extra dep)
        logger.warning("scikit-image not installed — using NumPy SSIM approximation")
        C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        a_f, b_f = a.astype(np.float64), b.astype(np.float64)
        mu1, mu2 = a_f.mean(), b_f.mean()
        s1, s2   = a_f.std(), b_f.std()
        cov      = float(np.mean((a_f - mu1) * (b_f - mu2)))
        num      = (2 * mu1 * mu2 + C1) * (2 * cov + C2)
        den      = (mu1 ** 2 + mu2 ** 2 + C1) * (s1 ** 2 + s2 ** 2 + C2)
        score    = float(num / den) if den > 0 else 0.0
        diff     = np.ones_like(a, dtype=np.float32) * (score)
        return score, diff


# ── Template paths ───────────────────────────────────────────────────────────

def _template_path(category: str) -> Path:
    stem = CATEGORY_TEMPLATE_MAP.get(category, f"{category}_template")
    return TEMPLATE_DIR / f"{stem}.npy"


def _meta_path(category: str) -> Path:
    stem = CATEGORY_TEMPLATE_MAP.get(category, f"{category}_template")
    return TEMPLATE_DIR / f"{stem}_meta.json"


# ── Build ────────────────────────────────────────────────────────────────────

def build_template(
    good_images_dir: Path,
    save_path: Optional[Path] = None,
    category: Optional[str] = None,
) -> dict:
    """Build a median template from all good images in a directory.

    Args:
        good_images_dir: path containing .jpg/.png good component images
        save_path:       explicit .npy save path (auto-derived if None)
        category:        category name for threshold lookup (auto-derived if None)

    Returns metadata dict: {n_images, mean_ssim, std_ssim, threshold}
    """
    exts  = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    imgs  = []
    for ext in exts:
        imgs.extend(sorted(good_images_dir.glob(ext)))

    if not imgs:
        raise ValueError(f"No images found in {good_images_dir}")

    if category is None:
        # Derive from parent folder name
        category = detect_category(good_images_dir.name)

    if save_path is None:
        TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
        save_path = _template_path(category)

    logger.info("Building template for %s from %d images", category, len(imgs))

    # Load + convert to grayscale + resize
    gray_stack = []
    for p in imgs:
        img = cv2.imread(str(p))
        if img is None:
            logger.warning("Skipping: %s", p)
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, TEMPLATE_SIZE)
        gray_stack.append(gray.astype(np.float32))

    if not gray_stack:
        raise ValueError(f"All images in {good_images_dir} were unreadable")

    stack    = np.stack(gray_stack, axis=0)            # (N, 256, 256)
    template = np.median(stack, axis=0).astype(np.uint8)  # (256, 256)

    # Compute intra-class SSIM scores for threshold guidance
    scores = []
    for g in gray_stack:
        s, _ = _ssim(template, g.astype(np.uint8))
        scores.append(s)

    mean_ssim = float(np.mean(scores))
    std_ssim  = float(np.std(scores))
    # Recommended threshold: mean - 3*std (catches most outliers)
    rec_thresh = max(0.40, round(mean_ssim - 3 * std_ssim, 3))

    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(save_path), template)

    meta = {
        "category":       category,
        "n_images":       len(gray_stack),
        "template_size":  list(TEMPLATE_SIZE),
        "mean_ssim":      round(mean_ssim, 4),
        "std_ssim":       round(std_ssim, 4),
        "recommended_threshold": rec_thresh,
        "threshold_used": SSIM_THRESHOLDS.get(category, SSIM_THRESHOLDS["default"]),
        "save_path":      str(save_path),
    }
    with open(_meta_path(category), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info(
        "Template saved: %s | mean_SSIM=%.4f ± %.4f | recommended_threshold=%.3f",
        save_path.name, mean_ssim, std_ssim, rec_thresh,
    )
    return meta


# ── Load ─────────────────────────────────────────────────────────────────────

def load_template(category: str) -> np.ndarray:
    """Load template .npy for a category. Raises FileNotFoundError if not built."""
    path = _template_path(category)
    if not path.exists():
        raise FileNotFoundError(
            f"Template not found for '{category}': {path}\n"
            f"Build it first: python scripts/build_templates.py --category {category}"
        )
    return np.load(str(path))


# ── Heatmap helper ────────────────────────────────────────────────────────────

def _make_diff_overlay(anomaly_map: np.ndarray, img_bgr: np.ndarray) -> np.ndarray:
    """Blend a jet heatmap of the anomaly map onto the original image."""
    h, w = img_bgr.shape[:2]
    amap_u8 = cv2.normalize(anomaly_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    amap_resized = cv2.resize(amap_u8, (w, h), interpolation=cv2.INTER_LINEAR)
    jet = cv2.applyColorMap(amap_resized, cv2.COLORMAP_JET)
    return cv2.addWeighted(img_bgr, 0.55, jet, 0.45, 0)


# ── Score ─────────────────────────────────────────────────────────────────────

def score_template(img_bgr: np.ndarray, category: str) -> dict:
    """Compute SSIM between img_bgr and the category template.

    Returns:
        ssim_score    float [0,1] — higher = more similar to template (good)
        is_anomalous  bool  — ssim_score < threshold
        anomaly_map   ndarray (256, 256) float — per-pixel (1 - ssim_diff)
        diff_overlay  ndarray (H, W, 3) BGR — heatmap overlay
        threshold     float — threshold used
        source        str   — "template_matching"
    """
    template = load_template(category)       # (256, 256) uint8
    threshold = SSIM_THRESHOLDS.get(category, SSIM_THRESHOLDS["default"])

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, TEMPLATE_SIZE)

    score, diff_map = _ssim(template, gray)
    anomaly_map = (1.0 - diff_map).astype(np.float32)  # high = anomalous

    overlay = _make_diff_overlay(anomaly_map, img_bgr)

    logger.debug(
        "Template SSIM: %.4f (threshold=%.3f) → %s",
        score, threshold, "ANOMALOUS" if score < threshold else "OK",
    )

    return {
        "ssim_score":    round(score, 4),
        "is_anomalous":  score < threshold,
        "anomaly_map":   anomaly_map,
        "diff_overlay":  overlay,
        "threshold":     threshold,
        "source":        "template_matching",
    }


# ── Fused score ───────────────────────────────────────────────────────────────

def fused_anomaly_score(
    cv_score:   float,
    tmpl_result: Optional[dict],
    pc_result:   Optional[dict],
) -> float:
    """Combine cv_anomaly, template, and PatchCore signals into one score [0,1].

    All inputs are normalised to [0,1] before taking the max:
    - cv_score from cv_anomaly.score_image(): already in [0,1]
    - cv_score from patchcore: raw L2 distance — normalised by /PATCHCORE_DIST_CAP
    - template SSIM distance: 1 - ssim_score, already in [0,1]
    - pc_result (if separate from cv_score): normalised same way
    """
    PATCHCORE_DIST_CAP = 10.0   # typical max L2 dist for ResNet-18 patch embeddings

    scores = []

    # First signal: cv_score — determine if it's a raw PatchCore distance or [0,1]
    if pc_result and pc_result.get("source") == "patchcore" and cv_score > 1.0:
        # cv_score IS the PatchCore raw distance — normalise it
        scores.append(min(1.0, cv_score / PATCHCORE_DIST_CAP))
    else:
        # cv_anomaly score already in [0,1]
        scores.append(float(cv_score))

    # Template SSIM distance
    if tmpl_result:
        scores.append(float(1.0 - tmpl_result["ssim_score"]))

    # PatchCore result as separate signal (when cv_score came from cv_anomaly)
    if pc_result and pc_result.get("source") == "patchcore" and cv_score <= 1.0:
        pc_norm = min(1.0, float(pc_result["anomaly_score"]) / PATCHCORE_DIST_CAP)
        scores.append(pc_norm)

    return round(max(scores), 5)


# ── Category detection ────────────────────────────────────────────────────────

def detect_category(filename: str, vlm_result=None) -> str:
    """Infer category from filename or VLM result. Mirrors patchcore_engine logic."""
    name_lower = Path(filename).stem.lower()
    for key, cat in CATEGORY_ALIASES.items():
        if key in name_lower:
            return cat
    if vlm_result is not None:
        jenis = (getattr(vlm_result, "jenis_cacat", None) or "").lower()
        if any(k in jenis for k in ("solder", "pcb", "bridge", "joint", "pad")):
            return "PCB_Solder"
        if any(k in jenis for k in ("crack", "glass", "display", "panel", "bubble", "grid")):
            return "Display_Glass"
        if any(k in jenis for k in ("screw", "housing", "connector", "cable", "gap")):
            return "Mechanical_Housing"
    return "default"


# ── Auto-rebuild trigger ──────────────────────────────────────────────────────

def maybe_rebuild_template(category: str, good_images_dir: Path, min_new: int = 5) -> bool:
    """Rebuild template if enough new good images have been added.

    Called by scripts/update_ground_truth.py after feedback processing.
    Returns True if template was rebuilt.
    """
    meta_p = _meta_path(category)
    if meta_p.exists():
        with open(meta_p, encoding="utf-8") as f:
            meta = json.load(f)
        prev_n = meta.get("n_images", 0)
    else:
        prev_n = 0

    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    current_n = sum(len(list(good_images_dir.glob(e))) for e in exts)

    if current_n >= prev_n + min_new:
        logger.info(
            "Rebuilding template for %s: %d → %d good images",
            category, prev_n, current_n,
        )
        try:
            build_template(good_images_dir, category=category)
            return True
        except Exception as exc:
            logger.error("Template rebuild failed for %s: %s", category, exc)
    return False
