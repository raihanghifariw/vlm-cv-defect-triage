"""
AI Explain Engine — Phase 1 (docs/ai_explain_engine.md)

Component 1 — Visual Explanation Map (Approach A):
    Overlays the CV anomaly mask on the ORIGINAL image (not the preprocessed one)
    so operators see the defect location in context of the unmodified component photo.
    Saves overlay to data/explanations/<stem>_explain.jpg.

Component 2 — Reasoning Quality Scorer:
    Scores alasan_teknis on three dimensions using regex patterns:
        specificity   — does it mention a location / component reference?
        evidence      — does it describe visible evidence?
        actionability — does the rekomendasi mention a concrete corrective action?
    reasoning_quality = (specificity + evidence + actionability) / 3.0
    Acceptable threshold: >= 0.60

Component 3 (Month 5) — Counterfactual via second VLM prompt — stub only.
Component 4 (Month 8) — PDF report — stub only.
"""

import logging
import re
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

ROOT_DIR       = Path(__file__).parent.parent
EXPLAIN_DIR    = ROOT_DIR / "data" / "explanations"
QUALITY_THRESHOLD = 0.60

# ---------------------------------------------------------------------------
# Regex pattern banks (Component 2)
# ---------------------------------------------------------------------------

SPECIFICITY_PATTERNS = [
    r"\bpin\s*\d+\b",
    r"\bpins?\s+\d+\s+and\s+\d+\b",
    r"\bIC\s+\w+\b",
    r"\bbetween\b",
    r"\bnear\b",
    r"\bat\b.{1,30}\blocation\b",
    r"\btop[\s-]?(left|right|center)\b",
    r"\bbottom[\s-]?(left|right|center)\b",
    r"\bcorner\b",
    r"\bedge\b",
    r"\bregion\b",
    r"\barea\b",
    r"\bsurface\b",
    r"\bjoint\b",
    r"\bpad\s*\d+\b",
    r"\btrace\b",
    r"\bvia\b",
]

EVIDENCE_PATTERNS = [
    r"\bvisible\b",
    r"\bdetected\b",
    r"\bobserved\b",
    r"\bpresent\b",
    r"\bshows?\b",
    r"\bappears?\b.{1,30}\b(crack|bridge|scratch|void|contamination|broken|gap|spot)\b",
    r"\bidentified\b",
    r"\bfound\b",
    r"\bnoticed\b",
    r"\bclearly\b",
    r"\bexhibits?\b",
    r"\bdisplays?\b",
    r"\bindicates?\b",
    r"\bconfirmed\b",
]

ACTIONABILITY_PATTERNS = [
    r"\breduce\b",
    r"\bincrease\b",
    r"\bcheck\b",
    r"\bverify\b",
    r"\breplace\b",
    r"\badjust\b",
    r"\bcalibrate\b",
    r"\bclean\b",
    r"\binspect\b",
    r"\brework\b",
    r"\bremove\b",
    r"\brepair\b",
    r"\btighten\b",
    r"\balign\b",
    r"\bscrap\b",
    r"\bquarantine\b",
    r"\bescalate\b",
    r"\bretest\b",
]


def _match_any(text: str, patterns: list[str]) -> bool:
    """Return True if any pattern matches in text (case-insensitive)."""
    for pat in patterns:
        if re.search(pat, text, re.IGNORECASE):
            return True
    return False


# ---------------------------------------------------------------------------
# Component 2 — Reasoning Quality Scorer
# ---------------------------------------------------------------------------

def score_reasoning(alasan_teknis: Optional[str], rekomendasi_tindakan: Optional[str]) -> dict:
    """Score VLM reasoning quality on three dimensions [0,1] each.

    Returns dict:
        specificity      float  0.0 or 1.0 — location/component reference present
        evidence         float  0.0 or 1.0 — visible evidence described
        actionability    float  0.0 or 1.0 — concrete corrective action mentioned
        reasoning_quality float  mean of above three, range [0,1]
        is_acceptable    bool   reasoning_quality >= QUALITY_THRESHOLD (0.60)
    """
    alasan = (alasan_teknis or "").strip()
    rekomen = (rekomendasi_tindakan or "").strip()
    combined = alasan + " " + rekomen

    specificity   = 1.0 if _match_any(alasan, SPECIFICITY_PATTERNS) else 0.0
    evidence      = 1.0 if _match_any(alasan, EVIDENCE_PATTERNS) else 0.0
    actionability = 1.0 if _match_any(rekomen, ACTIONABILITY_PATTERNS) else 0.0

    quality = round((specificity + evidence + actionability) / 3.0, 4)

    logger.debug(
        "Reasoning quality: spec=%.0f evid=%.0f act=%.0f -> %.3f",
        specificity, evidence, actionability, quality,
    )

    return {
        "specificity":      specificity,
        "evidence":         evidence,
        "actionability":    actionability,
        "reasoning_quality": quality,
        "is_acceptable":    quality >= QUALITY_THRESHOLD,
    }


# ---------------------------------------------------------------------------
# Component 1 — Visual Explanation Map (Approach A)
# ---------------------------------------------------------------------------

def overlay_on_original(
    original_img: np.ndarray,
    anomaly_mask: Optional[np.ndarray],
    alpha: float = 0.40,
    save_path: Optional[Path] = None,
) -> np.ndarray:
    """Overlay the CV anomaly mask on the original (unprocessed) image.

    The mask from cv_anomaly.score_image() is sized to the preprocessed image
    (640x640 letterbox). This function resizes the mask to match the original
    before blending so the operator sees the defect location on the raw photo.

    Args:
        original_img:  BGR ndarray from preprocessor result["original"]
        anomaly_mask:  uint8 mask (0/255) from cv_anomaly result["anomaly_mask"]
                       If None, returns original image unchanged.
        alpha:         blend strength for red overlay (0=none, 1=full red)
        save_path:     if provided, save result as JPEG to this path

    Returns:
        BGR ndarray — original image with red anomaly overlay
    """
    if anomaly_mask is None or anomaly_mask.max() == 0:
        logger.debug("overlay_on_original: no anomaly mask — returning original unchanged")
        return original_img.copy()

    h_orig, w_orig = original_img.shape[:2]

    # Resize mask to original image dimensions
    mask_resized = cv2.resize(
        anomaly_mask, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST
    )

    out   = original_img.copy().astype(np.float32)
    red   = np.zeros_like(out)
    red[:, :, 2] = 255.0
    blend = out * (1 - alpha) + red * alpha
    out[mask_resized > 0] = blend[mask_resized > 0]
    result = np.clip(out, 0, 255).astype(np.uint8)

    if save_path is not None:
        try:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_path), result, [cv2.IMWRITE_JPEG_QUALITY, 88])
            logger.debug("Explanation overlay saved to %s", save_path)
        except OSError as exc:
            logger.warning("Failed to save explanation overlay: %s", exc)

    return result


def explain(
    original_img: np.ndarray,
    anomaly_mask: Optional[np.ndarray],
    vlm_result,
    filename: str = "image",
    save: bool = True,
) -> dict:
    """Run both components and return a combined explanation dict.

    Args:
        original_img:  BGR ndarray (preprocessor result["original"])
        anomaly_mask:  uint8 mask (cv_anomaly result["anomaly_mask"]) or None
        vlm_result:    VLMResult object
        filename:      source image filename (used for save path stem)
        save:          whether to save overlay to data/explanations/

    Returns dict:
        overlay_img        ndarray — original + red anomaly overlay
        reasoning          dict    — from score_reasoning()
        explanation_path   Path or None — where overlay was saved
    """
    alasan   = getattr(vlm_result, "alasan_teknis", None)
    rekomen  = getattr(vlm_result, "rekomendasi_tindakan", None)
    reasoning = score_reasoning(alasan, rekomen)

    stem     = Path(filename).stem
    save_path = EXPLAIN_DIR / f"{stem}_explain.jpg" if save else None

    overlay = overlay_on_original(
        original_img,
        anomaly_mask,
        alpha=0.40,
        save_path=save_path,
    )

    return {
        "overlay_img":      overlay,
        "reasoning":        reasoning,
        "explanation_path": save_path,
    }


# ---------------------------------------------------------------------------
# Component 3 — Counterfactual (stub — Month 5)
# ---------------------------------------------------------------------------

def generate_counterfactual(
    b64_image: str,
    jenis_cacat: str,
    model: str = "llava",
) -> Optional[str]:
    """Generate counterfactual description via second VLM call.

    Stub — implemented in Month 5. Returns None until then.

    When implemented:
        Prompt: "Given this defect image and the defect identified ({jenis_cacat}),
                 describe in one sentence what the component would look like if it
                 were defect-free. Output only the description, no JSON."
    """
    logger.debug("generate_counterfactual: stub — not yet implemented")
    return None
