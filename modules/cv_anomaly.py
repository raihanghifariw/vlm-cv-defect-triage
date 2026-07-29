"""
Classical CV Anomaly Detector - second opinion independent of LLaVA.
LLaVA-7B returns PASS at 100% confidence on texture defects (bent wire,
metal contamination). This module flags them using local variance analysis.
"""
import logging
import cv2
import numpy as np

logger = logging.getLogger(__name__)

ANOMALY_SCORE_THRESHOLD = 0.04
WINDOW_SIZE             = 16
DEVIATION_MULTIPLIER    = 2.5


def score_image(img: np.ndarray) -> dict:
    """Run on any preprocessed BGR image. Returns anomaly_score and is_anomalous flag."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k    = np.ones((WINDOW_SIZE, WINDOW_SIZE), np.float32) / (WINDOW_SIZE ** 2)
    mean    = cv2.filter2D(gray, -1, k)
    mean_sq = cv2.filter2D(gray ** 2, -1, k)
    var_map = np.maximum(mean_sq - mean ** 2, 0.0)

    flat   = var_map.flatten()
    bg_var = float(np.percentile(flat, 60))
    bg_std = float(np.std(flat[flat <= np.percentile(flat, 60)]))
    thresh = bg_var + DEVIATION_MULTIPLIER * max(bg_std, 1.0)

    mask   = (var_map > thresh).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (8, 8))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    n_px  = int(np.sum(mask > 0))
    score = n_px / max(gray.size, 1)

    logger.debug("CV anomaly: score=%.4f flagged=%s", score, score >= ANOMALY_SCORE_THRESHOLD)
    return {
        "anomaly_score":  round(score, 5),
        "is_anomalous":   score >= ANOMALY_SCORE_THRESHOLD,
        "anomaly_mask":   mask,
        "background_var": round(bg_var, 2),
        "peak_var":       round(float(var_map.max()), 2),
        "anomaly_pixels": n_px,
        "threshold_used": round(thresh, 2),
    }


def overlay_anomaly_mask(img: np.ndarray, mask: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend red overlay on anomalous pixels for UI visualization."""
    out   = img.copy().astype(np.float32)
    red   = np.zeros_like(out)
    red[:, :, 2] = 255.0
    blend = out * (1 - alpha) + red * alpha
    out[mask > 0] = blend[mask > 0]
    return np.clip(out, 0, 255).astype(np.uint8)
