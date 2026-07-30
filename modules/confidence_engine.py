"""
Confidence Engine — Phase 1 (docs/confidence_engine.md)

Fuses three independent signals into a calibrated confidence score [0,1]:
  Signal 1: VLM raw probability  (weight 0.35) — shrinkage fallback until Platt scaler is trained
  Signal 2: CV anomaly score     (weight 0.40) — from cv_anomaly.score_image()
  Signal 3: JSON parse quality   (weight 0.25) — parse_success + field completeness

Confidence tiers:
  >= 0.80  HIGH        auto-verdict, no manual review
  0.60-0.79 MEDIUM     verdict stands, flag for sampling audit
  0.40-0.59 LOW        force UNCERTAIN, route to manual inspector
  < 0.40   UNRELIABLE  reject result, re-capture image

Phase 2 (Month 3): replace shrinkage with Platt scaling from confidence_scaler.pkl
"""

import logging
import pickle
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Weights must sum to 1.0
_W_VLM = 0.35
_W_CV  = 0.40
_W_PQ  = 0.25

# Shrinkage factor: pulls overconfident VLM scores toward 0.5
# calibrated = 0.5 + (raw - 0.5) * SHRINKAGE
_SHRINKAGE = 0.60

SCALER_PATH = Path(__file__).parent / "confidence_scaler.pkl"


def _load_platt_scaler():
    """Load fitted Platt scaler if available, else return None."""
    if SCALER_PATH.exists():
        try:
            with open(SCALER_PATH, "rb") as f:
                scaler = pickle.load(f)
            logger.info("Platt scaler loaded from %s", SCALER_PATH)
            return scaler
        except Exception as exc:
            logger.warning("Failed to load confidence_scaler.pkl: %s — using shrinkage", exc)
    return None


# Module-level singleton — loaded once at import time
_platt_scaler = _load_platt_scaler()


def _calibrate_vlm_prob(raw_prob: float, verdict: str) -> float:
    """Apply Platt scaling if scaler exists, else conservative shrinkage."""
    global _platt_scaler
    if _platt_scaler is not None:
        try:
            import numpy as np
            prob = float(_platt_scaler.predict_proba([[raw_prob]])[0][1])
            logger.debug("Platt calibrated: %.3f -> %.3f", raw_prob, prob)
            return float(np.clip(prob, 0.0, 1.0))
        except Exception as exc:
            logger.warning("Platt scaler predict failed: %s — falling back to shrinkage", exc)
            _platt_scaler = None

    # Shrinkage fallback
    calibrated = 0.5 + (raw_prob - 0.5) * _SHRINKAGE
    return max(0.0, min(1.0, calibrated))


def parse_quality_score(vlm_result) -> float:
    """Score VLM output completeness [0, 1].

    Deductions:
      -0.50  parse_success is False
      -0.20  alasan_teknis is empty / dash / None
      -0.15  rekomendasi_tindakan is empty / dash / None
      -0.15  jenis_cacat is None when status is DEFECT
    """
    score = 1.0
    if not getattr(vlm_result, "parse_success", True):
        score -= 0.50
    alasan = getattr(vlm_result, "alasan_teknis", None)
    if alasan in ("-", "", None):
        score -= 0.20
    rekomendasi = getattr(vlm_result, "rekomendasi_tindakan", None)
    if rekomendasi in ("-", "", None):
        score -= 0.15
    jenis = getattr(vlm_result, "jenis_cacat", None)
    status = getattr(vlm_result, "status_cacat", "")
    if jenis is None and status == "DEFECT":
        score -= 0.15
    return max(0.0, score)


def _cv_signal(cv_score: float, verdict: str) -> float:
    """Convert CV anomaly score to a confidence signal [0, 1].

    For DEFECT: CV confirmation boosts confidence.
    For PASS:   CV anomaly penalises confidence.
    For UNCERTAIN: neutral — use score directly as uncertainty signal.
    """
    if verdict == "DEFECT":
        boost = min(cv_score * 3.0, 0.30)
        return min(1.0, 0.70 + boost)        # base 0.70, up to 1.0
    elif verdict == "PASS":
        penalty = min(cv_score * 5.0, 0.40)
        return max(0.0, 1.0 - penalty)       # base 1.0, down to 0.60
    else:  # UNCERTAIN
        return max(0.0, 1.0 - cv_score * 2.0)


def calibrate(vlm_result, cv_score: float = 0.0, verdict: str = "") -> dict:
    """Compute calibrated confidence score and tier.

    Args:
        vlm_result: VLMResult object (needs .probabilitas, .status_cacat,
                    .parse_success, .alasan_teknis, .rekomendasi_tindakan, .jenis_cacat)
        cv_score:   anomaly_score from cv_anomaly.score_image()
        verdict:    final_verdict from heuristic_engine (PASS/DEFECT/UNCERTAIN)
                    If empty, falls back to vlm_result.status_cacat

    Returns dict:
        calibrated_confidence  float [0,1]
        confidence_tier        str HIGH/MEDIUM/LOW/UNRELIABLE
        vlm_signal             float — calibrated VLM component
        cv_signal              float — CV component
        parse_quality          float — parse quality component
    """
    raw_prob = float(getattr(vlm_result, "probabilitas", 0.5))
    status   = verdict or getattr(vlm_result, "status_cacat", "UNKNOWN")

    vlm_sig = _calibrate_vlm_prob(raw_prob, status)
    cv_sig  = _cv_signal(cv_score, status)
    pq_sig  = parse_quality_score(vlm_result)

    fused = _W_VLM * vlm_sig + _W_CV * cv_sig + _W_PQ * pq_sig
    fused = round(max(0.0, min(1.0, fused)), 4)

    if fused >= 0.80:
        tier = "HIGH"
    elif fused >= 0.60:
        tier = "MEDIUM"
    elif fused >= 0.40:
        tier = "LOW"
    else:
        tier = "UNRELIABLE"

    logger.debug(
        "Confidence: vlm=%.3f cv=%.3f pq=%.3f -> fused=%.3f [%s]",
        vlm_sig, cv_sig, pq_sig, fused, tier,
    )

    return {
        "calibrated_confidence": fused,
        "confidence_tier":       tier,
        "vlm_signal":            round(vlm_sig, 4),
        "cv_signal":             round(cv_sig, 4),
        "parse_quality":         round(pq_sig, 4),
    }


def reload_scaler():
    """Force reload of confidence_scaler.pkl (call after recalibration job runs)."""
    global _platt_scaler
    _platt_scaler = _load_platt_scaler()
