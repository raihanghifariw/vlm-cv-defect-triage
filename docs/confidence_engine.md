# Confidence Engine

## Purpose

The Confidence Engine replaces the current uncalibrated `probabilitas` field from LLaVA, which returns 0.0 or 1.0 in almost every case, making the probability thresholds in `heuristic_engine.py` (0.50, 0.70, 0.75, 0.85) meaningless. The goal is to produce a calibrated confidence score in [0,1] that genuinely reflects the system's certainty about a verdict.

---

## Problem with Current State

LLaVA-7B outputs probability as a free-text number inside JSON. It is not a softmax score from a classification head — it is a generated token. This means:

- The model almost always outputs `1.0` for PASS and `0.9`–`1.0` for DEFECT
- There is no distribution across examples — no meaningful spread
- Calibration curve is U-shaped: model is systematically overconfident
- All rule thresholds in `heuristic_engine.evaluate()` fire on the same edge cases

Evidence from session CSV: every row shows 100% probability regardless of defect type or image quality.

---

## Design: Multi-Source Confidence Fusion

The Confidence Engine fuses three independent signals:

```
Signal 1: VLM raw probability        (weight: 0.35)  — after Platt scaling
Signal 2: CV anomaly score            (weight: 0.40)  — from cv_anomaly.score_image()
Signal 3: JSON parse quality          (weight: 0.25)  — parse_success + field completeness
                                                ↓
                              Weighted fusion → calibrated_confidence [0,1]
                                                ↓
                              Confidence tier: HIGH / MEDIUM / LOW / UNRELIABLE
```

### Signal 1 — Platt Scaling on VLM Probability

Platt scaling fits a logistic regression on top of raw VLM output to map overconfident scores to calibrated ones.

Training procedure:
1. Run VLM on data/eval_set/ (images with known labels from eval_labels.json)
2. Collect (raw_prob, true_label) pairs — minimum 200 samples
3. Fit sklearn.linear_model.LogisticRegression on raw_prob as single feature
4. Serialize scaler to modules/confidence_scaler.pkl

If scaler file does not exist, fall back to conservative shrinkage: calibrated = 0.5 + (raw_prob - 0.5) * 0.6

### Signal 2 — CV Anomaly Score as Confidence Modifier

The CV anomaly score from cv_anomaly.score_image() is independent of LLaVA.

```
If verdict == DEFECT:
    cv_boost = min(cv_score * 3.0, 0.30)   # up to +30 points
    confidence += cv_boost

If verdict == PASS:
    cv_penalty = min(cv_score * 5.0, 0.40)  # up to -40 points
    confidence -= cv_penalty
```

### Signal 3 — Parse Quality Score

```python
def parse_quality_score(vlm_result) -> float:
    score = 1.0
    if not vlm_result.parse_success:
        score -= 0.5
    if vlm_result.alasan_teknis in ("-", "", None):
        score -= 0.2
    if vlm_result.rekomendasi_tindakan in ("-", "", None):
        score -= 0.15
    if vlm_result.jenis_cacat is None and vlm_result.status_cacat == "DEFECT":
        score -= 0.15
    return max(0.0, score)
```

---

## Confidence Tiers

| Calibrated Score | Tier | Heuristic Action |
|-----------------|------|-----------------|
| >= 0.80 | HIGH | Auto-verdict, no manual review |
| 0.60 – 0.79 | MEDIUM | Verdict stands, flag for sampling audit |
| 0.40 – 0.59 | LOW | Force UNCERTAIN, route to manual inspector |
| < 0.40 | UNRELIABLE | Reject result, re-capture image, log incident |

---

## Integration Points

| File | Change |
|------|--------|
| modules/confidence_engine.py | New module — implements all three signals + fusion |
| modules/heuristic_engine.py | evaluate() imports ConfidenceEngine, replaces _determine_confidence() |
| app.py | render_kpi_metrics() shows calibrated confidence tier with color coding |
| evaluate.py | New --mode calibration suite: plots reliability diagram, computes ECE |

---

## Implementation Roadmap

| Phase | Milestone | Effort |
|-------|-----------|--------|
| Phase 1 (Month 1) | Conservative shrinkage fallback, parse quality signal | 1 day |
| Phase 2 (Month 3) | Collect 200+ eval samples, fit Platt scaler | 3 days |
| Phase 3 (Month 6) | Isotonic regression, monthly recalibration job | 1 week |
| Phase 4 (Month 9) | Temperature scaling (requires fine-tune) | 2 weeks |

---

## Acceptance Criteria

- Expected Calibration Error (ECE) < 0.10 on held-out eval set
- HIGH confidence tier achieves >= 85% correct verdicts
- LOW confidence tier correctly routes uncertain cases to manual review
- modules/confidence_scaler.pkl versioned in git with training metadata sidecar