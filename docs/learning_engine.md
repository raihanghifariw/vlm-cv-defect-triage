---
# Learning Engine

## Purpose

The Learning Engine implements an active learning loop that allows the system to improve automatically from QC inspector feedback without requiring full model retraining. It addresses the core limitation that the system is currently static — model accuracy does not improve over time regardless of how many images are processed.

---

## Problem with Current State

- No feedback mechanism exists. Inspectors cannot mark a PASS verdict as wrong.
- `st.session_state.history` in app.py is cleared on every Streamlit restart.
- The `data/ground_truth/` JSON files are written once during dataset download and never updated.
- `evaluate.py` uses simulated predictions (80/90% correct random noise) because no real VLM prediction log exists.
- Result: the system cannot learn, and evaluation metrics are fictional.

---

## Design

### Step 1 — Feedback Collection

Add a Confirm/Reject UI in app.py for each analysis result:

```
┌─────────────────────────────────────────┐
│  Verdict: UNCERTAIN                     │
│  [✓ Confirm DEFECT]  [✗ Mark as PASS]  │
│  Defect type: [dropdown]                │
│  Notes: [text input]                    │
└─────────────────────────────────────────┘
```

On confirm, write to `data/feedback/feedback_log.jsonl`:

```json
{"timestamp": "2026-07-21T18:42:49",
 "filename": "grid_broken_001.jpg",
 "vlm_verdict": "UNCERTAIN",
 "human_label": "DEFECT",
 "defect_type": "broken_wire",
 "operator_id": "QC-03",
 "cv_score": 0.089,
 "vlm_raw_prob": 1.0}
```

### Step 2 — Feedback-Driven Ground Truth Update

A nightly job (`scripts/update_ground_truth.py`) reads `feedback_log.jsonl` and:
1. Updates `data/ground_truth/eval_labels.json` with human-confirmed labels
2. Copies the image to `data/eval_set/` with the confirmed label
3. Computes corrected Macro F1 from actual VLM predictions vs confirmed labels
4. Writes updated metrics to `logs/learning_progress.json`

### Step 3 — Threshold Recalibration

Every 500 new feedback records, re-run Platt scaling calibration (see confidence_engine.md) and update `modules/confidence_scaler.pkl`.

Every 200 new feedback records, re-optimize heuristic thresholds:

```python
# Grid search over probability_defect_high in [0.50, 0.60, 0.70, 0.80]
# Minimize: FP rate on PASS units (false alarms annoy operators)
# Subject to: recall on DEFECT units >= 0.85 (safety constraint)
best_threshold = grid_search_threshold(feedback_records)
update_config("probability_defect_high", best_threshold)
```

### Step 4 — LoRA Fine-Tuning Trigger (Month 9+)

When feedback corpus reaches 2000 confirmed samples with at least 400 DEFECT:
1. Export LLAVA-compatible training format: `(image, instruction, response)` triples
2. Launch LoRA fine-tuning job on available GPU (RTX 3080+ recommended)
3. Evaluate new adapter on held-out test set (never used in training)
4. If F1 improves >= 0.05, promote new adapter to production
5. Keep previous adapter as fallback for 2 weeks

---

## Data Flow

```
Inspector feedback (app.py)
    │
    ▼
data/feedback/feedback_log.jsonl
    │
    ├──► scripts/update_ground_truth.py (nightly)
    │        │
    │        ├──► data/ground_truth/eval_labels.json (updated)
    │        ├──► data/eval_set/ (new labeled images)
    │        └──► logs/learning_progress.json (metrics)
    │
    └──► scripts/recalibrate_confidence.py (every 500 records)
             │
             ├──► modules/confidence_scaler.pkl (updated)
             └──► modules/threshold_config.json (updated)
```

---

## Integration Points

| File | Change |
|------|--------|
| app.py | Add Confirm/Reject UI after each verdict render |
| data/feedback/ | New directory, feedback_log.jsonl |
| scripts/update_ground_truth.py | New script, run nightly via Task Scheduler |
| scripts/recalibrate_confidence.py | New script, run after 500 feedback records |
| evaluate.py | Read actual predictions from logs/, replace simulation |
| modules/confidence_engine.py | Consume updated confidence_scaler.pkl |

---

## Implementation Roadmap

| Phase | Milestone | Effort |
|-------|-----------|--------|
| Month 1 | Confirm/Reject UI + feedback_log.jsonl writer | 2 days |
| Month 2 | update_ground_truth.py + real evaluate.py metrics | 3 days |
| Month 4 | Threshold recalibration from feedback | 1 week |
| Month 7 | Confidence recalibration (Platt) from feedback | 3 days |
| Month 10 | LoRA fine-tuning pipeline (requires 2000 samples) | 3 weeks |

---

## Acceptance Criteria

- After 500 feedback records: Macro F1 on real predictions >= 0.75
- After 1000 feedback records: Macro F1 >= 0.82
- False negative rate (DEFECT labeled as PASS) < 5% after threshold recalibration
- LoRA fine-tuned model outperforms base LLaVA-7B by >= 0.05 F1 on texture defects
- feedback_log.jsonl is append-only, never modified, max 90 days retained then archived
---
