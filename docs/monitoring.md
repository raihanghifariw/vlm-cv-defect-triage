# Monitoring

## Purpose

The Monitoring layer tracks the system's health and production impact in real-time. Currently, evaluation is entirely offline and manual (`python evaluate.py`). The target state is a live monitoring dashboard that alerts when model performance degrades, defect rates spike, or latency exceeds thresholds.

---

## What to Monitor

### Model Performance Metrics

| Metric | Current Source | Target Source | Alert Threshold |
|--------|---------------|---------------|-----------------|
| Macro F1 | evaluate.py simulation | Real predictions from inspection_history.db | < 0.75 |
| False negative rate | Not measured | feedback_log.jsonl corrections | > 5% |
| JSON parse failure rate | evaluate.py compliance tests | Rolling count from vlm_engine.py | > 1% |
| Keyword compliance rate | evaluate.py keyword suite | Rolling from heuristic_engine.py | < 70% |

### Latency Metrics

| Metric | Target | Alert Threshold |
|--------|--------|-----------------|
| Preprocessing P95 | < 200ms | > 500ms |
| VLM inference P95 | < 30s (quantized) | > 60s |
| Total pipeline P95 | < 35s | > 90s |

### Production KPI Metrics

| Metric | Description | Alert Threshold |
|--------|-------------|-----------------|
| Defect rate (30-min rolling) | DEFECT / total inspections | > 2x baseline |
| UNCERTAIN rate | UNCERTAIN / total | > 30% (model unreliable) |
| STOP LINE events | Count per shift | > 2 per hour |
| CV override rate | CV_ANOMALY_OVERRIDE flags / total | > 20% (LLaVA degraded) |

---

## Current Monitoring (v1.0)

Only manual:
- `python evaluate.py` — run manually, produces `logs/eval_report_<timestamp>.json`
- Streamlit session stats in sidebar (total, DEFECT count, avg latency) — reset on restart
- CSV export from History tab — no trend analysis

---

## Target Monitoring Architecture (v2.0)

### Log Files

All runtime events write to structured JSONL logs in `logs/`:

```
logs/
├── inspection_log.jsonl     # One record per inspection (verdict, latency, scores)
├── risk_log.jsonl           # One record per DEFECT or UNCERTAIN (risk score, tier)
├── feedback_log.jsonl       # One record per operator correction
├── parse_error_log.jsonl    # One record per JSON parse failure
└── eval_report_<ts>.json    # Evaluation suite output (existing)
```

**inspection_log.jsonl record:**
```json
{"timestamp": "2026-07-21T18:42:49",
 "filename": "pcb_007.jpg",
 "final_verdict": "DEFECT",
 "severity": "MAJOR",
 "jenis_cacat": "cold_joint",
 "vlm_prob": 1.0,
 "calibrated_confidence": 0.73,
 "cv_score": 0.031,
 "risk_score": 0.44,
 "risk_tier": "MEDIUM RISK",
 "latency_ms": 22400,
 "parse_success": true,
 "cv_override": false,
 "model": "llava:7b-q4_0"}
```

### Monitoring Dashboard (Streamlit page 2)

Add a fifth tab "Monitoring" to app.py that reads from the JSONL logs:

```
Tab: Monitoring
  ├── Rolling defect rate chart (last 2 hours, 5-min bins)
  ├── Risk score trend (time series)
  ├── Latency P50/P95 (last 100 inferences)
  ├── Model health badges:
  │     [JSON Parse: ✅ 0.0%]  [CV Override Rate: ⚠️ 12%]  [UNCERTAIN Rate: ✅ 8%]
  ├── Active alerts panel (red banners for threshold breaches)
  └── Last 20 inspections table (live, refreshes every 30s)
```

### Alert Rules

```python
ALERT_RULES = [
    {
        "name": "High defect rate",
        "condition": lambda stats: stats["defect_rate_30min"] > 2 * stats["baseline_defect_rate"],
        "action": "Send alert to Line Supervisor",
        "severity": "HIGH",
    },
    {
        "name": "VLM latency degraded",
        "condition": lambda stats: stats["p95_latency_ms"] > 60000,
        "action": "Check Ollama process, GPU temperature, VRAM usage",
        "severity": "MEDIUM",
    },
    {
        "name": "High CV override rate",
        "condition": lambda stats: stats["cv_override_rate"] > 0.20,
        "action": "LLaVA may be ignoring texture defects — check model version",
        "severity": "HIGH",
    },
    {
        "name": "High UNCERTAIN rate",
        "condition": lambda stats: stats["uncertain_rate"] > 0.30,
        "action": "Manual inspection queue overloaded — review confidence thresholds",
        "severity": "MEDIUM",
    },
    {
        "name": "Parse failure spike",
        "condition": lambda stats: stats["parse_failure_rate"] > 0.05,
        "action": "VLM outputting malformed JSON — check prompt and model",
        "severity": "HIGH",
    },
]
```

---

## Drift Detection (Month 10)

Camera lighting, lens cleaning intervals, or component color batches can shift the image distribution over time. Detect this by:

1. Build a baseline distribution from `data/eval_set/` good images: compute mean and std of pixel intensities per channel
2. For each new inspection, compute the image's channel statistics
3. If pixel_mean or pixel_std shifts > 2 sigma from baseline for 10+ consecutive images, set DRIFT_DETECTED flag
4. Log to inspection_log.jsonl, show warning in dashboard, trigger Rule 10 (see ai_rules.md)

```python
# Baseline stored in: modules/image_baseline.pkl
# Updated monthly by: scripts/update_image_baseline.py
```

---

## Implementation Roadmap

| Phase | Milestone | Effort |
|-------|-----------|--------|
| Month 1 | Write inspection_log.jsonl from existing pipeline | 1 day |
| Month 2 | Add Monitoring tab to Streamlit with rolling defect rate chart | 3 days |
| Month 4 | Active alert rules engine + alert panel in dashboard | 1 week |
| Month 7 | Risk trend chart + CV override rate badge | 2 days |
| Month 10 | Drift detection from image distribution baseline | 1 week |

---

## Log Retention Policy

| Log | Retention | Archive |
|-----|-----------|---------|
| inspection_log.jsonl | 90 days | Compress and move to logs/archive/ |
| risk_log.jsonl | 90 days | Archive same as above |
| feedback_log.jsonl | 365 days | Never delete — used for model training |
| parse_error_log.jsonl | 30 days | Delete after 30 days |
| eval_report_*.json | Indefinite | Manual review and cleanup |
---
