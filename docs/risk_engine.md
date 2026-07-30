# Risk Engine

## Purpose

The Risk Engine upgrades the current binary stop/escalate flags in `heuristic_engine.py` into a structured, quantified risk score that maps each inspection result to a production impact level. This enables line supervisors to triage multiple simultaneous defect alerts by priority rather than treating all DEFECT verdicts equally.

---

## Problem with Current State

The current `heuristic_engine.py` only produces:
- A binary `stop_line_recommended` flag (True/False)
- A binary `escalate_to_engineer` flag (True/False)
- A flat `fpy_impact_pct` estimate (CRITICAL=2.0%, MAJOR=0.8%, MINOR=0.2%)

This means a cosmetic scratch and a solder bridge both trigger `escalate_to_engineer=True` with different fpy_impact values but no unified risk score. There is no way to prioritize across multiple concurrent defects or track risk trends over time.

---

## Design: Risk Score Calculation

### Risk Score Formula

```
risk_score = severity_weight * calibrated_confidence * batch_amplifier * cv_boost

severity_weight:
  CRITICAL = 1.0
  MAJOR    = 0.6
  MINOR    = 0.2
  UNCERTAIN = 0.4  (unknown risk, conservatively high)

batch_amplifier:
  = 1.0 + (defect_rate_last_30min - baseline_defect_rate) / baseline_defect_rate
  clamped to [1.0, 3.0]
  Requires defect_rate tracker (see monitoring.md)

cv_boost:
  = 1.0 + min(cv_score * 2.0, 0.5)
  CV anomaly score boosts risk when CV and VLM agree on defect
```

### Risk Tiers

| Risk Score | Tier | Action |
|-----------|------|--------|
| >= 0.80 | CRITICAL RISK | Stop line immediately, page supervisor |
| 0.60 – 0.79 | HIGH RISK | Halt batch, 100% manual inspection |
| 0.40 – 0.59 | MEDIUM RISK | Flag for audit, increase sampling to 50% |
| 0.20 – 0.39 | LOW RISK | Log and monitor, normal sampling continues |
| < 0.20 | NEGLIGIBLE | No action required |

---

## Batch Risk Aggregation

For a batch of N inspections, the batch risk score is:

```
batch_risk = max(individual_risk_scores) * 0.6
           + mean(individual_risk_scores) * 0.4
```

This weights worst-case heavily but considers overall batch health. A single CRITICAL defect in an otherwise clean batch still scores >= 0.60.

---

## Integration Points

| File | Change |
|------|--------|
| modules/risk_engine.py | New module — RiskEngine class, score(), batch_score() |
| modules/heuristic_engine.py | evaluate() calls RiskEngine.score(), adds risk_score to KPIReport |
| app.py | render_kpi_metrics() adds risk tier badge with color |
| modules/image_ingestion.py | Watchdog aggregates batch_risk per folder scan cycle |

### KPIReport additions

```python
@dataclass
class KPIReport:
    # ... existing fields ...
    risk_score:   float = 0.0
    risk_tier:    str   = "NEGLIGIBLE"
    batch_risk:   float = 0.0   # populated by image_ingestion.py batch mode
```

---

## Risk Trend Tracking

The Risk Engine writes to `logs/risk_log.jsonl` — one line per inspection:

```json
{"timestamp": "2026-07-21T18:42:49", "filename": "img001.jpg",
 "risk_score": 0.82, "risk_tier": "CRITICAL RISK",
 "severity": "CRITICAL", "jenis_cacat": "solder_bridge",
 "cv_score": 0.089, "calibrated_confidence": 0.91}
```

The monitoring.md dashboard reads this log to compute:
- Rolling 30-minute defect rate
- Risk trend chart (time series of risk_score)
- Alert when batch_risk exceeds threshold 3 times in 1 hour

---

## Implementation Roadmap

| Phase | Milestone | Effort |
|-------|-----------|--------|
| Phase 1 (Month 1) | Basic risk_score without batch_amplifier, write risk_log.jsonl | 2 days |
| Phase 2 (Month 4) | batch_amplifier using rolling 30-min window from log | 1 week |
| Phase 3 (Month 7) | Risk trend API endpoint for MES/ERP integration | 1 week |
| Phase 4 (Month 10) | Predictive risk: forecast risk spike from trend slope | 2 weeks |

---

## Acceptance Criteria

- risk_score correlates with manual QC rework rate (Pearson r >= 0.6 on 500 samples)
- CRITICAL RISK tier has precision >= 0.90 (few false alarms)
- NEGLIGIBLE tier has recall >= 0.95 for actual PASS units (few missed defects)
- risk_log.jsonl rotates daily, max 7 days retained
