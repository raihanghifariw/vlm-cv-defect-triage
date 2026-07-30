---
# AI Rules

## Purpose

This document defines the explicit decision rules, constraints, and safety boundaries that govern the AI system. These rules are not aspirational — they describe what is actually implemented in `heuristic_engine.py` today, plus the planned rule extensions for v2.0.

---

## Core Safety Principle

> **The system must never allow a defective unit to proceed to the next station without a human decision.**

This means:
- UNCERTAIN is always safer than PASS when confidence is low
- False positives (flagging a good unit as UNCERTAIN) are acceptable
- False negatives (passing a defective unit) are not acceptable

All rules are designed to err on the side of caution. When in doubt, output UNCERTAIN.

---

## Currently Implemented Rules (heuristic_engine.py)

### Rule 0 — CV Anomaly Override

```
Condition: VLM.status_cacat == "PASS" AND cv_anomaly.score >= 0.04
Action:    final_verdict = "UNCERTAIN"
           kpi_flags += ["CV_ANOMALY_OVERRIDE_<score>", "MANUAL_INSPECTION_REQUIRED"]
           escalate_to_engineer = True
Rationale: LLaVA-7B is unreliable on texture defects. CV signal is independent
           and has no false-negative bias for these defect types.
```

### Rule 1a — DEFECT Verdict Thresholds

```
Condition: VLM.status_cacat == "DEFECT"
  If probabilitas >= 0.70  → final_verdict = "DEFECT"
  If probabilitas >= 0.50  → final_verdict = "DEFECT" + LOW_DEFECT_CONFIDENCE flag
  If probabilitas <  0.50  → final_verdict = "UNCERTAIN" (insufficient evidence)
```

### Rule 1b — PASS Verdict Thresholds

```
Condition: VLM.status_cacat == "PASS"
  If probabilitas >= 0.75  → final_verdict = "PASS"
  If probabilitas <  0.75  → final_verdict = "UNCERTAIN" + LOW_PASS_CONFIDENCE flag
```

### Rule 1c — Unknown Status

```
Condition: VLM.status_cacat not in {"PASS", "DEFECT"} OR parse_success == False
Action:    final_verdict = "UNCERTAIN" + UNKNOWN_VLM_STATUS flag
Rationale: A failed or ambiguous VLM response must never auto-pass a unit.
```

### Rule 2 — Severity Mapping

```
Lookup: DEFECT_SEVERITY_MAP (31 entries, case-insensitive partial match on jenis_cacat)
Fallback when jenis_cacat not in map:
  If probabilitas >= 0.85  → CRITICAL
  If probabilitas >= 0.70  → MAJOR
  Else                     → MINOR
  Flag: SEVERITY_INFERRED_FROM_PROB

Safety cap: If probabilitas < 0.70 AND severity == "CRITICAL" → downgrade to MAJOR
  Flag: SEVERITY_DOWNGRADED_LOW_PROB
  Rationale: Low-confidence CRITICAL should not stop the line.
```

### Rule 3 — Confidence Level

```
For DEFECT/UNKNOWN:
  probabilitas >= 0.80  → HIGH
  probabilitas >= 0.60  → MEDIUM
  else                  → LOW

For PASS:
  probabilitas >= 0.85  → HIGH
  probabilitas >= 0.70  → MEDIUM
  else                  → LOW
```

### Rule 4 — FPY Impact Estimate

```
FPY decrease = severity_base * probabilitas
  CRITICAL: base = 2.0%
  MAJOR:    base = 0.8%
  MINOR:    base = 0.2%
  UNKNOWN:  base = 0.5%
```

### Rule 5 — Escalation Flags

```
CRITICAL severity     → stop_line_recommended = True, escalate_to_engineer = True
MAJOR severity        → escalate_to_engineer = True
UNCERTAIN verdict     → escalate_to_engineer = True (always)
```

### Rule 6 — Keyword Compliance

```
Condition: rekomendasi_tindakan + alasan_teknis must contain >= 2 manufacturing terms
           from MANUFACTURING_KEYWORDS dict (140+ terms)
If not met: kpi_flags += ["KEYWORD_COMPLIANCE_FAIL"]
Note: This is a quality gate on VLM reasoning, not a verdict gate.
      A failing verdict is still output; the flag is logged.
```

### Rule 7 — Action Plan Generation

```
CRITICAL: ["STOP LINE IMMEDIATELY", "Quarantine batch", VLM action, "Fill Defect Report"]
MAJOR:    ["Remove from line", VLM action, "Update MES counter", "100% sampling for 30min"]
MINOR:    ["Log defect", VLM action, "Monitor — escalate if 3+ occurrences"]
UNCERTAIN:["Do not pass to next station", "Manual inspection", "Re-capture if lighting poor"]
PASS:     ["Unit passed — proceed to next station"]
```

---

## Planned Rules for v2.0

### Rule 8 — Calibrated Confidence Gate (Month 4)

```
Condition: confidence_engine.calibrated_confidence < 0.40
Action:    final_verdict = "UNCERTAIN"
           kpi_flags += ["CONFIDENCE_UNRELIABLE"]
           Trigger image re-capture request
Rationale: Uncalibrated results should never produce a binding verdict.
```

### Rule 9 — Risk-Based Stop Line (Month 4)

```
Condition: risk_engine.batch_risk >= 0.80
           AND defect_count_last_30min >= 3
Action:    stop_line_recommended = True
           kpi_flags += ["BATCH_RISK_THRESHOLD_EXCEEDED"]
Rationale: A cluster of defects indicates a process problem, not a single-unit issue.
```

### Rule 10 — Drift Detection Override (Month 10)

```
Condition: monitoring detects image distribution drift
           (pixel mean/std shifts > 2 sigma from training baseline)
Action:    All verdicts downgraded by one tier (PASS→UNCERTAIN, DEFECT→flag for review)
           kpi_flags += ["DRIFT_DETECTED_VERDICTS_UNRELIABLE"]
Rationale: Model trained on different lighting/camera will produce unreliable verdicts.
```

---

## Rule Execution Order

Rules execute in this exact order. A rule that changes final_verdict causes early return for Rule 0:

```
Rule 0 → Rule 1 → Rule 2 → Rule 3 → Rule 4 → Rule 5 → Rule 6 → Rule 7
  ↑
  Rule 0 returns early if CV override fires
```

In v2.0: Rule 8 inserts after Rule 3, Rule 9 inserts after Rule 5.

---

## What the AI Must NOT Do

- Must not produce PASS when VLM returned UNKNOWN status
- Must not produce PASS when parse_success is False
- Must not downgrade UNCERTAIN to PASS for any probability value
- Must not stop the line based on MINOR defects alone (Rule 5)
- Must not suppress kpi_flags for any reason
- Must not modify the raw VLM response before logging it
---
