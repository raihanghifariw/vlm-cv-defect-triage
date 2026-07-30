---
# Testing

## Overview

This document describes the complete testing strategy for VLM Defect Triage — what is currently tested, what is missing, and what needs to be built for v2.0. Tests are organized into four layers: unit, integration, evaluation, and acceptance.

---

## Currently Implemented Tests

### JSON Compliance Unit Tests (`evaluate.py` — `TestVLMOutputCompliance`)

7 test cases that verify the VLM JSON parser handles all edge cases:

| Test | What it checks |
|------|---------------|
| `test_clean_json_parse` | Well-formed JSON always parses successfully |
| `test_json_inside_prose` | JSON embedded in free text is extractable |
| `test_markdown_code_block` | JSON inside ```json blocks is extractable |
| `test_probability_clamped` | Probability > 1.0 or < 0.0 is clamped to [0,1] |
| `test_status_normalized_uppercase` | "defect" → "DEFECT", case normalization works |
| `test_required_keys_present` | All 6 required JSON keys present in output |
| `test_completely_invalid_text` | Free text with no JSON returns parse_success=False |

Run: `python evaluate.py --mode compliance`

---

## Missing Tests (Gap Analysis)

### Unit Tests Needed

| Module | Missing Tests | Priority |
|--------|--------------|----------|
| preprocessor.py | AOI crop with blank image, AOI crop with 1x1 px image, CLAHE with uniform image | HIGH |
| preprocessor.py | load_image() with corrupt bytes, unsupported format | HIGH |
| cv_anomaly.py | score_image() on uniform gray image (should return score ~0), score_image() on image with obvious bright spot | HIGH |
| cv_anomaly.py | overlay_anomaly_mask() shape and dtype assertions | MEDIUM |
| heuristic_engine.py | All 8 rule paths (Rule 0 through 7), edge cases at exact threshold boundaries | HIGH |
| heuristic_engine.py | DEFECT + prob=0.69 (below 0.70), PASS + prob=0.74 (below 0.75) | HIGH |
| heuristic_engine.py | Parse failure → always UNCERTAIN | HIGH |
| vlm_engine.py | Retry logic: first attempt timeout, second attempt succeeds | MEDIUM |
| vlm_engine.py | All 4 JSON parser layers independently | HIGH |
| vlm_engine.py | Ollama connection refused → returns VLMResult with error | HIGH |

### Integration Tests Needed

| Test | What it checks |
|------|---------------|
| run_full_analysis() end-to-end | Preprocessor → CV → VLM mock → Heuristic chain returns valid types |
| CV override integration | cv_score=0.08 + VLM PASS → final_verdict==UNCERTAIN |
| Heuristic + confidence fusion | calibrated_confidence=0.35 → final_verdict forced UNCERTAIN |
| Feedback write integration | Confirm/Reject UI → feedback_log.jsonl appended correctly |
| SQLite persistence | inspection result written → survives process restart → readable |

---

### New Module Tests Needed (3–9 Month Additions)

| Module | Tests Required | Priority |
|--------|---------------|----------|
| patchcore_engine.py | PatchCoreTrainer.fit() on empty dir raises, on 3 images succeeds; PatchCoreScorer.score() returns required keys; anomaly_score is float >= 0; fallback when pkl missing returns cv_anomaly dict | HIGH |
| template_matching.py | build_template() on 5 images creates .npy; score_template() returns ssim_score in [0,1]; is_anomalous consistent with threshold; FileNotFoundError when no template built | HIGH |
| detector_engine.py | run_detector() returns DetectionResult with has_det bool; best_crop shape matches bbox; fallback when model unavailable returns has_det=False | HIGH |
| db.py | write_inspection() inserts row and returns id; read_recent(5) returns <= 5 rows; archive_old_records() moves old records; query_metrics() returns dict with macro_f1 key | HIGH |
| db.py | DB created on first import; schema has inspections + feedback tables; concurrent writes do not raise (WAL mode) | MEDIUM |

### Integration Tests Needed (3–9 Month Additions)

| Test | What it checks |
|------|---------------|
| PatchCore fallback to cv_anomaly | FileNotFoundError from PatchCoreScorer → cv_anomaly result used, no crash |
| Template + PatchCore fused Rule 0 | Both detectors flag anomaly → UNCERTAIN, only one flags → UNCERTAIN, neither flags → PASS |
| Two-stage pipeline with detection | Detection confidence >= 0.30 → VLM receives crop, not full image |
| Two-stage pipeline no detection | All boxes < 0.30 confidence → VLM receives full image (current behavior) |
| SQLite write + read roundtrip | write_inspection() then read_recent(1) → same record with correct field values |
| Session history restore from DB | Simulate restart: read_recent() populates st.session_state.history correctly |

### Updated Acceptance Tests (add to Layer 3 — Manual Acceptance)

| Test ID | Scenario | Pass Criterion |
|---------|----------|---------------|
| ACC-09 | Run train_patchcore.py --category PCB_Solder with 5 good images | patchcore_PCB_Solder.pkl created, no error |
| ACC-10 | Analyze MVTec grid broken wire after PatchCore trained | PatchCore fires, verdict == UNCERTAIN |
| ACC-11 | Restart Streamlit after 3 analyses | History tab shows 3 rows from DB on reload |
| ACC-12 | Run evaluate.py --mode realmetrics after 10 feedback records | Non-simulated F1 reported |
| ACC-13 | Enable Stage 1 Detector in sidebar, analyze solder bridge image | Green bbox visible on preprocessed image |
| ACC-14 | Analyze image with no PatchCore model (first run) | Falls back to cv_anomaly, no crash |
## Test Implementation Plan

### Layer 1 — Unit Tests (`tests/`)

Create `tests/test_preprocessor.py`:

```python
import numpy as np
import cv2
import pytest
import sys; sys.path.insert(0, "modules")
from preprocessor import load_image, reduce_noise, equalize_lighting, auto_crop_aoi, run_pipeline

def test_load_image_from_bytes():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", img)
    result = load_image(bytes(buf))
    assert result.shape == (100, 100, 3)

def test_aoi_crop_uniform_image():
    img = np.full((640, 640, 3), 128, dtype=np.uint8)
    cropped, bbox = auto_crop_aoi(img)
    assert cropped is not None
    assert cropped.ndim == 3

def test_pipeline_returns_all_keys():
    img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    result = run_pipeline(img)
    for key in ["original", "processed", "edge_map", "bbox_aoi", "shape_in", "shape_out", "processing_ms"]:
        assert key in result
```

Create `tests/test_cv_anomaly.py`:

```python
import numpy as np
import pytest
import sys; sys.path.insert(0, "modules")
from cv_anomaly import score_image, overlay_anomaly_mask, ANOMALY_SCORE_THRESHOLD

def test_uniform_image_low_score():
    img = np.full((640, 640, 3), 128, dtype=np.uint8)
    result = score_image(img)
    assert result["anomaly_score"] < ANOMALY_SCORE_THRESHOLD

def test_image_with_bright_spot_flagged():
    img = np.full((640, 640, 3), 128, dtype=np.uint8)
    img[300:316, 300:316] = 255   # 16x16 bright patch
    result = score_image(img)
    assert result["is_anomalous"] == True

def test_overlay_shape_preserved():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[40:60, 40:60] = 255
    result = overlay_anomaly_mask(img, mask)
    assert result.shape == img.shape
    assert result.dtype == np.uint8
```

Create `tests/test_heuristic_engine.py`:

```python
import sys; sys.path.insert(0, "modules")
from heuristic_engine import evaluate
import pytest

class MockVLM:
    def __init__(self, status, prob, jenis=None, rekomendasi="check temperature solder pcb", alasan="visible defect"):
        self.status_cacat = status
        self.probabilitas = prob
        self.jenis_cacat = jenis
        self.rekomendasi_tindakan = rekomendasi
        self.alasan_teknis = alasan
        self.parse_success = True

def test_rule0_cv_override():
    r = evaluate(MockVLM("PASS", 1.0), cv_score=0.08)
    assert r.final_verdict == "UNCERTAIN"
    assert any("CV_ANOMALY_OVERRIDE" in f for f in r.kpi_flags)

def test_no_override_below_threshold():
    r = evaluate(MockVLM("PASS", 1.0), cv_score=0.02)
    assert r.final_verdict == "PASS"

def test_defect_high_confidence():
    r = evaluate(MockVLM("DEFECT", 0.92, "solder bridge"))
    assert r.final_verdict == "DEFECT"
    assert r.severity == "CRITICAL"
    assert r.stop_line_recommended == True

def test_defect_low_confidence():
    r = evaluate(MockVLM("DEFECT", 0.45))
    assert r.final_verdict == "UNCERTAIN"

def test_pass_below_threshold():
    r = evaluate(MockVLM("PASS", 0.70))
    assert r.final_verdict == "UNCERTAIN"
    assert any("LOW_PASS_CONFIDENCE" in f for f in r.kpi_flags)

def test_parse_failure_always_uncertain():
    mock = MockVLM("UNKNOWN", 0.0)
    mock.parse_success = False
    r = evaluate(mock)
    assert r.final_verdict == "UNCERTAIN"

def test_critical_severity_downgrade_low_prob():
    r = evaluate(MockVLM("DEFECT", 0.65, "solder bridge"))
    assert r.severity == "MAJOR"
    assert any("SEVERITY_DOWNGRADED" in f for f in r.kpi_flags)
```

### Layer 2 — Evaluation Tests

Run on `data/eval_set/` with known ground truth labels. These produce metrics, not pass/fail.

```powershell
python evaluate.py --mode all --gt data/ground_truth/eval_labels.json
```

Target thresholds that must be met before each release:

| Release | Macro F1 | Parse failure rate | Keyword compliance |
|---------|----------|-------------------|--------------------|
| v1.1 | >= 0.65 (CV override active) | < 1% | >= 70% |
| v1.2 | >= 0.70 | < 0.5% | >= 75% |
| v2.0 | >= 0.80 | < 0.5% | >= 80% |

### Layer 3 — Manual Acceptance Tests

Before each release, run these manual tests and record results in `logs/acceptance_<version>.md`:

| Test ID | Scenario | Pass Criterion |
|---------|----------|---------------|
| ACC-01 | Upload MVTec grid broken wire image | CV override fires, verdict == UNCERTAIN |
| ACC-02 | Upload known solder bridge image | verdict == DEFECT, severity == CRITICAL, stop_line == True |
| ACC-03 | Upload clean PCB image | verdict == PASS, no flags |
| ACC-04 | Upload completely black image | Pipeline does not crash, verdict == UNCERTAIN |
| ACC-05 | Upload 20MB TIFF file | Error handled gracefully, no crash |
| ACC-06 | Start app with Ollama not running | Clear error message, no crash |
| ACC-07 | Run 10 consecutive analyses | Session history correct, CSV export works |
| ACC-08 | Confirm/Reject feedback UI | feedback_log.jsonl appended correctly |

---

## Running Tests

```powershell
# Unit tests (requires pytest)
cd "C:\Users\DELL\Downloads\AI Project ME\vlm_defect_triage"
python -m pytest tests/ -v

# JSON compliance suite
python evaluate.py --mode compliance

# All evaluation suites
python evaluate.py --mode all

# Single module smoke test
python -c "import sys; sys.path.insert(0,'modules'); from cv_anomaly import score_image; from heuristic_engine import evaluate; print('imports OK')"
```

---

## CI / Pre-Release Checklist

Before each version release:

- [ ] `pytest tests/` — all unit tests pass
- [ ] `evaluate.py --mode compliance` — 7/7 JSON tests pass
- [ ] `evaluate.py --mode latency` — preprocessing P95 < 200ms
- [ ] Manual acceptance tests ACC-01 through ACC-08 all pass
- [ ] No new DeprecationWarnings in Python output
- [ ] `git log --oneline -10` reviewed — no debug code committed
- [ ] README.md updated with any new features
- [ ] `docs/` updated to reflect any rule or architecture changes
---
