# Template Matching Engine

**Horizon:** Month 3–5
**Priority:** MEDIUM-HIGH — no GPU, no training data beyond existing good images
**Impact:** Category-aware structural anomaly baseline, complementary to PatchCore

---

## Purpose

For components with a stable reference appearance (screws, connectors, PCB layouts), compute SSIM between the input image and a pre-built median template from good images. A low SSIM score means the component looks structurally different from normal — independent of LLaVA.

PatchCore is better for texture anomalies (grid, fabric). SSIM template matching is better for structural anomalies (missing component, misalignment, wrong position).

---

## Problem with Current State

`cv_anomaly.score_image()` uses local variance without any reference to what the component normally looks like. A PCB with fine detail has higher normal variance than a smooth glass panel, yet both are evaluated against the same 4% threshold.

---

## Design

### Template Building (offline)

```
data/MANUFACTURING_DEFECTS/<category>/good/*.jpg
        │
        ▼
  TemplateBuilder.build(good_dir, save_path)
    1. Load all good images, resize to (256, 256)
    2. Convert to grayscale
    3. Compute pixel-wise median → template (256, 256)
    4. Save to data/templates/<category>_template.npy
    5. Save metadata: n_images, mean_ssim, std_ssim
```

### SSIM Scoring (per image)

```python
from skimage.metrics import structural_similarity as ssim

def score_template(img_bgr, category) -> dict:
    template = load_template(category)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (256, 256))
    score, diff_map = ssim(template, gray, full=True, data_range=255)
    anomaly_map = 1.0 - diff_map
    return {
        "ssim_score":   round(float(score), 4),
        "is_anomalous": score < SSIM_THRESHOLD,
        "anomaly_map":  anomaly_map,
        "diff_overlay": make_heatmap(anomaly_map, img_bgr),
    }
```

### Category-Specific Thresholds

```python
SSIM_THRESHOLDS = {
    "PCB_Solder":          0.72,
    "Display_Glass":       0.80,
    "Mechanical_Housing":  0.70,
    "default":             0.75,
}
```

---

## New Files

```
modules/template_matching.py      # TemplateBuilder + score_template()
scripts/build_templates.py        # CLI to build all category templates
data/templates/                   # .npy template files + _meta.json
```

### scripts/build_templates.py

```powershell
python scripts/build_templates.py --all
python scripts/build_templates.py --category PCB_Solder
python scripts/build_templates.py --stats
```

---

## Integration with app.py

```python
# run_full_analysis() — Month 5
try:
    from template_matching import score_template, detect_category
    category    = detect_category(filename, vlm_result)
    tmpl_result = score_template(prep["processed"], category)
    prep["template_match"] = tmpl_result
    combined_score = max(cv_result["anomaly_score"], 1.0 - tmpl_result["ssim_score"])
except FileNotFoundError:
    tmpl_result    = None
    combined_score = cv_result["anomaly_score"]
```

### Rule 0 Update (heuristic_engine.py — Month 5)

```python
# Use fused cv + template score for override decision
COMBINED_THRESHOLD = 0.04
if status == "PASS" and combined_anomaly_score >= COMBINED_THRESHOLD:
    → UNCERTAIN
```

---

## Auto-Rebuild on Feedback

When new PASS images are confirmed via Feedback UI, `scripts/update_ground_truth.py` triggers template rebuild if 5+ new good images are available.

---

## Dependency Requirements

```
scikit-image>=0.21.0
```

No GPU. Pure NumPy + OpenCV + scikit-image. Inference < 50ms per image.

---

## Acceptance Criteria

- Template builds in < 30 seconds for 50 images on CPU
- SSIM correctly flags 80% of structural anomalies (missing component, misalignment)
- False positive rate on PASS units < 15%
- Template files < 500KB per category
- Graceful fallback to cv_anomaly when template not found

---

## Implementation Roadmap

| Phase | Milestone | Effort |
|-------|-----------|--------|
| Month 3 | TemplateBuilder + score_template() + unit tests | 2 days |
| Month 4 | Integrate as optional third signal in app.py | 1 day |
| Month 4 | Per-category threshold from eval set | 2 days |
| Month 5 | UI: diff overlay column in render_image_row() | 1 day |
| Month 5 | Auto-rebuild on feedback confirmation | 2 days |
| Month 6 | Evaluate vs PatchCore — keep complementary or deprecate | 1 week |
