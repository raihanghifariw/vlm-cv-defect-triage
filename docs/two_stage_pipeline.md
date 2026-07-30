# Two-Stage Detection Pipeline

**Horizon:** Month 6–9
**Priority:** HIGH — resolves AOI crop imprecision and VLM focus problem simultaneously
**Impact:** Eliminates false negatives caused by LLaVA analyzing the wrong region of the image

---

## Problem with Current State

The current pipeline is: preprocess → VLM (full image) → heuristic.

Two problems with this:

1. **AOI crop is imprecise** — `auto_crop_aoi()` uses Otsu thresholding which fails on complex PCB layouts with many small components. The VLM often receives a crop that excludes the actual defect.

2. **VLM has no spatial guidance** — LLaVA sees the full 640x640 image and must locate the defect on its own. LLaVA-7B is not trained for localization and almost always analyzes the wrong region, describing background texture instead of the defect.

---

## Design: Three-Stage Pipeline

```
Stage 1: Detector (YOLO-nano or EfficientDet-Lite)
  Input:  640x640 preprocessed image
  Output: list of bounding boxes with class + confidence
          [{"class": "defect_candidate", "bbox": [x,y,w,h], "conf": 0.82}, ...]
  Runs:   locally, CPU, ~50ms per image

Stage 2: VLM (LLaVA)
  Input:  crop of the highest-confidence defect_candidate bbox
          + prompt context: "This is a crop from a PCB. The region marked was
            identified as a potential defect. Describe what you see."
  Output: VLMResult (same JSON schema as current)
  Runs:   Ollama, GPU/CPU, same latency as current

Stage 3: Heuristic + CV second opinion (unchanged)
  Input:  VLMResult + cv_score from Stage 1 anomaly map
  Output: KPIReport
```

---

## Stage 1: YOLO-nano Detector

### Two Deployment Paths

**Path A (Month 6) — Zero-shot with Grounding DINO:**
Use Grounding DINO with text prompt "manufacturing defect, scratch, contamination, crack" for zero-shot detection. No training required.

```python
from groundingdino.util.inference import load_model, predict
boxes, logits, _ = predict(
    model=gdino_model,
    image=image_tensor,
    caption="manufacturing defect scratch contamination crack gap solder bridge",
    box_threshold=0.25,
    text_threshold=0.25,
)
```

**Path B (Month 8) — Fine-tuned YOLO-nano:**
Fine-tune YOLO-nano on the augmented dataset with bounding box annotations.

```powershell
# Train YOLO-nano on annotated defect dataset
yolo detect train data=data/yolo_dataset.yaml model=yolov8n.pt epochs=50 imgsz=640
```

For Path B, bounding box annotations are generated from:
- `augmented_ground_truth.json` scratch endpoints → bbox coordinates
- `augmented_ground_truth.json` contamination center+radius → circular bbox
- PatchCore anomaly maps → weak supervision bbox generation (Month 6)

### Stage 1 Output Schema

```python
@dataclass
class DetectionResult:
    boxes:      list[dict]   # [{"bbox": [x,y,w,h], "conf": float, "class": str}]
    best_crop:  np.ndarray   # BGR image crop of highest-confidence box
    best_bbox:  tuple        # (x, y, w, h) of best_crop
    det_score:  float        # max confidence across all boxes
    has_det:    bool         # any box found above threshold
```

---

## Stage 2: VLM with Spatial Context

When Stage 1 finds a defect candidate, Stage 2 sends a **crop + context prompt** instead of the full image:

```python
# vlm_engine.py — new function analyze_crop_with_context()
def analyze_crop_with_context(
    b64_crop: str,
    bbox: tuple,
    component_type: str,
    model: str = DEFAULT_MODEL,
) -> VLMResult:
    x, y, w, h = bbox
    context = (
        f"This is a {w}x{h}px crop from a {component_type} component image "
        f"(position: x={x}, y={y}). "
        "A detection model identified this region as a potential defect candidate. "
        "Focus your analysis on this specific region."
    )
    return analyze_image(b64_crop, extra_prompt=context, model=model)
```

When Stage 1 finds **no defect candidate** (all confidences below threshold), Stage 2 falls back to the full image (current behavior).

---

## Updated run_full_analysis() Flow

```python
def run_full_analysis(image_bytes, config):
    # Stage 0: Preprocess (unchanged)
    prep    = run_pipeline(image_bytes, config=prep_config)
    b64_full = encode_to_base64(prep["processed"])

    # Stage 1: Detector
    det_result = run_detector(prep["processed"], config)
    prep["detection"] = det_result

    # Stage 2: VLM — crop if detector found something, else full image
    if det_result.has_det and det_result.det_score >= config.get("det_threshold", 0.30):
        b64_input   = encode_to_base64(det_result.best_crop)
        vlm_result  = analyze_crop_with_context(
            b64_input, det_result.best_bbox,
            component_type=config.get("component_type", "component"),
            model=config["model"],
        )
    else:
        vlm_result = analyze_image(b64_full, model=config["model"])

    # Stage 3: Heuristic (unchanged)
    cv_result  = cv_anomaly.score_image(prep["processed"])
    kpi_report = evaluate(vlm_result, cv_score=cv_result["anomaly_score"])

    return prep, vlm_result, kpi_report
```

---

## New Files

```
modules/detector_engine.py         # Stage 1 wrapper (Grounding DINO / YOLO)
scripts/train_yolo.py              # YOLO-nano fine-tuning pipeline
scripts/generate_yolo_dataset.py   # Convert augmented_ground_truth.json → YOLO format
data/yolo_dataset.yaml             # YOLO dataset config
models/yolo_defect.pt              # Fine-tuned YOLO checkpoint (Month 8)
```

---

## UI Changes in app.py

### render_image_row() — Add Detection Overlay

Show detected bounding boxes drawn on the preprocessed image:

```python
# If Stage 1 found detections, draw boxes on preprocessed image
if prep.get("detection") and prep["detection"].has_det:
    disp = prep["processed"].copy()
    for box in prep["detection"].boxes:
        x, y, w, h = [int(v) for v in box["bbox"]]
        cv2.rectangle(disp, (x,y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(disp, f"{box['conf']:.2f}", (x, y-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
    st.image(bgr_to_rgb(disp), caption="Stage 1: Detection Candidates")
```

---

## Dependency Requirements

**Path A (Grounding DINO — Month 6):**
```
groundingdino-py>=0.3.0
```
~500MB model download, CPU inference ~2s per image.

**Path B (YOLO-nano — Month 8):**
```
ultralytics>=8.0.0
```
~6MB model, CPU inference ~50ms per image.

---

## Fallback Behavior

The two-stage pipeline is **opt-in** via a sidebar toggle `Enable Stage 1 Detector`. When disabled, the pipeline reverts to the current single-stage flow. This ensures the system remains usable while Stage 1 models are being trained.

---

## Acceptance Criteria

- Stage 1 (Grounding DINO) localization recall >= 0.70 on eval set (bbox IoU > 0.50)
- Two-stage pipeline reduces VLM false negatives by >= 20% vs single-stage
- Stage 1 inference adds < 3 seconds to total pipeline
- Fallback to single-stage when no detection — no verdict degradation
- Bounding box overlay visible in app.py preprocessed column

---

## Implementation Roadmap

| Phase | Milestone | Effort |
|-------|-----------|--------|
| Month 6 | Grounding DINO integration + crop + context prompt | 1 week |
| Month 6 | Sidebar toggle + detection overlay in UI | 2 days |
| Month 7 | Evaluate two-stage vs single-stage on eval set | 3 days |
| Month 7 | generate_yolo_dataset.py — convert GT to YOLO format | 3 days |
| Month 8 | YOLO-nano fine-tuning on augmented dataset | 2 weeks |
| Month 9 | Replace Grounding DINO with fine-tuned YOLO | 1 week |
