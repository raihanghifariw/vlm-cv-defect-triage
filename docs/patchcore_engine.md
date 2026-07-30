# PatchCore Engine

**Horizon:** Month 3–6
**Priority:** HIGH — directly replaces the weakest part of the current system
**Impact:** Fixes false negatives on texture defects (MVTec grid broken wire, metal contamination) that LLaVA-7B and the current local variance detector both miss

---

## Problem with Current State

`modules/cv_anomaly.py` uses local variance with a global threshold (`ANOMALY_SCORE_THRESHOLD = 0.04`). It has no reference for what "normal" looks like. On a metallic grid image:

- Background variance is ~0 on a uniform grid
- The threshold fires only when > 4% of pixels are anomalous
- A single bent wire covering 1% of the image scores 0.009 — below threshold
- Result: the CV detector misses the defect and LLaVA returns PASS → false negative

PatchCore solves this by learning a memory bank of normal patch embeddings from "good" images. Any new image is compared against this memory bank. Anomaly score = distance from nearest normal patch. No labels needed, no threshold tuning per category needed initially.

---

## Design

### Architecture

```
Training (offline, run once per category):
  data/MANUFACTURING_DEFECTS/<category>/good/*.jpg
        │
        ▼
  PatchCoreTrainer
    - ResNet-18 feature extractor (pretrained ImageNet, frozen)
    - Extract patch embeddings at layers layer2 + layer3
    - Subsample with coreset greedy algorithm (10% of patches)
    - Save memory bank to data/models/patchcore_<category>.pkl
        │
        ▼
  data/models/patchcore_PCB_Solder.pkl
  data/models/patchcore_Display_Glass.pkl
  data/models/patchcore_Mechanical_Housing.pkl

Inference (per image):
  preprocessed image (640x640)
        │
        ▼
  PatchCoreScorer.score(img, category)
    - Extract patch embeddings (same backbone, same layers)
    - For each patch: compute distance to nearest memory bank entry
    - Anomaly map: 2D grid of per-patch distances
    - Global anomaly score: max pooling over anomaly map
    - Threshold: anomaly_score > category_threshold → is_anomalous
        │
        ▼
  {anomaly_score, is_anomalous, anomaly_map, heatmap_overlay}
```

---

## New Files

```
modules/patchcore_engine.py      # Training + scoring
scripts/train_patchcore.py       # CLI to build memory banks
data/models/                     # Storage for .pkl memory banks
```

### modules/patchcore_engine.py — Key Classes

```python
class PatchCoreTrainer:
    BACKBONE      = "resnet18"
    LAYERS        = ["layer2", "layer3"]
    PATCH_SIZE    = 3
    CORESET_RATIO = 0.10
    IMG_SIZE      = (224, 224)

    def fit(self, good_images_dir: Path, save_path: Path) -> dict:
        """Load good images, extract embeddings, apply coreset, save .pkl."""

class PatchCoreScorer:
    def __init__(self, memory_bank_path: Path):
        """Load memory bank from .pkl."""

    def score(self, img: np.ndarray) -> dict:
        """Returns: anomaly_score, is_anomalous, anomaly_map, heatmap_bgr, threshold."""

    def set_threshold(self, threshold: float):
        """Override threshold from eval data."""
```

### scripts/train_patchcore.py — CLI

```powershell
python scripts/train_patchcore.py --all
python scripts/train_patchcore.py --category PCB_Solder
python scripts/train_patchcore.py --eval --category PCB_Solder --gt data/ground_truth/eval_labels.json
```

---

## Integration with Existing Pipeline

### Replace cv_anomaly in run_full_analysis() (app.py)

```python
try:
    from patchcore_engine import PatchCoreScorer, detect_category
    category = detect_category(filename, vlm_result)
    scorer   = PatchCoreScorer.load(category)
    cv_result = scorer.score(prep["processed"])
except (FileNotFoundError, RuntimeError):
    cv_result = cv_anomaly.score_image(prep["processed"])
```

### Coexistence with cv_anomaly.py

| Month | cv_anomaly.py | PatchCore |
|-------|--------------|-----------|
| 1–2 | Primary detector | Not available |
| 3–5 | Fallback when no model | Primary for trained categories |
| 6+ | Disabled for trained categories | Primary for all |

---

## Dependency Requirements

```
# Add to requirements.txt:
torch>=2.0.0
torchvision>=0.15.0
scikit-learn>=1.3.0
```

No GPU required for inference — ResNet-18 runs ~200ms on CPU.
Training ~5 minutes per category for 50 images on CPU.

---

## Training Data Requirements

| Category | Min good images | Expected F1 |
|----------|----------------|-------------|
| PCB_Solder | 30 | 0.80 |
| Display_Glass | 40 | 0.75 |
| Mechanical_Housing | 25 | 0.78 |

Images in `data/MANUFACTURING_DEFECTS/<category>/good/` are used directly.

---

## Acceptance Criteria

- PatchCore recall on MVTec grid broken wire >= 0.85 (vs current cv_anomaly ~0.30)
- PatchCore recall on MVTec grid metal contamination >= 0.80
- False positive rate on PASS images < 0.10 per category
- Training time < 10 minutes on CPU per category
- Inference time < 300ms on CPU
- Memory bank file < 50MB per category
- Fallback to cv_anomaly.py when model not found — no crash

---

## Implementation Roadmap

| Phase | Milestone | Effort |
|-------|-----------|--------|
| Month 3 | PatchCoreTrainer + PatchCoreScorer + unit tests | 1 week |
| Month 4 | train_patchcore.py CLI + threshold calibration | 3 days |
| Month 5 | Integrate into run_full_analysis() with fallback | 2 days |
| Month 5 | Replace cv_anomaly overlay with PatchCore heatmap | 1 day |
| Month 6 | Full MVTec evaluation, per-category threshold tuning | 1 week |
| Month 7 | EfficientAD as optional faster backbone | 2 weeks |
