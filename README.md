# VLM Defect Triage

Explainable defect inspection for smartphone assembly lines using a local Vision-Language Model (LLaVA via Ollama) backed by a classical CV anomaly detector. Runs entirely on-premises — no cloud, no API keys.

## Overview

The system receives a component image, runs it through an OpenCV preprocessing pipeline, sends it to LLaVA for a structured JSON verdict, and then passes that verdict through a heuristic rules engine that maps the result to factory KPIs. A second-opinion classical CV layer runs independently of LLaVA and overrides a PASS verdict when it detects anomalous local variance — catching texture defects (bent wires, metal contamination, broken grid patterns) that LLaVA-7B reliably misses.

## Architecture

```
Input Image (upload / watchdog_inbox)
        │
        ▼
┌─────────────────────────────┐
│  Preprocessor (OpenCV)      │
│  - Gaussian Blur            │
│  - CLAHE (LAB L-channel)    │
│  - AOI Crop (Otsu / grid)   │
│  - Letterbox resize 640px   │
│  - Canny edge map           │
└────────────┬────────────────┘
             │                 ┌──────────────────────────────┐
             ├────────────────►│  CV Anomaly Detector         │
             │                 │  - Local variance map (16px) │
             │                 │  - Background estimation     │
             │                 │  - Anomaly score [0,1]       │
             │                 └──────────────┬───────────────┘
             ▼                                │ cv_score
┌─────────────────────────────┐               │
│  VLM Engine (Ollama/LLaVA)  │               │
│  - base64 encode            │               │
│  - Adaptive resize (448px   │               │
│    for images >= 512px)     │               │
│  - 4-layer JSON parser      │               │
│  - Retry (2x, 3s delay)     │               │
└────────────┬────────────────┘               │
             │ VLMResult                       │
             ▼                                 ▼
┌────────────────────────────────────────────────┐
│  Heuristic Rules Engine                        │
│  Rule 0: CV override  — if VLM=PASS and        │
│          cv_score >= 0.04 → UNCERTAIN          │
│  Rule 1: Verdict  — DEFECT / UNCERTAIN / PASS  │
│  Rule 2: Severity — CRITICAL / MAJOR / MINOR   │
│  Rule 3: Confidence level                      │
│  Rule 4: FPY impact estimate                   │
│  Rule 5: Escalation flags                      │
│  Rule 6: Keyword compliance (>= 2 terms)       │
│  Rule 7: Action plan                           │
└────────────────────────────────────────────────┘
             │ KPIReport
             ▼
┌─────────────────────────────┐
│  Streamlit Dashboard        │
│  - Verdict card             │
│  - CV anomaly overlay       │
│  - KPI metrics              │
│  - Action plan              │
│  - Session history + CSV    │
└─────────────────────────────┘
```

## Project Structure

```
vlm_defect_triage/
├── app.py                    # Streamlit dashboard (4 tabs)
├── evaluate.py               # Evaluation suite: F1, latency, JSON, keywords
├── dataset_downloader.py     # Download public defect datasets
├── dataset_manager.py        # Ground truth management
├── requirements.txt
├── modules/
│   ├── preprocessor.py       # OpenCV pipeline + grid detection
│   ├── vlm_engine.py         # Ollama client, prompt, 4-layer JSON parser
│   ├── heuristic_engine.py   # Rules engine, KPI mapping, action plans
│   ├── cv_anomaly.py         # Classical CV second-opinion detector
│   ├── data_augmentation.py  # Synthetic defect dataset generator
│   └── image_ingestion.py    # Watchdog folder monitor + REST ingestion
├── data/
│   ├── raw/                  # Source images (add manually or via downloader)
│   ├── augmented/            # Augmented output (auto-generated)
│   ├── eval_set/             # Images used for evaluation runs
│   ├── MANUFACTURING_DEFECTS/
│   │   ├── 1_PCB_Solder/
│   │   │   ├── solder_bridge/
│   │   │   ├── cold_solder_joint/
│   │   │   ├── missing_misaligned/
│   │   │   └── good/
│   │   ├── 2_Display_Glass/
│   │   │   ├── dust_bubble/
│   │   │   ├── edge_crack/
│   │   │   ├── surface_scratch/
│   │   │   └── good/
│   │   └── 3_Mechanical_Housing/
│   │       ├── gap_seam_defect/
│   │       ├── missing_screw/
│   │       ├── misaligned_connector/
│   │       └── good/
│   └── ground_truth/
│       ├── eval_labels.json              # Labels for evaluation set
│       ├── gt_1_PCB_Solder.json          # PCB category ground truth
│       ├── gt_2_Display_Glass.json       # Display category ground truth
│       ├── gt_3_Mechanical_Housing.json  # Mechanical category ground truth
│       └── raw_metadata.json             # Dataset download metadata
├── watchdog_inbox/           # Drop images here for live monitoring
├── logs/                     # Evaluation reports (JSON)
└── tests/
```

## Requirements

- Python 3.10 or higher
- [Ollama](https://ollama.com) installed and running locally
- GPU recommended (NVIDIA CUDA or Apple Metal); CPU-only works but inference takes 2–4 minutes per image

## Installation

```bash
# 1. Clone or download the project
cd "vlm_defect_triage"

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Pull the VLM model (one-time)
ollama pull llava

# Larger alternatives (more accurate, require more RAM/VRAM):
# ollama pull llava:13b
# ollama pull llava:34b

# 4. Start Ollama
ollama serve
```

## Running the Dashboard

```bash
cd "C:\Users\DELL\Downloads\AI Project ME\vlm_defect_triage"
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### Dashboard Tabs

| Tab | Description |
|-----|-------------|
| Upload Image | Upload a component image and run analysis immediately |
| Watchdog Inbox | Browse and analyze images dropped into `watchdog_inbox/` |
| History | Session inspection log table with CSV export |
| Data Augmentation | Generate synthetic defect images from clean component images |

### Sidebar Controls

| Control | Description |
|---------|-------------|
| Model | Select Ollama model (llava, llava:13b, qwen-vl, bakllava) |
| Inference Timeout | Seconds before request times out (default 300s) |
| Image Resolution | VLM input size: 224 / 336 / 448 / 640 px |
| Auto-Crop AOI | Enable/disable contour-based area-of-interest crop |
| CLAHE Clip Limit | Local contrast enhancement strength (1.0–4.0) |
| Show Edge Map | Toggle Canny edge visualization column |

## Preprocessing Pipeline

Each image passes through these steps before being sent to LLaVA:

| Step | Method | Purpose |
|------|--------|---------|
| Load | OpenCV imdecode | Accepts file path, bytes, or ndarray |
| Noise reduction | Gaussian Blur 3x3 | Suppress camera sensor noise |
| Lighting normalization | CLAHE on LAB L-channel | Equalize local contrast without washing out detail |
| AOI crop (Otsu path) | Otsu threshold + largest contour | Isolate the component from the background |
| AOI crop (fallback) | 3x3 grid variance scan | For homogeneous textures (grids, fabric) where Otsu fails; crops to the highest-variance tile |
| Grid detection | Hough line detection | If a regular grid is detected, applies a Sobel edge-emphasis blend instead of standard CLAHE |
| Resize | Letterbox to 640x640 | Preserve aspect ratio before VLM encoding |
| Edge map | Canny (50-150 threshold) | Optional visual channel shown in the dashboard |

For large source images (>= 512 px), the VLM receives the image at 448 px instead of 336 px to preserve micro-defect detail.

## VLM Engine

**Model:** LLaVA (default) via Ollama local API at `http://localhost:11434/api/generate`

**Inference settings:**
- `temperature: 0.1` — near-deterministic output
- `num_predict: 1536` — enough tokens for complete JSON
- `num_ctx: 2048`
- Retry: 2 attempts with 3 second delay

**Output format** (required JSON schema):

```json
{
  "status_cacat": "DEFECT",
  "jenis_cacat": "Solder Bridge",
  "probabilitas": 0.92,
  "alasan_teknis": "Unintended conductive bridge visible between pins 4 and 5 on IC U12.",
  "dampak_kpi": "FPY decrease and increased RMA risk.",
  "rekomendasi_tindakan": "Reduce wave soldering temperature by 5 degrees C, check conveyor speed."
}
```

**JSON parser (4 layers):**
1. Direct `json.loads` on raw response
2. Regex extract of first `{...}` block
3. Markdown code block extraction
4. Truncated JSON repair — collects complete key:value pairs and closes the object when `num_predict` is exhausted

## CV Anomaly Detector

LLaVA-7B is not fine-tuned on industrial texture defects and regularly returns PASS at high confidence on images containing visible defects (broken wires in grids, metal contamination, pattern irregularities). The classical CV layer runs independently on the preprocessed image and provides a reliable override.

**Algorithm:**
1. Convert to grayscale, compute per-pixel local variance with a 16x16 box filter
2. Estimate background variance as the 60th percentile of all local variances
3. Flag pixels where variance > background + 2.5 * std as anomalous
4. Remove noise blobs smaller than 8x8 px via morphological opening
5. Compute `anomaly_score = anomalous_pixels / total_pixels`

**Threshold:** `anomaly_score >= 0.04` (4% of pixels anomalous) triggers an override

**Effect on verdict:**

| LLaVA output | CV score | Final verdict |
|-------------|----------|---------------|
| PASS | >= 0.04 | UNCERTAIN (CV override) |
| PASS | < 0.04 | PASS |
| DEFECT (any prob) | any | DEFECT (unaffected) |
| UNCERTAIN | any | UNCERTAIN (unaffected) |

The anomaly mask is rendered as a red overlay in the edge map column when triggered.

## Heuristic Rules Engine

The rules engine maps VLM output + CV score to factory KPIs:

| Rule | Logic |
|------|-------|
| Rule 0 | CV anomaly override: PASS + cv_score >= 0.04 → UNCERTAIN |
| Rule 1 | DEFECT: prob >= 0.70 → DEFECT; 0.50-0.69 → DEFECT (low confidence); < 0.50 → UNCERTAIN |
| Rule 1 | PASS: prob >= 0.75 → PASS; < 0.75 → UNCERTAIN |
| Rule 1 | UNKNOWN / parse fail → always UNCERTAIN |
| Rule 2 | Severity lookup from 31-entry defect map covering PCB, Display, and Mechanical types |
| Rule 2 | If DEFECT prob < 0.70 and severity would be CRITICAL → downgrade to MAJOR |
| Rule 3 | Confidence: HIGH / MEDIUM / LOW based on probability bands |
| Rule 4 | FPY impact estimate: CRITICAL 2.0%, MAJOR 0.8%, MINOR 0.2% multiplied by probability |
| Rule 5 | CRITICAL → stop line + escalate to engineer; MAJOR → escalate; UNCERTAIN → manual review |
| Rule 6 | Keyword compliance: requires >= 2 manufacturing technical terms in recommendation + reasoning |
| Rule 7 | Action plan: ordered list of concrete steps based on verdict and severity |

**Severity map (selected entries):**

| Defect type | Severity |
|-------------|----------|
| solder bridge, short circuit, open circuit, missing component, edge crack, broken connector, missing screw | CRITICAL |
| cold joint, misalignment, component shift, bent wire, gap defect, bubble | MAJOR |
| void, scratch, contamination, flux residue, discoloration | MINOR |

## Data Augmentation

Generates a synthetic defect dataset from clean component images for evaluation and testing.

**Available techniques:**

| Technique | Defect simulated | Severity |
|-----------|-----------------|----------|
| `solder_bridge` | Excess solder between pads | CRITICAL |
| `cold_joint` | Dull cold solder joint | MAJOR |
| `component_shift` | Component misalignment | MAJOR |
| `scratch` | Surface scratch lines | MINOR |
| `contamination` | Flux or dust spot | MINOR |
| `brightness` | Camera lighting variation | MINOR |
| `gaussian_noise` | Camera sensor noise | MINOR |

```bash
# Generate from data/raw/ with default settings (2 copies per technique)
python modules/data_augmentation.py

# Specify techniques and copies
python modules/data_augmentation.py --techniques solder_bridge,cold_joint --copies 5
```

If `data/raw/` is empty, the script generates 5 synthetic PCB images as a fallback.

Augmentation parameters (scratch endpoints, contamination center/radius, shift offsets) are stored in `data/ground_truth/augmented_ground_truth.json` and used during annotation-guided evaluation.

## Downloading Public Datasets

```bash
# Download all supported datasets
python dataset_downloader.py

# Download a specific category
python dataset_downloader.py --category pcb
```

Supported sources: MVTec AD (grid, transistor, cable, screw), DeepPCB, NVIDIA Cosmos PCB, KolektorSDD. Downloaded images are organized into the `MANUFACTURING_DEFECTS/` taxonomy automatically.

## Evaluation

```bash
# Run all evaluation suites
python evaluate.py

# F1-score and confusion matrix only
python evaluate.py --mode metrics --gt data/ground_truth/eval_labels.json

# P-95 latency benchmark (preprocessing only, no VLM)
python evaluate.py --mode latency --latency-runs 20

# JSON compliance unit tests (7 test cases)
python evaluate.py --mode compliance

# Keyword compliance rate
python evaluate.py --mode keywords
```

### KPI Targets

| Metric | Target | Description |
|--------|--------|-------------|
| Macro F1-Score | >= 0.80 | Across PASS / DEFECT / UNCERTAIN classes |
| P-95 Preprocessing Latency | < 200 ms | OpenCV pipeline only |
| P-95 VLM Inference Latency | < 3000 ms | Ollama round-trip |
| JSON Parse Failure Rate | < 1% | Proportion of responses failing all 4 parser layers |
| Keyword Compliance Rate | >= 80% | Responses containing >= 2 manufacturing technical terms |

Reports are saved to `logs/eval_report_<timestamp>.json`.

## Watchdog Monitor

The watchdog module monitors `watchdog_inbox/` for new images and processes them automatically:

```bash
python modules/image_ingestion.py
```

Copy any supported image (JPG, PNG, BMP) into `watchdog_inbox/`. The file is picked up within seconds, run through the full pipeline, and the result is logged.

## Deployment Notes

**Quantized model for limited hardware:**
If inference latency consistently exceeds 3 seconds on CPU-only hardware, use a quantized variant:
```bash
ollama pull llava:7b-q4_0
```

**GPU acceleration:**
Ollama uses the GPU automatically when NVIDIA CUDA or Apple Metal is available. No manual configuration required.

**Known LLaVA-7B limitation on texture defects:**
LLaVA-7B was not trained on industrial texture anomaly detection and will consistently return PASS on grid, fabric, and mesh defects regardless of prompt changes. The CV anomaly detector (Rule 0) was added specifically to compensate for this. For production-grade accuracy on texture defects, fine-tuning with LoRA on domain-specific data, or replacing LLaVA with a specialized model (PatchCore, EfficientAD, WinCLIP), is recommended.

## Tech Stack

| Component | Library | Version |
|-----------|---------|---------|
| Vision preprocessing | OpenCV | 4.10.0.84 |
| VLM backend | Ollama (LLaVA) | any |
| Dashboard | Streamlit | 1.36.0 |
| Numerical computing | NumPy | 1.26.4 |
| Data handling | Pandas | 2.2.2 |
| File monitoring | Watchdog | 4.0.1 |
| REST ingestion | Flask | 3.0.3 |
| HTTP client | Requests | 2.32.3 |

## Dataset Licenses

- **MVTec AD** — CC BY-NC-SA 4.0 (non-commercial research only)
- **DeepPCB** — research use only
- **NVIDIA Cosmos PCB** — see dataset card on Hugging Face
- **KolektorSDD** — research use only

Source code in this repository is MIT licensed.
