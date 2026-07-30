---
# System Architecture

## Overview

VLM Defect Triage is a fully local, edge-deployable defect inspection system for smartphone assembly lines. It combines a Vision-Language Model (LLaVA via Ollama) with a classical CV anomaly detector and a heuristic rules engine to produce explainable, actionable verdicts with no cloud dependency.

Current hardware target: NVIDIA GTX 1650 (4GB VRAM) + 16GB RAM, Windows 10/11.

---

## Current Architecture (as-built, July 2026)

```
┌─────────────────────────────────────────────────────────────────┐
│                    STREAMLIT DASHBOARD (app.py)                  │
│  Tab: Upload | Tab: Watchdog | Tab: History | Tab: Augmentation  │
└───────────────┬───────────────────────────────┬─────────────────┘
                │ image bytes                   │ render
                ▼                               │
┌──────────────────────────┐                   │
│   run_full_analysis()    │                   │
│                          │                   │
│  1. run_pipeline()       │                   │
│     preprocessor.py      │                   │
│     - Gaussian Blur      │                   │
│     - CLAHE (LAB)        │                   │
│     - AOI Crop (Otsu)    │                   │
│     - Resize letterbox   │                   │
│     - Edge map (Canny)   │                   │
│                          │                   │
│  2. score_image()        │                   │
│     cv_anomaly.py        │                   │
│     - Local variance     │                   │
│     - Anomaly mask       │──────────────────►│
│     - Anomaly score      │                   │
│                          │                   │
│  3. analyze_image()      │                   │
│     vlm_engine.py        │                   │
│     - base64 encode      │                   │
│     - Ollama POST        │                   │
│     - 4-layer JSON parse │                   │
│     - Retry x2           │                   │
│                          │                   │
│  4. evaluate()           │                   │
│     heuristic_engine.py  │                   │
│     - Rule 0: CV override│                   │
│     - Rules 1-7          │──────────────────►│
│     - KPIReport          │                   │
└──────────────────────────┘                   │
                                               ▼
                                    Verdict | Metrics | Action Plan
```

### Module Responsibilities

| Module | Responsibility |
|--------|---------------|
| app.py | Streamlit UI, tab routing, session state, CSV export |
| modules/preprocessor.py | Image loading, noise reduction, CLAHE, AOI crop, resize, edge map |
| modules/cv_anomaly.py | Local variance anomaly detection, anomaly mask, score |
| modules/vlm_engine.py | Ollama HTTP client, system prompt, JSON parser, retry logic |
| modules/heuristic_engine.py | Rules engine, severity mapping, FPY estimate, action plan |
| modules/data_augmentation.py | Synthetic defect generation from clean images |
| modules/image_ingestion.py | Watchdog folder monitor + Flask REST endpoint |
| evaluate.py | F1 metrics, latency benchmark, JSON compliance tests, keyword eval |
| dataset_downloader.py | MVTec AD, DeepPCB, NVIDIA Cosmos download and organization |
| dataset_manager.py | Ground truth management, label CRUD |

---

## Target Architecture (3–9 Month Roadmap)

```
┌──────────────────────────────────────────────────────────────────────┐
│                    STREAMLIT DASHBOARD v2                             │
│  + Feedback UI | + Monitoring tab | + Detection overlay | + History  │
└──────────────┬───────────────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────┐
│          Inference Microservice (FastAPI)     │   ← Month 9
│  POST /analyze  →  asyncio job queue         │
│  GET /result/{id}  →  SQLite result cache    │
│  GET /metrics  →  rolling stats              │
└──────┬──────────────────────────────────────┘
       │
       ├──► Stage 0: Preprocessor (unchanged)
       │
       ├──► Stage 1: Detector Engine            ← Month 6–9
       │         Grounding DINO zero-shot (Month 6)
       │         YOLO-nano fine-tuned  (Month 8–9)
       │         Output: bbox list + best_crop
       │         Fallback: disabled when unavailable
       │
       ├──► PatchCore Engine                    ← Month 3–6
       │         ResNet-18 + coreset memory bank per category
       │         Categories: PCB_Solder / Display_Glass / Mechanical_Housing
       │         Replaces cv_anomaly.py for trained categories
       │
       ├──► Template Matching Engine            ← Month 3–5
       │         SSIM vs median template per category
       │         Structural anomaly signal (missing parts, misalignment)
       │
       ├──► Confidence Engine (Platt scaling + CV fusion)
       │
       ├──► Stage 2: VLM Engine
       │         Single-stage: full image  (current)
       │         Two-stage: crop + context  (Month 6+)
       │
       ├──► AI Explain Engine (heatmap + reasoning scorer)
       │
       ├──► Risk Engine (risk_score + risk_log.jsonl)
       │
       └──► Heuristic Engine v2
                    │
                    ▼
           SQLite: inspection_history.db        ← Month 3
                    │
                    ├──► Learning Engine
                    │
                    └──► Monitoring Dashboard
                              - Real F1 from DB (Month 4)
                              - Risk trend chart
                              - Drift detection (Month 9)
```

### 3–9 Month Architecture Additions

| Month | Addition | Impact |
|-------|----------|--------|
| 3 | SQLite inspection_history.db + modules/db.py | Persistent history, real F1 metrics |
| 3 | PatchCore training for PCB_Solder | Fix grid texture false negatives |
| 4 | Template matching (SSIM) per category | Fix structural anomaly false negatives |
| 5 | PatchCore for all 3 categories | Comprehensive anomaly coverage |
| 5 | Fused PatchCore + Template score in Rule 0 | Combined CV override |
| 6 | Grounding DINO Stage 1 + crop + context prompt | Spatial guidance for VLM |
| 7 | evaluate.py --mode realmetrics from DB | True accuracy measurement |
| 8 | YOLO-nano fine-tuning on augmented dataset | Faster, accurate Stage 1 |
| 9 | Inference microservice (FastAPI + asyncio) | Multi-user, crash-safe |
```
---

## Data Flow (Current)

```
image bytes
  → preprocessor.run_pipeline()
      → {processed: ndarray, edge_map: ndarray, bbox_aoi: tuple}
  → cv_anomaly.score_image(processed)
      → {anomaly_score: float, is_anomalous: bool, anomaly_mask: ndarray}
  → vlm_engine.analyze_image(base64(processed))
      → VLMResult {status_cacat, jenis_cacat, probabilitas, ...}
  → heuristic_engine.evaluate(vlm_result, cv_score)
      → KPIReport {final_verdict, severity, risk_score, action_plan, ...}
  → app.py render functions
      → Streamlit UI
```

---

## Data Storage (Current vs Target)

| Data type | Current | Target | Month |
|-----------|---------|--------|-------|
| Session history | st.session_state (lost on restart) | SQLite: inspection_history.db | 3 |
| Anomaly detector | cv_anomaly local variance | PatchCore memory bank per category | 3–5 |
| Component templates | None | data/templates/<category>_template.npy | 3–4 |
| Evaluation predictions | Simulated | Real from DB + feedback corrections | 4 |
| Feedback | feedback_log.jsonl only | JSONL + SQLite feedback table | 4 |
| Risk log | logs/risk_log.jsonl | risk_log.jsonl + DB risk table | 4 |
| Confidence scaler | Shrinkage fallback | modules/confidence_scaler.pkl (Platt) | 6 |
| Heuristic thresholds | Hardcoded | modules/threshold_config.json | 5 |
| Stage 1 detector | None | Grounding DINO → YOLO-nano fine-tuned | 6–8 |
| Model adapter | None | models/lora_adapter/ | 12+ |
---

## External Dependencies

| Dependency | Purpose | Replaceability |
|-----------|---------|----------------|
| Ollama | Local VLM serving (LLaVA) | High — any OpenAI-compatible server |
| LLaVA-7B | Vision-language inference | Medium — InternVL2, Qwen-VL, MoonDream |
| OpenCV 4.10 | All computer vision operations | Low — core dependency |
| Streamlit 1.36 | Dashboard UI | Medium — could replace with Gradio or FastAPI + React |

---

## Hardware Requirements

| Tier | Hardware | Inference Time | Use Case |
|------|----------|---------------|----------|
| Minimum | CPU only, 16GB RAM | 3–5 min/image | Development only |
| Recommended | GTX 1650 4GB, 16GB RAM | 60–90s/image | Demo and testing |
| Production | RTX 3080 10GB, 32GB RAM | 5–10s/image | Single inspection station |
| Scale | 2x RTX 4090, 64GB RAM | < 3s/image | 4 concurrent stations |

---

## Security Notes

- No network egress required. All inference is local.
- Ollama listens on localhost:11434 only. Do not expose to network.
- Image data never leaves the machine.
- feedback_log.jsonl contains filenames and operator IDs — treat as internal data.
- No authentication currently implemented. Add HTTP basic auth to FastAPI layer before multi-user deployment.
---
