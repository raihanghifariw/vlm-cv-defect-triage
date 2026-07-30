---
# Product Requirements Document (PRD)

**Product:** VLM Defect Triage  
**Version:** 2.0 (6–12 Month Target)  
**Status:** In Development  
**Last Updated:** July 2026  

---

## 1. Problem Statement

Smartphone assembly lines require manual visual inspection of components (PCB/solder, display, mechanical) at multiple QA stations. Manual inspection has three problems:

1. **Inconsistency** — Inspector fatigue causes miss rates that vary by shift and individual
2. **Speed** — Manual inspection is a throughput bottleneck at high-volume lines
3. **Traceability** — Paper-based defect logs make trend analysis and root cause investigation slow

The current VLM Defect Triage v1.0 system automates image capture and AI verdict but has critical limitations:
- LLaVA-7B returns PASS at 100% confidence on texture defects (broken wire, metal contamination)
- Inference takes 60–90 seconds per image on GTX 1650 — too slow for production pacing
- No feedback mechanism means the system never improves
- Session history is lost on every restart

---

## 2. Goals

| Goal | Success Metric | Timeline |
|------|---------------|----------|
| Fix false negatives on texture defects | Recall on texture defects >= 0.85 | Month 2 |
| Reduce inference latency | P95 < 30s on GTX 1650 (quantized model) | Month 3 |
| Enable system improvement over time | Macro F1 improves from feedback loop | Month 6 |
| Persistent session data | Zero data loss on restart | Month 2 |
| Explainable verdicts operators trust | Reasoning quality score >= 0.60 | Month 4 |
| Risk-based triage | Operators handle CRITICAL before MINOR | Month 3 |

---

## 3. Non-Goals

- This system does not replace QC inspectors — it routes units to inspectors more efficiently
- This system does not perform real-time video inspection (single-frame batch mode only)
- This system does not support multi-site deployment in v2.0 scope
- This system does not provide compliance certification (ISO 13485, IPC-A-610)

---

## 4. User Personas

### QC Inspector (Primary User)
- Uses the Streamlit dashboard to analyze images
- Needs clear PASS/DEFECT verdict with reason
- Confirms or rejects AI verdicts to build feedback corpus
- Does not understand ML — needs plain-language explanations

### Line Supervisor
- Monitors session history and risk trend chart
- Acts on CRITICAL RISK and STOP LINE alerts
- Exports CSV for shift reports

### Process Engineer
- Reviews keyword compliance and reasoning quality
- Investigates recurring defect types from history
- Adjusts augmentation parameters and retrains model
- Uses evaluate.py for monthly performance review

---

## 5. Functional Requirements

### FR-1: Inspection Core
- FR-1.1: Accept JPG/PNG/BMP images up to 20MB
- FR-1.2: Preprocess image in < 500ms (CLAHE + AOI crop + resize)
- FR-1.3: Run VLM inference and return structured JSON verdict
- FR-1.4: Run CV anomaly detector in parallel with VLM
- FR-1.5: Apply heuristic rules engine to produce final verdict
- FR-1.6: Final verdict must be one of: PASS / DEFECT / UNCERTAIN

### FR-2: Confidence and Risk
- FR-2.1: Produce calibrated confidence score in [0,1] using Platt scaling
- FR-2.2: Produce risk_score in [0,1] using severity × confidence × cv_boost
- FR-2.3: Risk tier must map to concrete operator actions (see risk_engine.md)
- FR-2.4: CV override must fire when anomaly_score >= 0.04 and VLM says PASS

### FR-3: Explainability
- FR-3.1: Show CV anomaly red overlay on original image
- FR-3.2: Score alasan_teknis on specificity, evidence, and actionability
- FR-3.3: Generate counterfactual description for DEFECT verdicts (confidence >= 0.70)
- FR-3.4: Show all KPI flags in Technical Details expander

### FR-4: Feedback and Learning
- FR-4.1: Confirm/Reject UI visible after every verdict
- FR-4.2: Feedback written to data/feedback/feedback_log.jsonl within 1 second
- FR-4.3: Ground truth updated nightly from feedback
- FR-4.4: Confidence scaler recalibrated every 500 feedback records
- FR-4.5: Heuristic thresholds recalibrated every 200 feedback records

### FR-5: Persistence
- FR-5.1: All inspection results persisted to SQLite (inspection_history.db)
- FR-5.2: History survives Streamlit restart
- FR-5.3: Risk log written to logs/risk_log.jsonl after every DEFECT or UNCERTAIN

### FR-6: Evaluation
- FR-6.1: evaluate.py --mode all produces report with real VLM predictions (not simulation)
- FR-6.2: Macro F1, P95 latency, JSON compliance, keyword compliance all reported
- FR-6.3: Reports saved to logs/eval_report_<timestamp>.json
### FR-7: Anomaly Detection (PatchCore + Template Matching)
- FR-7.1: PatchCore memory bank trained per category from data/MANUFACTURING_DEFECTS/<category>/good/
- FR-7.2: PatchCore inference adds < 300ms to pipeline on CPU
- FR-7.3: Fallback to cv_anomaly.score_image() when PatchCore model not available
- FR-7.4: SSIM template built from median of good images per category
- FR-7.5: Template diff overlay shown in UI as 4th image column when anomalous
- FR-7.6: Fused score (max of cv_anomaly + SSIM distance + PatchCore) used for Rule 0 override

### FR-8: Two-Stage Detection Pipeline
- FR-8.1: Sidebar toggle "Enable Stage 1 Detector" — disabled by default until Month 6
- FR-8.2: When enabled, Grounding DINO runs before VLM to detect defect candidates
- FR-8.3: If detection confidence >= 0.30, VLM receives crop + spatial context prompt
- FR-8.4: If no detection, pipeline falls back to full-image VLM (current behavior)
- FR-8.5: Detection bounding boxes drawn on preprocessed image in UI
- FR-8.6: YOLO-nano replaces Grounding DINO from Month 8 onward

---

## 6. Non-Functional Requirements

| NFR | Requirement |
|-----|------------|
| NFR-1: Latency | P95 VLM inference < 30s on GTX 1650 with quantized model |
| NFR-2: Reliability | System must not crash on malformed images — return UNCERTAIN with error flag |
| NFR-3: Privacy | No image data transmitted outside localhost |
| NFR-4: Storage | Inspection history DB max 1GB, auto-archive records > 90 days |
| NFR-5: Accuracy | False negative rate (DEFECT called PASS) < 5% after Month 6 |
| NFR-6: Usability | QC inspector can produce a verdict in < 5 clicks |

---

## 7. Release Plan

| Version | Scope | Target |
|---------|-------|--------|
| v1.1 | CV anomaly override, quantized model, persistent SQLite history, PatchCore PCB | Month 3 |
| v1.2 | Template matching SSIM, feedback UI, confidence engine (shrinkage), risk score | Month 4–5 |
| v1.3 | Reasoning quality scorer, PatchCore all categories, fused anomaly score | Month 5–6 |
| v2.0 | Grounding DINO Stage 1, two-stage pipeline, Platt calibration, real evaluate.py | Month 7–8 |
| v2.1 | YOLO-nano fine-tuned Stage 1, inference microservice, drift detection | Month 9 |
| v3.0 | LoRA fine-tuned LLaVA, multi-station deployment, MES/ERP risk API | Month 12+ |
---

## 8. Out of Scope for v2.0

- Real-time video stream processing
- Multi-user authentication and access control
- Mobile app or tablet interface
- Cloud deployment
- Automated line control (relay to stop conveyor)
---
