"""
Streamlit Dashboard: Smart Manufacturing Explainable VLM
Full-featured UI for VLM Defect Triage System.

Features:
  - Image upload / pull from watchdog_inbox
  - Preview: Original | Processed | Edge Map
  - Real-time VLM inference with progress indicator
  - KPI Report card (verdict, severity, confidence, FPY impact)
  - Structured action plan
  - Session history log (table + CSV export)
  - Sidebar: model and preprocessing configuration
  - Ollama connection status (health check)
"""

import sys
import logging
import time
import csv
import io
from pathlib import Path
from datetime import datetime
from typing import Optional

import streamlit as st
import cv2
import numpy as np

# Path setup
ROOT_DIR = Path(__file__).parent
sys.path.insert(0, str(ROOT_DIR / "modules"))

from preprocessor import run_pipeline, encode_to_base64
from vlm_engine import analyze_image, analyze_crop_with_context, analyze_with_anomaly_context, check_ollama_health, DEFAULT_MODEL
from heuristic_engine import evaluate

FEEDBACK_PATH = ROOT_DIR / "data" / "feedback" / "feedback_log.jsonl"
INSPECT_LOG   = ROOT_DIR / "logs" / "inspection_log.jsonl"


# ── DB helpers (sqlite_persistence.md) ───────────────────────────────────────

def _db_write_inspection(filename, vlm_result, kpi_report, cv_result, model, station_id="default"):
    """Write to SQLite DB (non-blocking — fails silently if db.py unavailable)."""
    try:
        from db import write_inspection, maybe_archive
        maybe_archive()   # auto-archive if DB > 500MB
        return write_inspection(kpi_report, vlm_result, cv_result, filename, model, station_id)
    except Exception as exc:
        logger.debug("DB write skipped: %s", exc)
        return None


def _db_write_feedback(inspection_id, filename, vlm_verdict, human_label,
                       defect_type, notes, operator_id, cv_score, vlm_prob):
    """Write feedback to SQLite DB (non-blocking)."""
    try:
        from db import write_feedback
        write_feedback(inspection_id or 0, filename, vlm_verdict, human_label,
                       defect_type, notes, operator_id, cv_score, vlm_prob)
    except Exception as exc:
        logger.debug("DB feedback write skipped: %s", exc)


def _restore_history_from_db():
    """Load last 200 inspection records from DB into session history on first run."""
    try:
        from db import read_recent, inspection_row_to_history_entry
        rows = read_recent(200)
        entries = [inspection_row_to_history_entry(r) for r in rows]
        # Count stats from DB rows
        defects  = sum(1 for r in rows if r.get("final_verdict") == "DEFECT")
        passes   = sum(1 for r in rows if r.get("final_verdict") == "PASS")
        total_lat = sum(float(r.get("latency_ms") or 0) for r in rows)
        return entries, len(rows), defects, passes, total_lat
    except Exception as exc:
        logger.debug("DB session restore skipped: %s", exc)
        return [], 0, 0, 0, 0.0


def _write_inspection_log(filename: str, vlm_result, kpi_report, cv_result: dict, model: str):
    """Append one structured record to logs/inspection_log.jsonl (monitoring.md)."""
    import json
    INSPECT_LOG.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp":             datetime.now().isoformat(timespec="seconds"),
        "filename":              filename,
        "final_verdict":         kpi_report.final_verdict,
        "severity":              kpi_report.severity,
        "jenis_cacat":           vlm_result.jenis_cacat,
        "vlm_prob":              vlm_result.probabilitas,
        "calibrated_confidence": kpi_report.calibrated_confidence,
        "confidence_tier":       kpi_report.confidence_tier,
        "cv_score":              round(cv_result.get("anomaly_score", 0.0), 5),
        "cv_override":           any("CV_ANOMALY_OVERRIDE" in f for f in kpi_report.kpi_flags),
        "risk_score":            kpi_report.risk_score,
        "risk_tier":             kpi_report.risk_tier,
        "reasoning_quality":     kpi_report.reasoning_quality,
        "latency_ms":            round(vlm_result.latency_ms, 1),
        "parse_success":         vlm_result.parse_success,
        "keyword_compliance":    kpi_report.keyword_compliance,
        "model":                 model,
    }
    try:
        with open(INSPECT_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except OSError as exc:
        logger.warning("Failed to write inspection_log.jsonl: %s", exc)


def _write_feedback(filename: str, vlm_verdict: str, human_label: str,
                    defect_type: str, notes: str, cv_score: float, vlm_prob: float,
                    operator_id: str):
    """Append one feedback record to data/feedback/feedback_log.jsonl (learning_engine.md)."""
    import json
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp":   datetime.now().isoformat(timespec="seconds"),
        "filename":    filename,
        "vlm_verdict": vlm_verdict,
        "human_label": human_label,
        "defect_type": defect_type or "",
        "notes":       notes or "",
        "operator_id": operator_id or "unknown",
        "cv_score":    round(cv_score, 5),
        "vlm_raw_prob": vlm_prob,
    }
    try:
        with open(FEEDBACK_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except OSError as exc:
        logger.warning("Failed to write feedback_log.jsonl: %s", exc)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="AI Defect Triage | Smart Manufacturing",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.verdict-defect  { background:#ff4b4b22; border-left:4px solid #ff4b4b;
                   padding:12px; border-radius:6px; }
.verdict-pass    { background:#21c35422; border-left:4px solid #21c354;
                   padding:12px; border-radius:6px; }
.verdict-unknown { background:#ffa50022; border-left:4px solid #ffa500;
                   padding:12px; border-radius:6px; }
.kpi-card        { background:#1e1e2e; border-radius:8px; padding:14px;
                   text-align:center; }
.severity-CRITICAL { color:#ff4b4b; font-weight:700; }
.severity-MAJOR    { color:#ffa500; font-weight:700; }
.severity-MINOR    { color:#ffd700; font-weight:700; }
.severity-NA       { color:#aaaaaa; }
</style>
""", unsafe_allow_html=True)


# Session State Initialization

def init_session_state():
    defaults = {
        "history": [],
        "last_result": None,
        "last_kpi": None,
        "last_prep": None,
        "analysis_count": 0,
        "defect_count": 0,
        "pass_count": 0,
        "total_latency_ms": 0.0,
        "history_loaded": False,
        "last_inspection_id": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Restore history from SQLite DB on first load (sqlite_persistence.md)
    if not st.session_state.history_loaded:
        entries, total, defects, passes, total_lat = _restore_history_from_db()
        if entries:
            st.session_state.history        = entries
            st.session_state.analysis_count = total
            st.session_state.defect_count   = defects
            st.session_state.pass_count     = passes
            st.session_state.total_latency_ms = total_lat
        st.session_state.history_loaded = True

init_session_state()


# Sidebar

def render_sidebar() -> dict:
    """Render configuration sidebar. Returns config dict."""
    with st.sidebar:
        st.title("Configuration")
        st.divider()

        st.subheader("🔌 Ollama Connection")
        if st.button("Check Status", use_container_width=True):
            with st.spinner("Checking..."):
                ok = check_ollama_health()
            if ok:
                st.success("Ollama is running")
            else:
                st.error("Ollama is not reachable\n\n`ollama serve`")

        st.divider()
        st.subheader("VLM Model")
        model = st.selectbox(
            "Select model",
            ["llava", "llava:13b", "llava:34b", "qwen-vl", "bakllava"],
            index=0,
            help="Model must already be pulled via: ollama pull <model>",
        )
        inference_timeout = st.slider(
            "Inference Timeout (seconds)", 60, 600, 300, 30,
            help="GTX 1650 / CPU-only needs ~2-4 minutes. Increase if still timing out.",
        )
        vlm_img_size = st.select_slider(
            "Image Resolution for VLM",
            options=[224, 336, 448, 640],
            value=336,
            help="336px = native CLIP LLaVA resolution (faster). 640px is more detailed but ~3x slower.",
        )

        st.divider()
        st.subheader("Preprocessing")
        aoi_enabled   = st.toggle("Auto-Crop AOI", value=True)
        aoi_padding   = st.slider("AOI Padding (px)", 5, 50, 20)
        blur_kernel   = st.select_slider("Blur Kernel", options=[3, 5, 7], value=3)
        clahe_clip    = st.slider("CLAHE Clip Limit", 1.0, 4.0, 2.0, 0.5)
        target_size   = st.selectbox("Resize Output", [320, 480, 640, 768], index=2)
        show_edge_map = st.toggle("Show Edge Map", value=True)

        st.divider()
        st.subheader("Stage 1 Detector (Month 6+)")
        enable_detector = st.toggle(
            "Enable Stage 1 Detector",
            value=False,
            help="Runs Grounding DINO / YOLO-nano before VLM to crop to defect region. "
                 "Requires groundingdino-py or ultralytics + model checkpoint.",
        )
        det_threshold = st.slider(
            "Detection Confidence Threshold", 0.10, 0.80, 0.30, 0.05,
            disabled=not enable_detector,
        ) if enable_detector else 0.30
        component_type = st.text_input(
            "Component Type (for context prompt)", value="component",
            disabled=not enable_detector,
        ) if enable_detector else "component"

        st.divider()
        st.subheader("Session Stats")
        c1, c2 = st.columns(2)
        c1.metric("Total", st.session_state.analysis_count)
        c2.metric("DEFECT", st.session_state.defect_count)
        c1.metric("PASS", st.session_state.pass_count)
        avg_lat = (
            st.session_state.total_latency_ms / st.session_state.analysis_count
            if st.session_state.analysis_count > 0 else 0.0
        )
        c2.metric("Avg Latency", f"{avg_lat:.0f} ms")

        if st.button("Reset History", use_container_width=True):
            for k in ["history", "last_result", "last_kpi", "last_prep",
                      "analysis_count", "defect_count", "pass_count", "total_latency_ms"]:
                st.session_state[k] = [] if k == "history" else (0.0 if k == "total_latency_ms" else
                                      (0 if k in ("analysis_count","defect_count","pass_count") else None))
            st.rerun()

    return {
        "model":        model,
        "aoi_enabled":  aoi_enabled,
        "aoi_padding":  aoi_padding,
        "blur_kernel":  (blur_kernel, blur_kernel),
        "clahe_clip":   clahe_clip,
        "target_size":  (target_size, target_size),
        "show_edge_map": show_edge_map,
        "inference_timeout": inference_timeout,
        "vlm_img_size":      vlm_img_size,
        "enable_detector":   enable_detector,
        "det_threshold":     det_threshold,
        "component_type":    component_type,
    }


# Helper Renderers

def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def render_image_row(prep: dict, show_edge: bool):
    """Display columns: Original (with anomaly overlay) | Preprocessed | Edge Map | optional extras."""
    cv_ann    = prep.get("cv_anomaly")
    tmpl      = prep.get("template_match")
    detection = prep.get("detection")

    # Determine how many columns we need
    has_det_overlay  = detection and getattr(detection, "has_det", False)
    has_tmpl_overlay = tmpl and tmpl.get("is_anomalous", False) and "diff_overlay" in tmpl
    n_cols = (3 if show_edge else 2) + (1 if has_tmpl_overlay else 0)
    cols = st.columns(n_cols)

    # Column 0 — Original image with CV/PatchCore anomaly overlay
    with cols[0]:
        st.caption("Original")
        if cv_ann and cv_ann.get("is_anomalous"):
            # Prefer PatchCore heatmap on original if available
            heatmap_bgr = cv_ann.get("heatmap_bgr")
            if heatmap_bgr is not None:
                # heatmap_bgr is already blended on the preprocessed image; overlay on original
                try:
                    from ai_explain_engine import overlay_on_original
                    disp = overlay_on_original(prep["original"], cv_ann.get("anomaly_mask"))
                except Exception:
                    disp = prep["original"]
            else:
                try:
                    from ai_explain_engine import overlay_on_original
                    disp = overlay_on_original(prep["original"], cv_ann.get("anomaly_mask"))
                except Exception:
                    disp = prep["original"]
            st.image(bgr_to_rgb(disp), width=None)
            src = cv_ann.get("source", "cv_anomaly")
            st.caption(f"⚠ [{src}] anomaly | score={cv_ann['anomaly_score']:.1%}")
        else:
            st.image(bgr_to_rgb(prep["original"]), width=None)
        h, w = prep["shape_in"]
        st.caption(f"{w}x{h} px")

    # Column 1 — Preprocessed image with optional detection overlay
    with cols[1]:
        st.caption("Preprocessed (AOI + CLAHE + Blur)")
        disp_proc = prep["processed"]
        if has_det_overlay:
            try:
                from detector_engine import draw_detections
                disp_proc = draw_detections(disp_proc, detection)
            except Exception:
                pass
        st.image(bgr_to_rgb(disp_proc), width=None)
        h2, w2 = prep["shape_out"]
        det_label = (f" | Stage1: {detection.det_score:.2f} [{detection.source}]"
                     if has_det_overlay else "")
        st.caption(f"{w2}x{h2} px | {prep['processing_ms']} ms{det_label}")

    # Column 2 — Edge map
    if show_edge and len(cols) > 2:
        with cols[2]:
            st.caption("Edge Map (Canny)")
            st.image(bgr_to_rgb(prep["edge_map"]), width=None)
            bbox = prep.get("bbox_aoi")
            st.caption(f"AOI bbox: {bbox}" if bbox else "AOI: fallback (full frame)")
            if cv_ann and cv_ann.get("is_anomalous"):
                st.caption(f"CV score: {cv_ann['anomaly_score']:.1%} [{cv_ann.get('source','cv_anomaly')}]")

    # Column 3 — Template SSIM diff overlay (if anomalous)
    if has_tmpl_overlay and len(cols) > 3:
        with cols[3]:
            st.caption("Template SSIM Diff")
            st.image(bgr_to_rgb(tmpl["diff_overlay"]), width=None)
            st.caption(
                f"SSIM: {tmpl['ssim_score']:.3f} "
                f"(thresh: {tmpl['threshold']:.2f}) ⚠ STRUCTURAL ANOMALY"
            )


def render_verdict_card(kpi):
    """Render verdict banner with color matching the status."""
    v = kpi.final_verdict
    if v == "DEFECT":
        css = "verdict-defect"
        label = f"DEFECT DETECTED -- {kpi.jenis_cacat or 'Unknown type'}"
    elif v == "PASS":
        css = "verdict-pass"
        label = "COMPONENT PASSED INSPECTION"
    else:
        css = "verdict-unknown"
        # Check if this was a CV override (PatchCore/SSIM detected anomaly)
        cv_override = any("CV_ANOMALY_OVERRIDE" in f for f in getattr(kpi, "kpi_flags", []))
        if cv_override:
            cv_score_flag = next(
                (f for f in getattr(kpi, "kpi_flags", []) if "CV_ANOMALY_OVERRIDE" in f), ""
            )
            score_str = cv_score_flag.replace("CV_ANOMALY_OVERRIDE_", "").strip()
            label = (
                f"ANOMALY DETECTED — MANUAL INSPECTION REQUIRED "
                f"(VLM said PASS, but PatchCore/SSIM anomaly score={score_str})"
            )
        else:
            label = f"MANUAL INSPECTION REQUIRED — VLM not confident (prob: {kpi.vlm_probability:.0%})"

    st.markdown(
        f'<div class="{css}"><h3>{label}</h3></div>',
        unsafe_allow_html=True,
    )
    if v == "UNCERTAIN":
        cv_override = any("CV_ANOMALY_OVERRIDE" in f for f in getattr(kpi, "kpi_flags", []))
        if cv_override:
            st.warning(
                "⚠ **PatchCore / SSIM anomaly detector flagged this unit** — "
                "LLaVA returned PASS but classical CV detected an anomaly. "
                "**Do NOT release this unit.** Send to QC Inspector for manual inspection."
            )
        else:
            st.warning(
                "**This unit must NOT proceed** to the next station "
                "until confirmed by a QC Inspector."
            )


def render_kpi_metrics(vlm_result, kpi):
    """Display KPI metrics: probability, severity, calibrated confidence, risk, FPY."""
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("VLM Probability", f"{vlm_result.probabilitas:.0%}")
    c2.metric("Severity", kpi.severity)
    # Calibrated confidence (confidence_engine.md)
    conf_label = f"{kpi.calibrated_confidence:.0%} [{kpi.confidence_tier}]"
    c3.metric("Calibrated Confidence", conf_label)
    c4.metric("FPY Impact", f"-{kpi.fpy_impact_pct:.2f}%")

    c5, c6, c7, c8 = st.columns(4)
    # Risk score (risk_engine.md)
    risk_color = "inverse" if kpi.risk_score >= 0.60 else "normal"
    c5.metric("Risk Score", f"{kpi.risk_score:.2f}", delta=kpi.risk_tier, delta_color=risk_color)
    # Reasoning quality (ai_explain_engine.md)
    rq_ok = "✅" if kpi.reasoning_quality >= 0.60 else "⚠"
    c6.metric("Reasoning Quality", f"{rq_ok} {kpi.reasoning_quality:.0%}")
    c7.metric("Keywords", "OK" if kpi.keyword_compliance else "FAIL")
    latency_color = "normal" if vlm_result.latency_ms < 30000 else "inverse"
    c8.metric("Inference Latency", f"{vlm_result.latency_ms:.0f} ms", delta_color=latency_color)


def render_action_plan(kpi):
    """Render action plan list."""
    if kpi.action_plan:
        st.subheader("Action Plan")
        for step in kpi.action_plan:
            st.markdown(f"- {step}")


def render_explainability(vlm_result, kpi):
    """Render VLM technical details tab."""
    with st.expander("Technical Details and Explainability", expanded=False):
        st.subheader("VLM Analysis")
        st.markdown(f"**Technical Reasoning:** {vlm_result.alasan_teknis}")
        st.markdown(f"**KPI Impact:** {vlm_result.dampak_kpi}")
        st.markdown(f"**Recommendation:** {vlm_result.rekomendasi_tindakan}")

        st.divider()
        st.subheader("Keyword Compliance")
        st.markdown(f"**Status:** {'PASSED' if kpi.keyword_compliance else 'FAILED'}")
        if kpi.keyword_hits:
            st.markdown(f"Keywords found: `{'`, `'.join(kpi.keyword_hits[:10])}`")
        else:
            st.warning("No manufacturing technical keywords detected.")

        st.divider()
        st.subheader("KPI Flags")
        if kpi.kpi_flags:
            for flag in kpi.kpi_flags:
                st.code(flag)
        else:
            st.caption("No flags.")

        st.divider()
        st.subheader("Raw VLM Response")
        st.code(vlm_result.raw_response or "(empty)", language="json")


# Core Analysis Pipeline

def run_full_analysis(image_bytes: bytes, config: dict, filename: str = "image") -> tuple:
    """Run full pipeline: preprocess → [Stage1 Detector] → VLM → heuristic.
    Returns (prep_result, vlm_result, kpi_report)."""
    import vlm_engine as _vlm_mod

    prep_config = {
        "aoi_enabled":      config["aoi_enabled"],
        "aoi_padding_px":   config["aoi_padding"],
        "blur_kernel":      config["blur_kernel"],
        "clahe_clip_limit": config["clahe_clip"],
        "target_size":      config["target_size"],
    }
    prep = run_pipeline(image_bytes, config=prep_config)

    # Stage 1: Detector (two_stage_pipeline.md) — opt-in via sidebar toggle
    det_result = None
    if config.get("enable_detector", False):
        try:
            from detector_engine import run_detector
            det_result = run_detector(prep["processed"], config)
            prep["detection"] = det_result
        except Exception as exc:
            logger.debug("Stage 1 detector skipped: %s", exc)

    # Stage 2: VLM — crop if detector found something, else full image
    original_timeout  = _vlm_mod.REQUEST_TIMEOUT
    original_img_size = _vlm_mod.VLM_IMAGE_SIZE
    _vlm_mod.REQUEST_TIMEOUT = config.get("inference_timeout", 300)
    _vlm_mod.VLM_IMAGE_SIZE  = config.get("vlm_img_size", 336)

    try:
        if (det_result and det_result.has_det
                and det_result.det_score >= config.get("det_threshold", 0.30)):
            b64_crop   = encode_to_base64(det_result.best_crop)
            vlm_result = analyze_crop_with_context(
                b64_crop,
                bbox=det_result.best_bbox,
                component_type=config.get("component_type", "component"),
                model=config["model"],
            )
        else:
            b64_full   = encode_to_base64(prep["processed"])
            vlm_result = analyze_image(b64_full, model=config["model"])
    finally:
        _vlm_mod.REQUEST_TIMEOUT = original_timeout
        _vlm_mod.VLM_IMAGE_SIZE  = original_img_size

    # CV anomaly: try PatchCore → template → cv_anomaly fallback
    try:
        from patchcore_engine import score_with_patchcore_or_fallback
        cv_result = score_with_patchcore_or_fallback(
            prep["processed"], filename=filename, vlm_result=vlm_result
        )
    except Exception:
        from cv_anomaly import score_image as _cv_score
        cv_result = _cv_score(prep["processed"])
        cv_result["source"] = "cv_anomaly"
    prep["cv_anomaly"] = cv_result

    # Second VLM pass with anomaly context when CV detects anomaly (vlm_engine.md)
    # Send PatchCore heatmap to VLM so it knows WHERE to look
    if cv_result.get("is_anomalous", False) and cv_result.get("heatmap_bgr") is not None:
        try:
            from vlm_engine import analyze_with_anomaly_context
            from template_matching import detect_category as _det_cat_tmpl
            cat_label = _det_cat_tmpl(filename, vlm_result)
            vlm_result_ctx = analyze_with_anomaly_context(
                prep["processed"],
                cv_result,
                component_type=cat_label,
                model=config["model"],
            )
            # Use context-guided result if it produced more informative output
            if vlm_result_ctx.parse_success and vlm_result_ctx.jenis_cacat:
                logger.info(
                    "Anomaly-context VLM result: %s / %s (was: %s)",
                    vlm_result_ctx.status_cacat, vlm_result_ctx.jenis_cacat,
                    vlm_result.status_cacat,
                )
                vlm_result = vlm_result_ctx
        except Exception as exc:
            logger.debug("Anomaly context VLM pass skipped: %s", exc)

    # Template matching (template_matching.md) — optional, non-blocking
    try:
        from template_matching import score_template, detect_category as _det_cat, fused_anomaly_score
        category    = _det_cat(filename, vlm_result)
        tmpl_result = score_template(prep["processed"], category)
        prep["template_match"] = tmpl_result
        combined_cv_score = fused_anomaly_score(
            cv_result.get("anomaly_score", 0.0),
            tmpl_result,
            pc_result=cv_result if cv_result.get("source") == "patchcore" else None,
        )
    except FileNotFoundError:
        tmpl_result       = None
        combined_cv_score = cv_result.get("anomaly_score", 0.0)
    except Exception as exc:
        logger.debug("Template matching skipped: %s", exc)
        tmpl_result       = None
        combined_cv_score = cv_result.get("anomaly_score", 0.0)

    kpi_report = evaluate(vlm_result, cv_score=combined_cv_score)

    # Write to SQLite DB (sqlite_persistence.md)
    row_id = _db_write_inspection(filename, vlm_result, kpi_report, cv_result,
                                  config.get("model", "llava"))
    st.session_state.last_inspection_id = row_id

    # Write inspection JSONL log (monitoring.md)
    _write_inspection_log(
        filename=filename,
        vlm_result=vlm_result,
        kpi_report=kpi_report,
        cv_result=cv_result,
        model=config.get("model", "llava"),
    )

    # Write risk log for DEFECT/UNCERTAIN (risk_engine.md)
    try:
        from risk_engine import write_risk_log
        write_risk_log(
            filename=filename,
            final_verdict=kpi_report.final_verdict,
            severity=kpi_report.severity,
            jenis_cacat=vlm_result.jenis_cacat,
            risk_score=kpi_report.risk_score,
            risk_tier=kpi_report.risk_tier,
            cv_score=cv_result.get("anomaly_score", 0.0),
            calibrated_confidence=kpi_report.calibrated_confidence,
            model=config.get("model", "llava"),
        )
    except Exception as _rle:
        logger.debug("risk_log write skipped: %s", _rle)

    return prep, vlm_result, kpi_report


def record_to_history(filename: str, vlm_result, kpi_report, prep: dict):
    """Append one record to session history."""
    st.session_state.history.append({
        "timestamp":    datetime.now().strftime("%H:%M:%S"),
        "filename":     filename,
        "verdict":      kpi_report.final_verdict,
        "defect_type":  vlm_result.jenis_cacat or "-",
        "severity":     kpi_report.severity,
        "probability":  f"{vlm_result.probabilitas:.0%}",
        "confidence":   kpi_report.confidence_level,
        "fpy_impact":   f"{kpi_report.fpy_impact_pct:.3f}%",
        "latency_ms":   f"{vlm_result.latency_ms:.0f}",
        "parse_ok":     "✅" if vlm_result.parse_success else "❌",
        "kw_ok":        "✅" if kpi_report.keyword_compliance else "❌",
        "proc_ms":      f"{prep['processing_ms']:.1f}",
    })
    st.session_state.analysis_count += 1
    st.session_state.total_latency_ms += vlm_result.latency_ms
    if kpi_report.final_verdict == "DEFECT":
        st.session_state.defect_count += 1
    elif kpi_report.final_verdict == "PASS":
        st.session_state.pass_count += 1


# History Tab

def render_history_tab():
    """Display session history table and CSV export button."""
    st.subheader("Inspection History (This Session)")

    if not st.session_state.history:
        st.info("No analysis results yet. Upload an image to start.")
        return

    import pandas as pd
    df = pd.DataFrame(st.session_state.history)

    def highlight_verdict(val):
        colors = {"DEFECT": "background-color:#ff4b4b33",
                  "PASS":   "background-color:#21c35433",
                  "UNCERTAIN": "background-color:#ffa50033"}
        return colors.get(val, "")

    styled = df.style.map(highlight_verdict, subset=["verdict"])
    st.dataframe(styled, use_container_width=True, hide_index=True)

    # Export CSV
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=df.columns.tolist())
    writer.writeheader()
    writer.writerows(st.session_state.history)
    st.download_button(
        "⬇Export CSV",
        data=buf.getvalue().encode("utf-8"),
        file_name=f"defect_triage_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        use_container_width=True,
    )

    if len(df) >= 2:
        st.divider()
        st.subheader("Probability Trend")
        chart_df = df[["timestamp", "probability"]].copy()
        chart_df["prob_float"] = chart_df["probability"].str.replace("%", "").astype(float) / 100
        st.line_chart(chart_df.set_index("timestamp")["prob_float"])


# Watchdog Inbox Tab

def render_watchdog_tab(config: dict):
    """Tab for analyzing images from the watchdog_inbox folder."""
    st.subheader("Watchdog Inbox")
    inbox = ROOT_DIR / "watchdog_inbox"
    inbox.mkdir(exist_ok=True)

    supported = {".jpg", ".jpeg", ".png", ".bmp"}
    files = [f for f in inbox.iterdir() if f.suffix.lower() in supported]

    if not files:
        st.info(f"Folder is empty: `{inbox}`\n\nCopy images to this folder then refresh.")
        if st.button("Refresh"):
            st.rerun()
        return

    st.success(f"Found {len(files)} images.")
    selected = st.selectbox("Select image to analyze:", [f.name for f in files])
    sel_path = inbox / selected

    col_prev, col_btn = st.columns([3, 1])
    with col_prev:
        img_prev = cv2.imread(str(sel_path))
        if img_prev is not None:
            st.image(bgr_to_rgb(img_prev), caption=selected, width=None)

    with col_btn:
        st.write("")
        st.write("")
        if st.button("Analyze This Image", use_container_width=True, type="primary"):
            with open(sel_path, "rb") as f:
                image_bytes = f.read()
            _execute_and_render(image_bytes, selected, config)

    if st.button("Clear All Inbox Images", type="secondary"):
        for f in files:
            f.unlink(missing_ok=True)
        st.success("Inbox cleared.")
        st.rerun()


# Shared Analysis Execution and Result Rendering

def _execute_and_render(image_bytes: bytes, filename: str, config: dict):
    """Run pipeline and render results -- used by both upload and watchdog tabs."""
    progress = st.progress(0, text="Starting preprocessing...")

    try:
        progress.progress(20, text="Preprocessing (OpenCV)...")
        t0 = time.perf_counter()

        progress.progress(40, text=f"Sending to VLM ({config.get('model','llava')}) -- please wait, may take 1-3 minutes...")
        prep, vlm_result, kpi_report = run_full_analysis(image_bytes, config, filename=filename)

        progress.progress(90, text="Building KPI Report...")
        total_ms = (time.perf_counter() - t0) * 1000

        progress.progress(100, text="Done.")
        time.sleep(0.3)
        progress.empty()

    except Exception as exc:
        progress.empty()
        st.error(f"Pipeline error: {exc}")
        logger.exception("Pipeline error")
        return

    # Save to session state
    st.session_state.last_result = vlm_result
    st.session_state.last_kpi    = kpi_report
    st.session_state.last_prep   = prep
    record_to_history(filename, vlm_result, kpi_report, prep)

    # Feedback UI (learning_engine.md)
    _render_feedback_ui(filename, vlm_result, kpi_report, prep)

    # Render results
    st.divider()
    render_verdict_card(kpi_report)
    st.caption(f"Pipeline total: {total_ms:.0f} ms  |  Model: {vlm_result.model_used}")

    st.divider()
    render_image_row(prep, config["show_edge_map"])

    st.divider()
    render_kpi_metrics(vlm_result, kpi_report)

    st.divider()
    render_action_plan(kpi_report)

    st.divider()
    col_json, col_plan = st.columns(2)
    with col_json:
        st.subheader("JSON Output")
        st.json(vlm_result.to_dict())
    with col_plan:
        st.subheader("KPI Report")
        st.json(kpi_report.to_dict())

    render_explainability(vlm_result, kpi_report)

    if kpi_report.stop_line_recommended:
        st.error("**STOP LINE RECOMMENDED** -- Contact Line Supervisor immediately!")
    if kpi_report.escalate_to_engineer and not kpi_report.stop_line_recommended:
        st.warning("Escalation to Process Engineer required.")


# Feedback UI (learning_engine.md)

def _render_feedback_ui(filename: str, vlm_result, kpi_report, prep: dict):
    """Confirm / Reject UI for inspector feedback collection."""
    cv_score = prep.get("cv_anomaly", {}).get("anomaly_score", 0.0)
    with st.expander("👤 Inspector Feedback — Confirm or Correct this Result", expanded=False):
        st.markdown("Your feedback is saved to `data/feedback/feedback_log.jsonl` "
                    "and used to improve the model over time.")
        col_a, col_b = st.columns(2)
        with col_a:
            human_label = st.selectbox("Actual verdict", ["DEFECT", "PASS", "UNCERTAIN"],
                                       key=f"fb_label_{filename}")
            defect_type = st.text_input("Defect type (if DEFECT)", key=f"fb_deftype_{filename}")
        with col_b:
            operator_id = st.text_input("Operator ID", value="QC-01", key=f"fb_opid_{filename}")
            notes       = st.text_area("Notes (optional)", height=68, key=f"fb_notes_{filename}")
        if st.button("Submit Feedback", key=f"fb_submit_{filename}", use_container_width=True):
            _write_feedback(
                filename=filename,
                vlm_verdict=kpi_report.final_verdict,
                human_label=human_label,
                defect_type=defect_type,
                notes=notes,
                cv_score=cv_score,
                vlm_prob=vlm_result.probabilitas,
                operator_id=operator_id,
            )
            # Also write to DB (sqlite_persistence.md)
            _db_write_feedback(
                inspection_id=st.session_state.get("last_inspection_id"),
                filename=filename,
                vlm_verdict=kpi_report.final_verdict,
                human_label=human_label,
                defect_type=defect_type,
                notes=notes,
                operator_id=operator_id,
                cv_score=cv_score,
                vlm_prob=vlm_result.probabilitas,
            )
            st.success(f"Feedback saved: VLM={kpi_report.final_verdict} → Human={human_label}")


# Monitoring Tab (monitoring.md)

def render_monitoring_tab():
    """Live monitoring dashboard reading from inspection_log.jsonl and risk_log.jsonl."""
    import json
    st.subheader("System Monitoring")

    # --- Load inspection log ---
    records = []
    if INSPECT_LOG.exists():
        try:
            with open(INSPECT_LOG, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            records.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
        except OSError:
            pass

    if not records:
        st.info("No inspection log data yet. Run at least one analysis first.")
        return

    import pandas as pd
    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")

    total   = len(df)
    defects = int((df["final_verdict"] == "DEFECT").sum())
    uncert  = int((df["final_verdict"] == "UNCERTAIN").sum())
    passes  = int((df["final_verdict"] == "PASS").sum())
    cv_ovr  = int(df.get("cv_override", pd.Series([False]*total)).sum())

    # --- Health badges ---
    st.markdown("### Model Health")
    b1, b2, b3, b4 = st.columns(4)
    defect_rate = defects / total
    b1.metric("Defect Rate", f"{defect_rate:.1%}", delta=f"{defects}/{total}")
    b2.metric("UNCERTAIN Rate", f"{uncert/total:.1%}", delta="⚠ high" if uncert/total > 0.30 else "OK")
    cv_rate = cv_ovr / total
    b3.metric("CV Override Rate", f"{cv_rate:.1%}", delta="⚠ LLaVA degraded" if cv_rate > 0.20 else "OK")
    parse_ok = float(df.get("parse_success", pd.Series([True]*total)).mean())
    b4.metric("JSON Parse OK", f"{parse_ok:.1%}", delta="⚠" if parse_ok < 0.99 else "✅")

    st.divider()

    # --- Latency P50/P95 ---
    st.markdown("### Latency")
    if "latency_ms" in df.columns:
        p50 = df["latency_ms"].quantile(0.50)
        p95 = df["latency_ms"].quantile(0.95)
        lc1, lc2 = st.columns(2)
        lc1.metric("P50 Latency", f"{p50:.0f} ms")
        lc2.metric("P95 Latency", f"{p95:.0f} ms",
                   delta="⚠ > 60s target" if p95 > 60000 else "✅ within target")

    st.divider()

    # --- Risk trend chart ---
    st.markdown("### Risk Score Trend")
    if "risk_score" in df.columns:
        chart_df = df.set_index("timestamp")[["risk_score"]].copy()
        st.line_chart(chart_df)

    st.divider()

    # --- Alert rules ---
    st.markdown("### Active Alerts")
    alerts = []
    if defect_rate > 0.20:
        alerts.append(f"🔴 High defect rate: {defect_rate:.1%} (threshold >20%)")
    if uncert / total > 0.30:
        alerts.append(f"🟠 High UNCERTAIN rate: {uncert/total:.1%} — manual queue overloaded")
    if cv_rate > 0.20:
        alerts.append(f"🟠 CV override rate {cv_rate:.1%} — LLaVA may be degraded on texture defects")
    if parse_ok < 0.99:
        alerts.append(f"🔴 JSON parse failure rate {(1-parse_ok):.1%} — check model and prompt")
    if alerts:
        for a in alerts:
            st.error(a)
    else:
        st.success("All metrics within normal range.")

    st.divider()

    # --- Recent inspections table ---
    st.markdown(f"### Last 20 Inspections ({total} total)")
    show_cols = ["timestamp", "filename", "final_verdict", "severity",
                 "risk_score", "risk_tier", "cv_score", "latency_ms"]
    show_cols = [c for c in show_cols if c in df.columns]
    st.dataframe(df[show_cols].tail(20)[::-1], use_container_width=True, hide_index=True)


# Main App

def main():
    st.title("Smart Manufacturing: Explainable VLM Defect Triage")
    st.caption(
        "Multi-Modal Vision-LLM for smartphone component defect inspection | "
        "100% Local - Zero-Cost - Edge Deployment"
    )

    config = render_sidebar()

    tab_upload, tab_watchdog, tab_history, tab_monitoring, tab_augment = st.tabs([
        "Upload Image",
        "Watchdog Inbox",
        "History",
        "Monitoring",
        "Data Augmentation",
    ])

    # Tab 1: Upload
    with tab_upload:
        st.subheader("Upload Component Image for Analysis")
        uploaded = st.file_uploader(
            "Select image (JPG / PNG / BMP)",
            type=["jpg", "jpeg", "png", "bmp"],
            help="PCB, solder, casing, or smartphone screen component image.",
        )

        if uploaded:
            col_a, col_b = st.columns([2, 1])
            with col_a:
                st.image(uploaded, caption=f"Preview: {uploaded.name}", width=None)
            with col_b:
                st.metric("File Size", f"{uploaded.size / 1024:.1f} KB")
                st.metric("Type", uploaded.type)
                analyze_btn = st.button(
                    "Run VLM Analysis",
                    use_container_width=True,
                    type="primary",
                )

            if analyze_btn:
                with st.spinner("Checking Ollama connection..."):
                    ollama_ok = check_ollama_health()
                if not ollama_ok:
                    st.error(
                        "Ollama is not running. Execute the following in a terminal:\n"
                        "```\nollama serve\n```\n"
                        "Then ensure the model is pulled:\n"
                        f"```\nollama pull {config['model']}\n```"
                    )
                    st.stop()

                image_bytes = uploaded.read()
                _execute_and_render(image_bytes, uploaded.name, config)

    # Tab 2: Watchdog
    with tab_watchdog:
        render_watchdog_tab(config)

    # Tab 3: History
    with tab_history:
        render_history_tab()

    # Tab 4: Monitoring
    with tab_monitoring:
        render_monitoring_tab()

    # Tab 5: Augmentation
    with tab_augment:
        st.subheader("Data Augmentation")
        st.info(
            "Generate synthetic production defect dataset from normal component images.\n\n"
            "Place original images in the `data/raw/` folder before running augmentation."
        )

        from modules.data_augmentation import (
            AUGMENTATION_REGISTRY, generate_dataset,
            SAMPLE_DIR, AUGMENTED_DIR, GT_DIR,
        )

        col1, col2 = st.columns(2)
        with col1:
            selected_techs = st.multiselect(
                "Select augmentation techniques",
                options=list(AUGMENTATION_REGISTRY.keys()),
                default=list(AUGMENTATION_REGISTRY.keys()),
            )
            copies = st.slider("Copies per image per technique", 1, 5, 2)

        with col2:
            st.markdown(f"**Source dir:** `{SAMPLE_DIR}`")
            st.markdown(f"**Output dir:** `{AUGMENTED_DIR}`")
            st.markdown(f"**GT dir:**     `{GT_DIR}`")
            src_count = len(list(SAMPLE_DIR.glob("*.jpg"))) + len(list(SAMPLE_DIR.glob("*.png")))
            st.metric("Source images detected", src_count)
            est = max(src_count, 1) * len(selected_techs) * copies
            st.metric("Estimated output", f"{est} images")

        if st.button("Run Augmentation", type="primary", use_container_width=True):
            with st.spinner("Generating augmented dataset..."):
                try:
                    records = generate_dataset(
                        techniques=selected_techs or None,
                        copies_per_technique=copies,
                    )
                    st.success(f"{len(records)} images generated successfully!")
                    import pandas as pd
                    st.dataframe(pd.DataFrame(records), use_container_width=True, hide_index=True)
                except Exception as exc:
                    st.error(f"Augmentation failed: {exc}")


if __name__ == "__main__":
    main()
