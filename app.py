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
from vlm_engine import analyze_image, check_ollama_health, DEFAULT_MODEL
from heuristic_engine import evaluate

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
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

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
    }


# Helper Renderers

def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def render_image_row(prep: dict, show_edge: bool):
    """Display 3 columns: Original | Processed | Edge Map."""
    cols = st.columns(3 if show_edge else 2)
    with cols[0]:
        st.caption("📷 Original")
        st.image(bgr_to_rgb(prep["original"]), width=None)
        h, w = prep["shape_in"]
        st.caption(f"{w}x{h} px")
    with cols[1]:
        st.caption("✨ Preprocessed (AOI + CLAHE + Blur)")
        st.image(bgr_to_rgb(prep["processed"]), width=None)
        h2, w2 = prep["shape_out"]
        st.caption(f"{w2}x{h2} px | {prep['processing_ms']} ms")
    if show_edge and len(cols) > 2:
        with cols[2]:
            st.caption("Edge Map (Canny)")
            st.image(bgr_to_rgb(prep["edge_map"]), width=None)
            bbox = prep.get("bbox_aoi")
            st.caption(f"AOI bbox: {bbox}" if bbox else "AOI: fallback (full frame)")
            cv_ann = prep.get("cv_anomaly")
            if cv_ann and cv_ann["is_anomalous"]:
                from cv_anomaly import overlay_anomaly_mask
                overlay = overlay_anomaly_mask(prep["processed"], cv_ann["anomaly_mask"])
                st.caption(f"CV Anomaly: {cv_ann['anomaly_score']:.1%} anomalous pixels")
                st.image(bgr_to_rgb(overlay), width=None)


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
        label = f"MANUAL INSPECTION REQUIRED -- VLM not confident (prob: {kpi.vlm_probability:.0%})"

    st.markdown(
        f'<div class="{css}"><h3>{label}</h3></div>',
        unsafe_allow_html=True,
    )
    if v == "UNCERTAIN":
        st.warning(
            "**This unit must NOT proceed** to the next station "
            "until confirmed by a QC Inspector."
        )


def render_kpi_metrics(vlm_result, kpi):
    """Display 4 KPI metric cards."""
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Probability", f"{vlm_result.probabilitas:.0%}")
    c2.metric("Severity", kpi.severity)
    c3.metric("Confidence", kpi.confidence_level)
    c4.metric("FPY Impact", f"-{kpi.fpy_impact_pct:.2f}%")

    latency_color = "normal" if vlm_result.latency_ms < 3000 else "inverse"
    st.metric("Inference Latency", f"{vlm_result.latency_ms:.0f} ms",
              delta="< 3s target" if vlm_result.latency_ms < 3000 else "Warning: > 3s target",
              delta_color=latency_color)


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

def run_full_analysis(image_bytes: bytes, config: dict) -> tuple:
    """Run full pipeline: preprocess -> VLM -> heuristic.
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
    b64  = encode_to_base64(prep["processed"])

    # Override timeout and image size from sidebar config
    original_timeout  = _vlm_mod.REQUEST_TIMEOUT
    original_img_size = _vlm_mod.VLM_IMAGE_SIZE
    _vlm_mod.REQUEST_TIMEOUT = config.get("inference_timeout", 300)
    _vlm_mod.VLM_IMAGE_SIZE  = config.get("vlm_img_size", 336)

    try:
        vlm_result = analyze_image(b64, model=config["model"])
    finally:
        _vlm_mod.REQUEST_TIMEOUT = original_timeout
        _vlm_mod.VLM_IMAGE_SIZE  = original_img_size

    from cv_anomaly import score_image as _cv_score
    cv_result = _cv_score(prep["processed"])
    prep["cv_anomaly"] = cv_result

    kpi_report = evaluate(vlm_result, cv_score=cv_result["anomaly_score"])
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
        prep, vlm_result, kpi_report = run_full_analysis(image_bytes, config)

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


# Main App

def main():
    st.title("Smart Manufacturing: Explainable VLM Defect Triage")
    st.caption(
        "Multi-Modal Vision-LLM for smartphone component defect inspection | "
        "100% Local - Zero-Cost - Edge Deployment"
    )

    config = render_sidebar()

    tab_upload, tab_watchdog, tab_history, tab_augment = st.tabs([
        "Upload Image",
        "Watchdog Inbox",
        "History",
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
                    "🔬 Run VLM Analysis",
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

    # Tab 4: Augmentation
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
