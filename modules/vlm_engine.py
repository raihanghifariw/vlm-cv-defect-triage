"""
VLM Inference Engine + Output Parser
Responsibilities:
  - Send images (base64) to Ollama local API
  - Inject system prompt consistently
  - Strictly parse JSON response from VLM (regex fallback if needed)
  - Retry logic + timeout handling
  - Latency logging for P-95 monitor
"""

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# Configuration
OLLAMA_URL       = "http://localhost:11434/api/generate"
DEFAULT_MODEL    = "llava"
REQUEST_TIMEOUT  = 300              # seconds -- increased for GTX 1650 (~2-3 min CPU+GPU)
MAX_RETRIES      = 2                # reduced from 3 to avoid long waits
RETRY_DELAY_SEC  = 3.0

# VLM image configuration
# LLaVA/CLIP image encoder natively works at 336x336.
# Sending 640px images adds CPU+GPU work without significant accuracy gain.
VLM_IMAGE_SIZE   = 336             # resize before encoding to base64
VLM_JPEG_QUALITY = 85              # JPEG quality for payload (smaller = faster transfer)

# System Prompt
# Note: do not mention specific defect types in examples (causes anchoring bias).
# Use placeholders and provide a defect list for the model to choose from.
SYSTEM_PROMPT = (
    "You are a manufacturing quality inspector. Examine the image carefully for ANY visual defects or anomalies.\n\n"
    "The image may show any of these component types:\n"
    "  - PCB/Solder: transistors, resistors, solder joints, circuit traces\n"
    "  - Display/Glass: screen panels, glass surfaces, grid patterns, textured materials\n"
    "  - Mechanical: screws, cables, connectors, metal nuts, housing parts\n\n"
    "Look for ANY of these defects:\n"
    "  PCB/Solder: solder bridge, cold joint, missing component, misaligned part, open circuit\n"
    "  Surface/Texture: scratch, crack, broken pattern, contamination, inclusion, bent/deformed structure\n"
    "  Mechanical: missing screw, bent wire, misaligned connector, gap, seam defect\n\n"
    "IMPORTANT: Even subtle anomalies in texture, color uniformity, or structural integrity count as DEFECT.\n\n"
    "Output ONLY valid JSON:\n"
    '{"status_cacat": "PASS or DEFECT",\n'
    ' "jenis_cacat": "specific defect name, or null if PASS",\n'
    ' "probabilitas": 0.0 to 1.0,\n'
    ' "alasan_teknis": "describe exactly what visual evidence you see",\n'
    ' "dampak_kpi": "production impact",\n'
    ' "rekomendasi_tindakan": "corrective action"}\n\n'
    "Analyze the image and output JSON now:"
)

# Output schema
REQUIRED_KEYS = {
    "status_cacat", "jenis_cacat", "probabilitas",
    "alasan_teknis", "dampak_kpi", "rekomendasi_tindakan",
}

VALID_STATUS = {"PASS", "DEFECT"}


@dataclass
class VLMResult:
    """Validated VLM inference result."""
    status_cacat: str           = "UNKNOWN"
    jenis_cacat: Optional[str]  = None
    probabilitas: float         = 0.0
    alasan_teknis: str          = ""
    dampak_kpi: str             = ""
    rekomendasi_tindakan: str   = ""
    # Inference metadata
    model_used: str             = DEFAULT_MODEL
    latency_ms: float           = 0.0
    parse_success: bool         = True
    raw_response: str           = ""
    error: Optional[str]        = None

    def is_defect(self) -> bool:
        return self.status_cacat == "DEFECT"

    def to_dict(self) -> dict:
        return {
            "status_cacat":         self.status_cacat,
            "jenis_cacat":          self.jenis_cacat,
            "probabilitas":         self.probabilitas,
            "alasan_teknis":        self.alasan_teknis,
            "dampak_kpi":           self.dampak_kpi,
            "rekomendasi_tindakan": self.rekomendasi_tindakan,
            "_meta": {
                "model":          self.model_used,
                "latency_ms":     self.latency_ms,
                "parse_success":  self.parse_success,
                "error":          self.error,
            },
        }


def _repair_truncated_json(text: str) -> Optional[dict]:
    """Try to repair JSON truncated mid-stream (num_predict exhausted).
    Strategy: collect complete key:value pairs, drop the last truncated field,
    close the object and parse."""
    start = text.find("{")
    if start == -1:
        return None

    fragment = text[start:]

    # Try appending common closing suffixes and parse
    for suffix in ["}", '"}', '"}}', '"}}'[::-1]]:
        candidate = fragment.rstrip().rstrip(",") + suffix
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Manual approach: extract complete fields via regex
    pattern = re.compile(
        r'"([\w_]+)"\s*:\s*("(?:[^"\\]|\\.)*"|null|true|false|-?\d+(?:\.\d+)?)',
        re.DOTALL,
    )
    found = pattern.findall(fragment)
    if len(found) >= 3:   # need at least 3 fields to be useful
        rebuilt = "{" + ", ".join(f'"{k}": {v}' for k, v in found) + "}"
        try:
            return json.loads(rebuilt)
        except json.JSONDecodeError:
            pass

    return None


def _extract_json_from_text(text: str) -> Optional[dict]:
    """4-layer strategy to extract JSON from VLM output:
      1. Direct json.loads -- ideal if VLM is compliant
      2. Regex { ... } -- capture JSON inside free text
      3. Markdown code block
      4. Repair truncated -- JSON cut off due to num_predict limit
    """
    # Layer 1: Direct
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Layer 2: Regex, first JSON block found
    match = re.search(r"\{[\s\S]*?\}", text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Layer 2b: Wider (multi-line greedy) JSON block
    match = re.search(r"\{[\s\S]+\}", text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Layer 3: Markdown code block
    match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Layer 4: Repair truncated JSON
    repaired = _repair_truncated_json(text)
    if repaired:
        logger.warning("Truncated JSON successfully repaired (partial recovery).")
        return repaired

    return None


def _validate_and_normalise(data: dict) -> dict:
    """Validate required keys and normalize data types.
    Missing fields (e.g. from truncated JSON) are filled with defaults
    rather than raising errors, for tolerant partial recovery."""
    defaults = {
        "status_cacat":        "UNKNOWN",
        "jenis_cacat":         None,
        "probabilitas":        0.0,
        "alasan_teknis":       "-",
        "dampak_kpi":          "-",
        "rekomendasi_tindakan": "-",
    }
    for key, default_val in defaults.items():
        if key not in data:
            logger.warning("Field '%s' missing from VLM output, using default.", key)
            data[key] = default_val

    # Normalize status_cacat to uppercase
    data["status_cacat"] = str(data.get("status_cacat", "UNKNOWN")).upper().strip()
    if data["status_cacat"] not in VALID_STATUS:
        logger.warning("Invalid status_cacat '%s', forcing to UNKNOWN", data["status_cacat"])
        data["status_cacat"] = "UNKNOWN"

    # Normalize probabilitas to float [0,1]
    try:
        prob = float(data["probabilitas"])
        data["probabilitas"] = max(0.0, min(1.0, prob))
    except (TypeError, ValueError):
        data["probabilitas"] = 0.0

    # Ensure string fields are not None or empty
    for key in ("alasan_teknis", "dampak_kpi", "rekomendasi_tindakan"):
        if not data.get(key):
            data[key] = "-"

    return data


def parse_vlm_output(raw_text: str) -> tuple[Optional[dict], bool]:
    """Parse raw VLM output. Returns (parsed_dict, parse_success)."""
    extracted = _extract_json_from_text(raw_text)
    if extracted is None:
        logger.error("Failed to extract JSON from VLM output:\n%s", raw_text[:500])
        return None, False

    try:
        validated = _validate_and_normalise(extracted)
        return validated, True
    except ValueError as exc:
        logger.error("JSON validation failed: %s", exc)
        return extracted, False  # return as-is, mark as failed


class OllamaClient:
    """HTTP client for Ollama local API. Supports retry, timeout, and latency logging."""

    def __init__(
        self,
        url: str = OLLAMA_URL,
        model: str = DEFAULT_MODEL,
        timeout: int = None,          # None -> read from REQUEST_TIMEOUT at inference time
        max_retries: int = MAX_RETRIES,
    ):
        self.url = url
        self.model = model
        self._timeout = timeout
        self.max_retries = max_retries

    @property
    def timeout(self) -> int:
        """Read current timeout from module variable so sidebar config applies."""
        return self._timeout if self._timeout is not None else REQUEST_TIMEOUT

    def _build_payload(self, b64_image: str, extra_prompt: str = "") -> dict:
        prompt = SYSTEM_PROMPT
        if extra_prompt:
            prompt += f"\n\nAdditional context: {extra_prompt}"
        return {
            "model":  self.model,
            "prompt": prompt,
            "images": [b64_image],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.1,   # low for deterministic output
                "num_predict": 1536,  # enough for complete JSON + longer prompt
                "num_ctx":     2048,
                "stop":        ["\n\n", "```"],
            },
        }

    def infer(self, b64_image: str, extra_prompt: str = "") -> VLMResult:
        """Send image to Ollama and return VLMResult. Retries up to max_retries on error."""
        payload = self._build_payload(b64_image, extra_prompt)
        last_error: Optional[str] = None
        raw_response = ""

        for attempt in range(1, self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                logger.info("Sending to Ollama (attempt %d/%d) model=%s", attempt, self.max_retries, self.model)
                resp = requests.post(self.url, json=payload, timeout=self.timeout)
                resp.raise_for_status()
                latency_ms = (time.perf_counter() - t0) * 1000

                resp_json = resp.json()
                raw_response = resp_json.get("response", "")

                logger.info("Ollama response received | %.0f ms | len=%d", latency_ms, len(raw_response))

                parsed, ok = parse_vlm_output(raw_response)

                if parsed:
                    return VLMResult(
                        status_cacat         = parsed.get("status_cacat", "UNKNOWN"),
                        jenis_cacat          = parsed.get("jenis_cacat"),
                        probabilitas         = parsed.get("probabilitas", 0.0),
                        alasan_teknis        = parsed.get("alasan_teknis", "-"),
                        dampak_kpi           = parsed.get("dampak_kpi", "-"),
                        rekomendasi_tindakan = parsed.get("rekomendasi_tindakan", "-"),
                        model_used           = self.model,
                        latency_ms           = round(latency_ms, 2),
                        parse_success        = ok,
                        raw_response         = raw_response,
                        error                = None if ok else "JSON parse partial failure",
                    )
                else:
                    last_error = "JSON extraction failed"
                    logger.warning("Attempt %d: JSON parse failed, retrying...", attempt)

            except requests.exceptions.Timeout:
                latency_ms = (time.perf_counter() - t0) * 1000
                last_error = f"Timeout after {self.timeout}s"
                logger.warning("Attempt %d: %s (%.0f ms)", attempt, last_error, latency_ms)

            except requests.exceptions.ConnectionError:
                last_error = f"Cannot connect to Ollama at {self.url}. Make sure Ollama is running."
                logger.error("Attempt %d: %s", attempt, last_error)

            except requests.exceptions.HTTPError as exc:
                last_error = f"HTTP error: {exc}"
                logger.error("Attempt %d: %s", attempt, last_error)

            except Exception as exc:
                last_error = str(exc)
                logger.error("Attempt %d: unexpected error: %s", attempt, exc)

            if attempt < self.max_retries:
                time.sleep(RETRY_DELAY_SEC)

        # All attempts failed
        logger.error("All %d attempts failed. Last error: %s", self.max_retries, last_error)
        return VLMResult(
            status_cacat  = "UNKNOWN",
            model_used    = self.model,
            raw_response  = raw_response,
            parse_success = False,
            error         = last_error,
        )


_default_client: Optional[OllamaClient] = None


def get_default_client(model: str = DEFAULT_MODEL) -> OllamaClient:
    """Singleton client to avoid re-creating connections on each request."""
    global _default_client
    if _default_client is None or _default_client.model != model:
        _default_client = OllamaClient(model=model)
    return _default_client


def _resize_b64_for_vlm(b64_image: str, target: int = VLM_IMAGE_SIZE, quality: int = VLM_JPEG_QUALITY) -> str:
    """Decode base64, resize to target px (letterbox), re-encode to base64 JPEG.
    For large source images (>=512px) like MVTec 1024px, use a larger target (448px)
    to avoid losing micro-defect detail when downsampling to 336px."""
    import base64
    import cv2
    import numpy as np

    try:
        raw = base64.b64decode(b64_image)
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

        if img is None:
            return b64_image

        h, w = img.shape[:2]

        # Adaptive: use higher resolution for large images
        effective_target = target
        if max(h, w) >= 512 and target < 448:
            effective_target = 448   # more detail for fine defects

        if max(h, w) <= effective_target:
            return b64_image

        scale   = effective_target / max(h, w)
        new_w   = int(w * scale)
        new_h   = int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        _, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, quality])
        result = base64.b64encode(buf).decode("utf-8")

        logger.debug(
            "VLM resize: %dx%d -> %dx%d (%.1f KB -> %.1f KB)",
            w, h, new_w, new_h,
            len(raw) / 1024,
            len(buf) / 1024,
        )
        return result

    except Exception as exc:
        logger.warning("_resize_b64_for_vlm failed (%s), using original image.", exc)
        return b64_image


def analyze_image(b64_image: str, model: str = DEFAULT_MODEL, extra_prompt: str = "") -> VLMResult:
    """Analyze one base64 image with VLM (full image path).
    Automatically resizes to VLM_IMAGE_SIZE before sending."""
    b64_image = _resize_b64_for_vlm(b64_image)
    client = get_default_client(model)
    return client.infer(b64_image, extra_prompt)


def analyze_crop_with_context(
    b64_crop: str,
    bbox: tuple,
    component_type: str = "component",
    model: str = DEFAULT_MODEL,
) -> VLMResult:
    """Two-stage pipeline Stage 2: analyze a defect-candidate crop with spatial context.

    Sends a tighter crop to LLaVA instead of the full image, along with a prompt
    that explains the region was flagged by a detector (Grounding DINO / YOLO).
    This reduces LLaVA's tendency to describe background texture instead of the defect.

    Args:
        b64_crop:       base64-encoded crop of the highest-confidence detection box
        bbox:           (x, y, w, h) pixel coordinates of the crop in the original image
        component_type: human-readable component label ("PCB", "Display", etc.)
        model:          Ollama model name

    Returns:
        VLMResult — same schema as analyze_image()
    """
    x, y, w, h = [int(v) for v in bbox]
    context = (
        f"This is a {w}x{h}px crop from a {component_type} component image "
        f"(crop position in original: x={x}, y={y}). "
        "A Stage 1 detection model identified this region as a potential defect candidate "
        "with high confidence. "
        "Focus your analysis exclusively on this cropped region — describe what you see here."
    )
    logger.info(
        "analyze_crop_with_context: bbox=(%d,%d,%d,%d) component=%s model=%s",
        x, y, w, h, component_type, model,
    )
    b64_crop = _resize_b64_for_vlm(b64_crop)
    client   = get_default_client(model)
    return client.infer(b64_crop, context)



def analyze_with_anomaly_context(
    img_bgr,
    cv_result: dict,
    component_type: str = "component",
    model: str = DEFAULT_MODEL,
) -> "VLMResult":
    """Send PatchCore heatmap overlay to VLM with explicit anomaly context.

    Correct approach to combine CV and VLM:
    - PatchCore finds WHERE the anomaly is (spatial heatmap)
    - We draw the heatmap onto the image and tell VLM what was detected
    - VLM focuses on that region to NAME and DESCRIBE the defect

    Args:
        img_bgr:        preprocessed BGR image (numpy array)
        cv_result:      output from patchcore_engine.score() or cv_anomaly.score_image()
        component_type: "PCB", "Display Glass", "Mechanical Housing", etc.
        model:          Ollama model name
    """
    import base64
    import cv2 as _cv2
    import numpy as np

    source        = cv_result.get("source", "cv_anomaly")
    anomaly_score = cv_result.get("anomaly_score", 0.0)

    heatmap_bgr = cv_result.get("heatmap_bgr")
    if heatmap_bgr is not None:
        display_img = heatmap_bgr
        visual_desc = "jet heatmap overlay (red/yellow = high anomaly, blue = normal)"
    else:
        anomaly_mask = cv_result.get("anomaly_mask")
        if anomaly_mask is not None and anomaly_mask.max() > 0:
            out   = img_bgr.copy().astype(np.float32)
            red   = np.zeros_like(out); red[:, :, 2] = 255.0
            blend = out * 0.5 + red * 0.5
            out[anomaly_mask > 0] = blend[anomaly_mask > 0]
            display_img = np.clip(out, 0, 255).astype(np.uint8)
        else:
            display_img = img_bgr
        visual_desc = "red overlay marking anomalous pixels"

    _, buf  = _cv2.imencode(".jpg", display_img, [_cv2.IMWRITE_JPEG_QUALITY, 88])
    b64_img = base64.b64encode(buf).decode("utf-8")
    b64_img = _resize_b64_for_vlm(b64_img)

    score_pct = round(anomaly_score * 100, 1) if anomaly_score <= 1.0 else round(anomaly_score, 2)
    context = (
        f"IMPORTANT: A classical computer vision anomaly detector ({source}) has already "
        f"analyzed this {component_type} image and detected an anomaly "
        f"(anomaly score = {score_pct}, threshold exceeded). "
        f"The image has been modified to show the anomaly location using a {visual_desc}. "
        "The highlighted/colored regions indicate WHERE the anomaly was detected. "
        "\n\nYour task:\n"
        "1. Look at the highlighted region carefully\n"
        "2. Identify WHAT TYPE of defect is visible there "
        "(scratch, crack, contamination, broken wire, gap, missing part, etc.)\n"
        "3. Describe what you specifically see in that area\n"
        "4. Set status_cacat to DEFECT if you see anything abnormal in the highlighted region\n"
        "Trust the anomaly detector - it has confirmed something is abnormal there. "
        "Focus exclusively on the colored/highlighted area."
    )

    logger.info(
        "analyze_with_anomaly_context: source=%s score=%.4f component=%s",
        source, anomaly_score, component_type,
    )

    client = get_default_client(model)
    result = client.infer(b64_img, context)

    if result.status_cacat == "PASS":
        logger.warning(
            "VLM still returned PASS despite explicit anomaly context "
            "(score=%.4f source=%s) - Rule 0 override will catch this.",
            anomaly_score, source,
        )

    return result
def check_ollama_health(url: str = OLLAMA_URL) -> bool:
    """Check whether the Ollama service is active and reachable."""
    try:
        r = requests.get(url.replace("/api/generate", "/api/tags"), timeout=5)
        return r.status_code == 200
    except Exception:
        return False


# CLI Demo
if __name__ == "__main__":
    import sys
    from pathlib import Path

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if not check_ollama_health():
        print("Ollama is not running at http://localhost:11434")
        print("Run: ollama serve  (and ensure the 'llava' model is pulled)")
        sys.exit(1)

    if len(sys.argv) < 2:
        print("Usage: python vlm_engine.py <path_to_image>")
        sys.exit(1)

    sys.path.insert(0, str(Path(__file__).parent))
    from preprocessor import run_pipeline, encode_to_base64

    img_path = sys.argv[1]
    print(f"\nProcessing image: {img_path}")

    prep = run_pipeline(img_path)
    b64  = encode_to_base64(prep["processed"])

    print("Sending to Ollama VLM...")
    result = analyze_image(b64)

    print("\nVLM Inference Result")
    import pprint
    pprint.pprint(result.to_dict())
