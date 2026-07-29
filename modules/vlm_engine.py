"""
Fase 1.3 & 1.4 - VLM Inference Engine + Output Parser
Tanggung jawab:
  - Kirim gambar (base64) ke Ollama local API
  - Inject system prompt Fase 2 secara konsisten
  - Parse response JSON dari VLM secara ketat (regex fallback jika perlu)
  - Retry logic + timeout handling
  - Logging latensi untuk P-95 monitor (Fase 4)
"""

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# ── Konfigurasi ───────────────────────────────────────────────────────────────
OLLAMA_URL       = "http://localhost:11434/api/generate"
DEFAULT_MODEL    = "llava"          # ganti ke "qwen-vl" jika tersedia
REQUEST_TIMEOUT  = 300              # detik — dinaikkan dari 60s (GTX 1650 butuh ~2-3 menit CPU+GPU)
MAX_RETRIES      = 2                # dikurangi dari 3 agar tidak menunggu terlalu lama
RETRY_DELAY_SEC  = 3.0

# ── Konfigurasi gambar untuk VLM ─────────────────────────────────────────────
# LLaVA/CLIP image encoder aslinya bekerja di 336×336.
# Mengirim gambar 640px membuat CPU+GPU extra work tanpa tambah akurasi signifikan.
VLM_IMAGE_SIZE   = 336             # resize gambar sebelum encode ke base64
VLM_JPEG_QUALITY = 85              # kualitas JPEG untuk payload (lebih kecil = lebih cepat transfer)

# ── System Prompt (Fase 2.2) ──────────────────────────────────────────────────
# PENTING: jangan sebut jenis cacat spesifik di contoh (menyebabkan anchoring bias).
# Gunakan placeholder dan beri daftar kemungkinan defect agar model memilih sendiri.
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

# ── Schema validasi output VLM ────────────────────────────────────────────────
REQUIRED_KEYS = {
    "status_cacat", "jenis_cacat", "probabilitas",
    "alasan_teknis", "dampak_kpi", "rekomendasi_tindakan",
}

VALID_STATUS = {"PASS", "DEFECT"}


# ── Data Structures ───────────────────────────────────────────────────────────
@dataclass
class VLMResult:
    """Representasi hasil inferensi VLM yang sudah divalidasi."""
    status_cacat: str           = "UNKNOWN"
    jenis_cacat: Optional[str]  = None
    probabilitas: float         = 0.0
    alasan_teknis: str          = ""
    dampak_kpi: str             = ""
    rekomendasi_tindakan: str   = ""
    # Metadata inferensi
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


# ── Output Parser ─────────────────────────────────────────────────────────────

def _repair_truncated_json(text: str) -> Optional[dict]:
    """
    Coba perbaiki JSON yang terpotong di tengah karena num_predict habis.
    Strategi:
      1. Temukan pembuka '{'
      2. Kumpulkan key:value yang sudah lengkap
      3. Buang field terakhir yang terpotong
      4. Tutup objek dan parse
    """
    start = text.find("{")
    if start == -1:
        return None

    fragment = text[start:]

    # Coba tambah penutup yang hilang dan parse
    for suffix in ["}", '"}', '"}}', '"}}'[::-1]]:
        candidate = fragment.rstrip().rstrip(",") + suffix
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Pendekatan manual: ambil field lengkap satu per satu via regex
    # Format: "key": "value" atau "key": number atau "key": null
    pattern = re.compile(
        r'"([\w_]+)"\s*:\s*("(?:[^"\\]|\\.)*"|null|true|false|-?\d+(?:\.\d+)?)',
        re.DOTALL,
    )
    found = pattern.findall(fragment)
    if len(found) >= 3:   # minimal punya 3 field agar berguna
        rebuilt = "{" + ", ".join(f'"{k}": {v}' for k, v in found) + "}"
        try:
            return json.loads(rebuilt)
        except json.JSONDecodeError:
            pass

    return None


def _extract_json_from_text(text: str) -> Optional[dict]:
    """
    Strategi 4-lapis untuk mengekstrak JSON dari output VLM:
      1. Direct json.loads  — ideal jika VLM patuh
      2. Regex { ... }      — tangkap JSON di dalam teks bebas
      3. Markdown code block
      4. Repair truncated   — JSON terpotong karena num_predict habis
    """
    # Layer 1: Langsung
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Layer 2: Regex block JSON pertama yang ditemukan
    match = re.search(r"\{[\s\S]*?\}", text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Layer 2b: JSON block yang lebih lebar (multi-line greedy)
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

    # Layer 4: Repair JSON terpotong (num_predict habis di tengah)
    repaired = _repair_truncated_json(text)
    if repaired:
        logger.warning("JSON terpotong berhasil di-repair (partial recovery).")
        return repaired

    return None


def _validate_and_normalise(data: dict) -> dict:
    """
    Validasi kunci wajib dan normalisasi tipe data.
    Field yang hilang (misal karena JSON terpotong) diisi nilai default
    daripada raise error — lebih toleran untuk partial recovery.
    """
    # Isi field yang hilang dengan default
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
            logger.warning("Field '%s' tidak ada di output VLM, pakai default.", key)
            data[key] = default_val

    # Normalisasi status_cacat ke uppercase
    data["status_cacat"] = str(data.get("status_cacat", "UNKNOWN")).upper().strip()
    if data["status_cacat"] not in VALID_STATUS:
        logger.warning("status_cacat tidak valid '%s', paksa ke UNKNOWN", data["status_cacat"])
        data["status_cacat"] = "UNKNOWN"

    # Normalisasi probabilitas ke float [0,1]
    try:
        prob = float(data["probabilitas"])
        data["probabilitas"] = max(0.0, min(1.0, prob))
    except (TypeError, ValueError):
        data["probabilitas"] = 0.0

    # Pastikan string fields tidak None atau kosong
    for key in ("alasan_teknis", "dampak_kpi", "rekomendasi_tindakan"):
        if not data.get(key):
            data[key] = "-"

    return data


def parse_vlm_output(raw_text: str) -> tuple[Optional[dict], bool]:
    """
    Parse output mentah VLM.
    Returns: (parsed_dict, parse_success)
    """
    extracted = _extract_json_from_text(raw_text)
    if extracted is None:
        logger.error("Gagal mengekstrak JSON dari output VLM:\n%s", raw_text[:500])
        return None, False

    try:
        validated = _validate_and_normalise(extracted)
        return validated, True
    except ValueError as exc:
        logger.error("Validasi JSON gagal: %s", exc)
        return extracted, False  # kembalikan data apa adanya, tandai gagal


# ── VLM Client ────────────────────────────────────────────────────────────────

class OllamaClient:
    """
    Client HTTP ke Ollama local API.
    Mendukung retry, timeout, dan latensi logging.
    """

    def __init__(
        self,
        url: str = OLLAMA_URL,
        model: str = DEFAULT_MODEL,
        timeout: int = None,          # None → ambil dari REQUEST_TIMEOUT saat infer dipanggil
        max_retries: int = MAX_RETRIES,
    ):
        self.url = url
        self.model = model
        self._timeout = timeout       # None berarti dynamic dari module variable
        self.max_retries = max_retries

    @property
    def timeout(self) -> int:
        """Ambil timeout terkini dari module variable agar sidebar config berlaku."""
        return self._timeout if self._timeout is not None else REQUEST_TIMEOUT

    def _build_payload(self, b64_image: str, extra_prompt: str = "") -> dict:
        prompt = SYSTEM_PROMPT
        if extra_prompt:
            prompt += f"\n\nKonteks tambahan: {extra_prompt}"
        return {
            "model":  self.model,
            "prompt": prompt,
            "images": [b64_image],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.1,   # rendah agar deterministik
                "num_predict": 1536,  # cukup untuk JSON lengkap + prompt lebih panjang
                "num_ctx":     2048,
                "stop":        ["\n\n", "```"],
            },
        }

    def infer(self, b64_image: str, extra_prompt: str = "") -> VLMResult:
        """
        Kirim gambar ke Ollama dan kembalikan VLMResult.
        Lakukan hingga max_retries kali jika terjadi error jaringan/timeout.
        """
        payload = self._build_payload(b64_image, extra_prompt)
        last_error: Optional[str] = None
        raw_response = ""

        for attempt in range(1, self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                logger.info("Mengirim ke Ollama (attempt %d/%d) model=%s", attempt, self.max_retries, self.model)
                resp = requests.post(self.url, json=payload, timeout=self.timeout)
                resp.raise_for_status()
                latency_ms = (time.perf_counter() - t0) * 1000

                resp_json = resp.json()
                raw_response = resp_json.get("response", "")

                logger.info("Ollama response diterima | %.0f ms | len=%d", latency_ms, len(raw_response))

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
                    logger.warning("Attempt %d: gagal parse JSON, retry...", attempt)

            except requests.exceptions.Timeout:
                latency_ms = (time.perf_counter() - t0) * 1000
                last_error = f"Timeout setelah {self.timeout}s"
                logger.warning("Attempt %d: %s (%.0f ms)", attempt, last_error, latency_ms)

            except requests.exceptions.ConnectionError:
                last_error = f"Tidak dapat terhubung ke Ollama di {self.url}. Pastikan Ollama berjalan."
                logger.error("Attempt %d: %s", attempt, last_error)

            except requests.exceptions.HTTPError as exc:
                last_error = f"HTTP error: {exc}"
                logger.error("Attempt %d: %s", attempt, last_error)

            except Exception as exc:
                last_error = str(exc)
                logger.error("Attempt %d: unexpected error: %s", attempt, exc)

            if attempt < self.max_retries:
                time.sleep(RETRY_DELAY_SEC)

        # Semua attempt gagal — kembalikan error result
        logger.error("Semua %d attempt gagal. Error terakhir: %s", self.max_retries, last_error)
        return VLMResult(
            status_cacat  = "UNKNOWN",
            model_used    = self.model,
            raw_response  = raw_response,
            parse_success = False,
            error         = last_error,
        )


# ── Convenience Function ──────────────────────────────────────────────────────

_default_client: Optional[OllamaClient] = None


def get_default_client(model: str = DEFAULT_MODEL) -> OllamaClient:
    """Singleton client agar koneksi tidak dibuat ulang tiap request."""
    global _default_client
    if _default_client is None or _default_client.model != model:
        _default_client = OllamaClient(model=model)
    return _default_client


def _resize_b64_for_vlm(b64_image: str, target: int = VLM_IMAGE_SIZE, quality: int = VLM_JPEG_QUALITY) -> str:
    """
    Decode base64 → resize ke target px (letterbox) → encode ulang ke base64 JPEG.

    Untuk gambar sumber besar (≥512px) seperti MVTec 1024px, pakai target lebih besar
    (448px) agar detail cacat mikro tidak hilang saat down-sample ke 336px.
    """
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

        # Adaptif: gambar besar pakai resolusi lebih tinggi ke VLM
        effective_target = target
        if max(h, w) >= 512 and target < 448:
            effective_target = 448   # lebih banyak detail untuk defect halus

        if max(h, w) <= effective_target:
            return b64_image

        scale   = effective_target / max(h, w)
        new_w   = int(w * scale)
        new_h   = int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        _, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, quality])
        result = base64.b64encode(buf).decode("utf-8")

        logger.debug(
            "VLM resize: %dx%d → %dx%d (%.1f KB → %.1f KB)",
            w, h, new_w, new_h,
            len(raw) / 1024,
            len(buf) / 1024,
        )
        return result

    except Exception as exc:
        logger.warning("_resize_b64_for_vlm gagal (%s), pakai gambar asli.", exc)
        return b64_image


def analyze_image(b64_image: str, model: str = DEFAULT_MODEL, extra_prompt: str = "") -> VLMResult:
    """
    Entry point utama: analisis satu gambar base64 dengan VLM.
    Otomatis me-resize gambar ke VLM_IMAGE_SIZE (336px) sebelum dikirim
    agar inference lebih cepat di hardware terbatas (GTX 1650 / CPU).
    """
    b64_image = _resize_b64_for_vlm(b64_image)
    client = get_default_client(model)
    result = client.infer(b64_image, extra_prompt)
    return result


def check_ollama_health(url: str = OLLAMA_URL) -> bool:
    """Cek apakah Ollama service aktif dan dapat diakses."""
    try:
        r = requests.get(url.replace("/api/generate", "/api/tags"), timeout=5)
        return r.status_code == 200
    except Exception:
        return False


# ── CLI Demo ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    from pathlib import Path

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Cek health Ollama
    if not check_ollama_health():
        print("⚠  Ollama tidak aktif di http://localhost:11434")
        print("   Jalankan: ollama serve  (dan pastikan model 'llava' sudah di-pull)")
        sys.exit(1)

    if len(sys.argv) < 2:
        print("Usage: python vlm_engine.py <path_to_image>")
        sys.exit(1)

    # Import preprocessor untuk pipeline lengkap
    sys.path.insert(0, str(Path(__file__).parent))
    from preprocessor import run_pipeline, encode_to_base64

    img_path = sys.argv[1]
    print(f"\nMemproses gambar: {img_path}")

    prep = run_pipeline(img_path)
    b64  = encode_to_base64(prep["processed"])

    print("Mengirim ke Ollama VLM...")
    result = analyze_image(b64)

    print("\n── Hasil VLM Inference ──────────────────────────────")
    import pprint
    pprint.pprint(result.to_dict())
