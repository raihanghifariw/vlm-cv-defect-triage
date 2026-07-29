"""
Fase 1.2 - Pre-processing Layer (OpenCV)
Tahapan:
  1. Auto-crop AOI (Area of Interest) via contour detection
  2. Histogram Equalization (CLAHE) — standarisasi pencahayaan
  3. Gaussian Blur — reduksi noise mesin
  4. (Opsional) Canny Edge Map — bantu VLM fokus pada tepi komponen

Output: dict berisi gambar yang sudah diproses + metadata diagnostik
"""

import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── Konfigurasi default preprocessing ────────────────────────────────────────
DEFAULT_CONFIG = {
    # Gaussian Blur
    "blur_kernel": (3, 3),
    "blur_sigma": 0,
    # CLAHE (Contrast Limited Adaptive Histogram Equalization)
    "clahe_clip_limit": 2.0,
    "clahe_tile_grid": (8, 8),
    # Auto-crop AOI
    "aoi_enabled": True,
    "aoi_padding_px": 20,       # padding di sekitar bounding box
    "aoi_min_area_ratio": 0.05, # minimal luas contour = 5% dari total frame
    # Output
    "target_size": (640, 640),  # resize sebelum dikirim ke VLM
    "jpeg_quality": 90,
}


# ── Core Functions ────────────────────────────────────────────────────────────

def load_image(source) -> np.ndarray:
    """
    Muat gambar dari path file (str/Path) atau bytes mentah.
    Returns BGR ndarray.
    """
    if isinstance(source, (str, Path)):
        img = cv2.imread(str(source))
        if img is None:
            raise ValueError(f"Gagal membaca gambar: {source}")
        return img
    elif isinstance(source, (bytes, bytearray)):
        arr = np.frombuffer(source, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Gagal mendecode bytes gambar.")
        return img
    elif isinstance(source, np.ndarray):
        return source.copy()
    else:
        raise TypeError(f"Tipe sumber tidak didukung: {type(source)}")


def reduce_noise(img: np.ndarray, kernel: tuple = (3, 3), sigma: int = 0) -> np.ndarray:
    """
    Gaussian Blur untuk meredam noise sensor kamera industri.
    Kernel ganjil (3,3) cukup untuk noise ringan; naikkan ke (5,5) jika berat.
    """
    return cv2.GaussianBlur(img, kernel, sigma)


def equalize_lighting(img: np.ndarray, clip_limit: float = 2.0, tile_grid: tuple = (8, 8)) -> np.ndarray:
    """
    CLAHE pada channel L (LAB color space) — lebih baik dari histogram
    equalization global karena mempertahankan detail lokal komponen.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_eq = clahe.apply(l_ch)

    lab_eq = cv2.merge([l_eq, a_ch, b_ch])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


def auto_crop_aoi(
    img: np.ndarray,
    padding: int = 20,
    min_area_ratio: float = 0.05,
) -> tuple[np.ndarray, Optional[tuple]]:
    """
    Deteksi AOI via contour terbesar pada grayscale + threshold.
    Fallback: jika Otsu gagal (gambar tekstur homogen), gunakan
    saliency-based crop dengan mencari area dengan variance tertinggi.
    """
    h, w = img.shape[:2]
    total_area = h * w

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Otsu thresholding untuk segmentasi komponen dari background
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Morfologi: tutup lubang kecil
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_contour = None
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) / total_area >= min_area_ratio:
            valid_contour = largest

    if valid_contour is not None:
        x, y, cw, ch = cv2.boundingRect(valid_contour)
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(w, x + cw + padding)
        y2 = min(h, y + ch + padding)
        cropped = img[y1:y2, x1:x2]
        bbox = (x1, y1, x2 - x1, y2 - y1)
        logger.debug("auto_crop_aoi: contour bbox=%s", bbox)
        return cropped, bbox

    # ── Fallback: variance-based saliency crop ────────────────────────────────
    # Gambar tekstur homogen (MVTec grid, fabric, dll) — cacat biasanya
    # berupa anomali lokal. Cari patch 50% terkecil dengan variance tertinggi.
    logger.debug("auto_crop_aoi: Otsu gagal, pakai variance-based crop")

    tile_h, tile_w = h // 3, w // 3
    best_var, best_r, best_c = -1, 0, 0
    for r in range(3):
        for c in range(3):
            patch = gray[r*tile_h:(r+1)*tile_h, c*tile_w:(c+1)*tile_w]
            var = float(np.var(patch))
            if var > best_var:
                best_var, best_r, best_c = var, r, c

    # Ambil area 2/3 frame berpusat pada tile dengan variance tertinggi
    cy = best_r * tile_h + tile_h // 2
    cx = best_c * tile_w + tile_w // 2
    half_h, half_w = int(h * 0.4), int(w * 0.4)
    y1 = max(0, cy - half_h)
    y2 = min(h, cy + half_h)
    x1 = max(0, cx - half_w)
    x2 = min(w, cx + half_w)

    cropped = img[y1:y2, x1:x2]
    bbox    = (x1, y1, x2 - x1, y2 - y1)
    logger.debug("auto_crop_aoi: variance-crop bbox=%s (tile=%d,%d var=%.1f)",
                 bbox, best_r, best_c, best_var)
    return cropped, bbox


def resize_for_vlm(img: np.ndarray, target: tuple = (640, 640)) -> np.ndarray:
    """Resize dengan letterbox agar aspek rasio terjaga."""
    th, tw = target
    h, w = img.shape[:2]
    scale = min(tw / w, th / h)
    new_w, new_h = int(w * scale), int(h * scale)

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    pad_x = (tw - new_w) // 2
    pad_y = (th - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas


def generate_edge_map(img: np.ndarray) -> np.ndarray:
    """
    Canny edge map — representasi tambahan untuk membantu VLM mengenali
    batas-batas fisik solder pad, via, dan komponen SMD.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, threshold1=50, threshold2=150)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)  # kembalikan sebagai BGR 3-ch


# ── Pipeline Utama ────────────────────────────────────────────────────────────

def run_pipeline(source, config: Optional[dict] = None) -> dict:
    """
    Jalankan seluruh tahap preprocessing secara berurutan.

    Args:
        source : path file, bytes, atau ndarray BGR
        config : override DEFAULT_CONFIG (partial OK)

    Returns dict:
        {
          "original"      : ndarray BGR original,
          "processed"     : ndarray BGR siap VLM,
          "edge_map"      : ndarray BGR edge map,
          "bbox_aoi"      : tuple(x,y,w,h) atau None,
          "shape_in"      : (H, W),
          "shape_out"     : (H, W),
          "processing_ms" : float,
        }
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    t0 = time.perf_counter()

    # 1. Load
    original = load_image(source)
    img = original.copy()

    # 2. Noise reduction
    img = reduce_noise(img, kernel=cfg["blur_kernel"], sigma=cfg["blur_sigma"])

    # 3. Lighting normalization
    img = equalize_lighting(img, clip_limit=cfg["clahe_clip_limit"], tile_grid=cfg["clahe_tile_grid"])

    # 4. Auto-crop AOI
    bbox = None
    if cfg["aoi_enabled"]:
        img, bbox = auto_crop_aoi(img, padding=cfg["aoi_padding_px"], min_area_ratio=cfg["aoi_min_area_ratio"])

    # 5. Resize
    shape_before_resize = img.shape[:2]
    img = resize_for_vlm(img, target=cfg["target_size"])

    # 6. Edge map
    edge_map = generate_edge_map(img)

    elapsed_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "Preprocessing selesai: %s → %s | bbox=%s | %.1f ms",
        original.shape[:2],
        img.shape[:2],
        bbox,
        elapsed_ms,
    )

    return {
        "original": original,
        "processed": img,
        "edge_map": edge_map,
        "bbox_aoi": bbox,
        "shape_in": original.shape[:2],
        "shape_out": img.shape[:2],
        "processing_ms": round(elapsed_ms, 2),
    }


def encode_to_base64(img: np.ndarray, quality: int = 90) -> str:
    """Encode ndarray BGR ke base64 JPEG string (siap untuk payload Ollama)."""
    import base64
    _, buffer = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buffer).decode("utf-8")


# ── CLI Demo ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)s %(message)s")

    if len(sys.argv) < 2:
        print("Usage: python preprocessor.py <path_to_image>")
        sys.exit(1)

    img_path = sys.argv[1]
    result = run_pipeline(img_path)

    print("\n── Hasil Preprocessing ──────────────────────────")
    print(f"  Input shape  : {result['shape_in']}")
    print(f"  Output shape : {result['shape_out']}")
    print(f"  AOI bbox     : {result['bbox_aoi']}")
    print(f"  Waktu proses : {result['processing_ms']} ms")

    # Simpan preview
    out_dir = Path(img_path).parent
    cv2.imwrite(str(out_dir / "preview_processed.jpg"), result["processed"])
    cv2.imwrite(str(out_dir / "preview_edges.jpg"), result["edge_map"])
    print(f"\n  Preview disimpan di: {out_dir}")
