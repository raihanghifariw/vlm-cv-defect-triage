"""
Fase 2.1 - Data Augmentation Script
Membuat dataset sintetis cacat produksi dari gambar komponen normal.

Teknik augmentasi yang diimplementasikan:
  1. scratch_overlay     — garis goresan acak (simulasi cacat mekanik)
  2. solder_bridge       — blob putih di antara dua titik (simulasi kelebihan timah)
  3. cold_joint          — spot gelap + tekstur kasar (simulasi sambungan dingin)
  4. contamination_spot  — bercak warna acak (simulasi kontaminasi flux/debu)
  5. component_shift     — geser + rotasi kecil komponen (simulasi misalignment)
  6. brightness_noise    — variasi pencahayaan (simulasi kondisi kamera berbeda)
  7. gaussian_noise      — noise sensor kamera industri

Semua augmentasi menghasilkan:
  - Gambar hasil augmentasi (JPG)
  - Label JSON ground truth (untuk evaluasi Fase 4)
"""

import json
import logging
import random
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR       = Path(__file__).parent.parent
SAMPLE_DIR     = ROOT_DIR / "data" / "raw"          # sebelumnya: sample_images/
AUGMENTED_DIR  = ROOT_DIR / "data" / "augmented"
GT_DIR         = ROOT_DIR / "data" / "ground_truth"

AUGMENTED_DIR.mkdir(parents=True, exist_ok=True)
GT_DIR.mkdir(parents=True, exist_ok=True)

# ── RNG seed untuk reproducibility ───────────────────────────────────────────
RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)
random.seed(RANDOM_SEED)


# ══════════════════════════════════════════════════════════════════════════════
# Teknik Augmentasi Individual
# ══════════════════════════════════════════════════════════════════════════════

def scratch_overlay(img: np.ndarray, n_scratches: int = 3) -> tuple:
    """Tambahkan goresan linear acak. Simulasi cacat: scratch pada PCB/layar/casing."""
    out = img.copy()
    h, w = out.shape[:2]
    scratches_info = []

    for _ in range(n_scratches):
        x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
        length  = int(rng.integers(30, min(w, h) // 2))
        angle   = rng.uniform(0, np.pi)
        x2 = int(x1 + length * np.cos(angle))
        y2 = int(y1 + length * np.sin(angle))
        x2, y2 = np.clip(x2, 0, w - 1), np.clip(y2, 0, h - 1)

        color     = (int(rng.integers(180, 255)),) * 3
        thickness = int(rng.integers(1, 4))
        cv2.line(out, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        scratches_info.append({"start": [x1, y1], "end": [x2, y2], "thickness": thickness})

    meta = {
        "defect_type": "scratch",
        "severity": "MINOR",
        "params": {"n_scratches": n_scratches, "scratches": scratches_info},
    }
    return out, meta


def solder_bridge(img: np.ndarray) -> tuple:
    """Tambahkan blob timah silver. Simulasi: Solder Bridge (kelebihan timah)."""
    out = img.copy()
    h, w = out.shape[:2]

    cx = int(rng.integers(w // 4, 3 * w // 4))
    cy = int(rng.integers(h // 4, 3 * h // 4))
    rx = int(rng.integers(8, 25))
    ry = int(rng.integers(3, 10))

    color_bgr = (
        int(rng.integers(200, 240)),
        int(rng.integers(200, 240)),
        int(rng.integers(200, 240)),
    )
    cv2.ellipse(out, (cx, cy), (rx, ry), angle=int(rng.integers(0, 180)),
                startAngle=0, endAngle=360, color=color_bgr, thickness=-1)
    cv2.ellipse(out, (cx, cy), (rx, ry), angle=int(rng.integers(0, 180)),
                startAngle=0, endAngle=360, color=(255, 255, 255), thickness=1)

    meta = {
        "defect_type": "solder_bridge",
        "severity": "CRITICAL",
        "params": {"center": [cx, cy], "axes": [rx, ry]},
    }
    return out, meta


def cold_joint(img: np.ndarray, n_spots: int = 2) -> tuple:
    """Spot gelap + grain texture. Simulasi: Cold Solder Joint."""
    out = img.copy()
    h, w = out.shape[:2]
    spots = []

    for _ in range(n_spots):
        cx = int(rng.integers(w // 5, 4 * w // 5))
        cy = int(rng.integers(h // 5, 4 * h // 5))
        r  = int(rng.integers(6, 18))

        dark_color = (int(rng.integers(30, 80)),) * 3
        cv2.circle(out, (cx, cy), r, dark_color, -1)

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (cx, cy), r, 255, -1)
        noise = rng.integers(0, 40, size=(h, w, 3), dtype=np.uint8).astype(np.int16)
        out_int = out.astype(np.int16)
        out_int[mask > 0] = np.clip(out_int[mask > 0] + noise[mask > 0], 0, 255)
        out = out_int.astype(np.uint8)

        spots.append({"center": [cx, cy], "radius": r})

    meta = {
        "defect_type": "cold_joint",
        "severity": "MAJOR",
        "params": {"n_spots": n_spots, "spots": spots},
    }
    return out, meta


def contamination_spot(img: np.ndarray, n_spots: int = 2) -> tuple:
    """Bercak warna tidak wajar. Simulasi: kontaminasi flux/debu/sidik jari."""
    out = img.copy()
    h, w = out.shape[:2]
    spots = []

    for _ in range(n_spots):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))
        r  = int(rng.integers(5, 20))

        color_choices = [
            (0, int(rng.integers(100, 180)), int(rng.integers(100, 200))),
            (0, int(rng.integers(100, 200)), 0),
            (int(rng.integers(50, 120)), 0, int(rng.integers(50, 120))),
        ]
        color = random.choice(color_choices)

        overlay = out.copy()
        cv2.circle(overlay, (cx, cy), r, color, -1)
        alpha = rng.uniform(0.4, 0.7)
        cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0, out)
        spots.append({"center": [cx, cy], "radius": r})

    meta = {
        "defect_type": "contamination",
        "severity": "MINOR",
        "params": {"n_spots": n_spots, "spots": spots},
    }
    return out, meta


def component_shift(img: np.ndarray) -> tuple:
    """Geser + rotasi kecil. Simulasi: misalignment kamera/komponen."""
    h, w = img.shape[:2]
    shift_x = int(rng.integers(-15, 15))
    shift_y = int(rng.integers(-15, 15))
    angle   = rng.uniform(-5.0, 5.0)

    M_shift = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    shifted = cv2.warpAffine(img, M_shift, (w, h), borderMode=cv2.BORDER_REPLICATE)

    cx, cy  = w / 2, h / 2
    M_rot   = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    out     = cv2.warpAffine(shifted, M_rot, (w, h), borderMode=cv2.BORDER_REPLICATE)

    meta = {
        "defect_type": "component_shift",
        "severity": "MAJOR",
        "params": {"shift_x": shift_x, "shift_y": shift_y, "angle_deg": round(angle, 2)},
    }
    return out, meta


def brightness_noise(img: np.ndarray) -> tuple:
    """Variasi brightness + contrast global. Simulasi variasi pencahayaan kamera."""
    alpha = rng.uniform(0.7, 1.3)
    beta  = int(rng.integers(-40, 40))
    out   = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    meta  = {
        "defect_type": "brightness_variation",
        "severity": "MINOR",
        "params": {"alpha": round(float(alpha), 3), "beta": beta},
        "note": "Variasi kondisi kamera — bukan cacat produk",
    }
    return out, meta


def gaussian_noise(img: np.ndarray, mean: float = 0, std: float = 15.0) -> tuple:
    """Gaussian noise untuk simulasi sensor kamera industri."""
    noise = rng.normal(mean, std, img.shape).astype(np.float32)
    out   = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    meta  = {
        "defect_type": "sensor_noise",
        "severity": "MINOR",
        "params": {"mean": mean, "std": std},
        "note": "Noise sensor — bukan cacat produk",
    }
    return out, meta


# ── Registry augmentasi ───────────────────────────────────────────────────────
AUGMENTATION_REGISTRY = {
    "scratch":          scratch_overlay,
    "solder_bridge":    solder_bridge,
    "cold_joint":       cold_joint,
    "contamination":    contamination_spot,
    "component_shift":  component_shift,
    "brightness":       brightness_noise,
    "gaussian_noise":   gaussian_noise,
}


# ══════════════════════════════════════════════════════════════════════════════
# Batch Generator
# ══════════════════════════════════════════════════════════════════════════════

def augment_single(
    img: np.ndarray,
    technique: str,
    output_path: Path,
    source_name: str = "unknown",
    jpeg_quality: int = 92,
) -> dict:
    """Jalankan satu teknik augmentasi, simpan gambar + kembalikan GT record."""
    fn = AUGMENTATION_REGISTRY.get(technique)
    if fn is None:
        raise ValueError(f"Teknik augmentasi tidak dikenal: {technique}")

    aug_img, meta = fn(img)
    cv2.imwrite(str(output_path), aug_img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])

    return {
        "filename":    output_path.name,
        "source":      source_name,
        "technique":   technique,
        "defect_type": meta.get("defect_type", technique),
        "severity":    meta.get("severity", "UNKNOWN"),
        "status_cacat": "DEFECT" if meta.get("severity") in ("CRITICAL", "MAJOR", "MINOR") else "PASS",
        "augmentation_params": meta.get("params", {}),
        "note":        meta.get("note", ""),
    }


def _create_synthetic_samples(output_dir: Path, n: int = 5) -> list:
    """
    Buat gambar PCB sintetis sederhana sebagai fallback bila sample_images kosong.
    Grid pad solder di atas latar PCB hijau dengan trace tembaga.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    files = []

    for i in range(n):
        img = np.full((480, 640, 3), (20, 80, 20), dtype=np.uint8)

        for row in range(3, 8):
            for col in range(4, 12):
                cx, cy = col * 55, row * 55
                color = (
                    int(rng.integers(180, 220)),
                    int(rng.integers(180, 220)),
                    int(rng.integers(180, 220)),
                )
                cv2.rectangle(img, (cx - 10, cy - 6), (cx + 10, cy + 6), color, -1)
                cv2.rectangle(img, (cx - 10, cy - 6), (cx + 10, cy + 6), (255, 255, 255), 1)

        for row in range(3, 8):
            y = row * 55
            cv2.line(img, (220, y), (640, y), (0, 140, 200), 1)

        path = output_dir / f"synthetic_pcb_{i:03d}.jpg"
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        files.append(path)
        logger.info("Gambar sintetis dibuat: %s", path.name)

    return files


def _collect_source_images(source_dir: Path) -> list:
    """
    Kumpulkan gambar dari source_dir secara rekursif (termasuk subfolder dataset).
    Kembalikan list Path gambar.
    """
    supported = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    files = []
    for ext in supported:
        files.extend(source_dir.rglob(f"*{ext}"))
        files.extend(source_dir.rglob(f"*{ext.upper()}"))
    # Deduplikasi
    seen = set()
    unique = []
    for f in files:
        if f not in seen:
            seen.add(f)
            unique.append(f)
    return sorted(unique)


def generate_dataset(
    source_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    gt_dir: Optional[Path] = None,
    techniques: Optional[list] = None,
    copies_per_technique: int = 2,
    jpeg_quality: int = 92,
    max_source_images: int = 200,
) -> list:
    """
    Buat dataset augmentasi dari semua gambar di source_dir.

    Args:
        source_dir            : folder gambar asli (default: data/sample_images, rekursif)
        output_dir            : folder output augmented
        gt_dir                : folder ground truth JSON
        techniques            : list nama teknik (default: semua)
        copies_per_technique  : berapa kali setiap teknik diulang per gambar
        jpeg_quality          : kualitas JPEG output
        max_source_images     : batas maks gambar sumber yang diproses

    Returns:
        list of ground truth records
    """
    source_dir = source_dir or SAMPLE_DIR
    output_dir = output_dir or AUGMENTED_DIR
    gt_dir     = gt_dir     or GT_DIR
    techniques = techniques or list(AUGMENTATION_REGISTRY.keys())

    output_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    # Kumpulkan gambar sumber (rekursif — termasuk subfolder deeppcb, nvidia_cosmos_pcb, dll.)
    source_files = _collect_source_images(source_dir)

    if not source_files:
        logger.warning(
            "Tidak ada gambar di %s. Membuat gambar sintetis sebagai fallback...",
            source_dir,
        )
        source_files = _create_synthetic_samples(source_dir)

    # Batasi jumlah sumber
    if len(source_files) > max_source_images:
        logger.info(
            "Jumlah gambar sumber (%d) melebihi batas %d — mengambil sampel acak.",
            len(source_files), max_source_images,
        )
        import random as _rand
        _rand.seed(RANDOM_SEED)
        source_files = _rand.sample(source_files, max_source_images)

    total = len(source_files) * len(techniques) * copies_per_technique
    logger.info(
        "Memulai augmentasi: %d sumber × %d teknik × %d kopian = %d gambar estimasi",
        len(source_files), len(techniques), copies_per_technique, total,
    )

    all_gt_records = []
    count = 0
    t0 = time.perf_counter()

    for src_file in source_files:
        try:
            img = cv2.imread(str(src_file))
            if img is None:
                logger.warning("Gagal membaca: %s — dilewati.", src_file.name)
                continue
        except Exception as exc:
            logger.error("Error membaca %s: %s", src_file.name, exc)
            continue

        for technique in techniques:
            for copy_idx in range(copies_per_technique):
                stem     = src_file.stem
                out_name = f"{stem}__{technique}_{copy_idx:02d}.jpg"
                out_path = output_dir / out_name

                try:
                    gt_record = augment_single(
                        img, technique, out_path,
                        source_name=str(src_file.relative_to(source_dir.parent)
                                        if source_dir.parent in src_file.parents
                                        else src_file.name),
                        jpeg_quality=jpeg_quality,
                    )
                    all_gt_records.append(gt_record)
                    count += 1
                    if count % 50 == 0:
                        logger.info("Progress: %d gambar diproses...", count)
                except Exception as exc:
                    logger.error("Augmentasi gagal [%s / %s]: %s", src_file.name, technique, exc)

    # Simpan ground truth gabungan
    gt_path = gt_dir / "augmented_ground_truth.json"

    def _json_default(obj):
        """Konversi tipe numpy ke tipe Python native agar JSON-serializable."""
        import numpy as np
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(all_gt_records, f, indent=2, ensure_ascii=False, default=_json_default)

    elapsed = time.perf_counter() - t0
    logger.info(
        "Augmentasi selesai: %d gambar | GT: %s | %.1f detik",
        len(all_gt_records), gt_path, elapsed,
    )
    return all_gt_records


# ── CLI Entry Point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [AUGMENT] %(levelname)s - %(message)s",
    )

    print("=" * 65)
    print("  VLM Defect Triage — Data Augmentation (Fase 2.1)")
    print("=" * 65)

    copies = 2
    techs  = None
    max_src = 200
    if "--copies" in sys.argv:
        idx    = sys.argv.index("--copies")
        copies = int(sys.argv[idx + 1])
    if "--techniques" in sys.argv:
        idx   = sys.argv.index("--techniques")
        techs = sys.argv[idx + 1].split(",")
    if "--max-source" in sys.argv:
        idx    = sys.argv.index("--max-source")
        max_src = int(sys.argv[idx + 1])

    source_files = _collect_source_images(SAMPLE_DIR)
    print(f"  Source dir  : {SAMPLE_DIR}")
    print(f"  Output dir  : {AUGMENTED_DIR}")
    print(f"  Teknik      : {techs or 'semua (' + str(len(AUGMENTATION_REGISTRY)) + ' teknik)'}")
    print(f"  Kopian      : {copies}x per gambar")
    print(f"  Gambar src  : {len(source_files)} ditemukan (rekursif)\n")

    records = generate_dataset(
        techniques=techs,
        copies_per_technique=copies,
        max_source_images=max_src,
    )

    print(f"\n  Total gambar dihasilkan : {len(records)}")
    print(f"  GT disimpan             : {GT_DIR / 'augmented_ground_truth.json'}")

    from collections import Counter
    tech_counts = Counter(r["technique"] for r in records)
    sev_counts  = Counter(r["severity"]  for r in records)
    print("\n  Distribusi per teknik:")
    for tech, cnt in sorted(tech_counts.items()):
        print(f"    {tech:<22} : {cnt} gambar")
    print("\n  Distribusi severity:")
    for sev, cnt in sorted(sev_counts.items()):
        print(f"    {sev:<10} : {cnt} gambar")
