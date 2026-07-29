"""
Dataset Manager — VLM Defect Triage
=====================================
Download + reorganisasi ke taksonomi MANUFACTURING DEFECTS (Smartphone Assembly):

MANUFACTURING_DEFECTS/
  1_PCB_Solder/
    solder_bridge/          ← DeepPCB (sudah ada) + MVTec transistor bent_lead
    missing_misaligned/     ← MVTec transistor misplaced/damaged_case + NVIDIA Missing
    cold_solder_joint/      ← Soldering-V3 (sudah ada) + MVTec transistor cut_lead
  2_Display_Glass/
    surface_scratch/        ← NEU-CLS scratch + MVTec screw scratch_head/neck
    dust_bubble/            ← MVTec grid glue/contamination + synthetic
    edge_crack/             ← KolektorSDD micro-cracks
  3_Mechanical_Housing/
    missing_screw/          ← MVTec screw manipulated_front/thread
    gap_seam_defect/        ← MVTec metal_nut flip/bent + NEU patches
    misaligned_connector/   ← MVTec cable bent_wire/missing_cable/cable_swap

Sumber:
  - DeepPCB      : sudah ada di data/raw/deeppcb/
  - NVIDIA Cosmos: sudah ada di data/raw/nvidia_cosmos_pcb/
  - Soldering V3 : sudah ada di data/raw/soldering_v3/
  - MVTec AD     : Voxel51/mvtec-ad (HF, CC-BY-NC-SA-4.0)
  - KolektorSDD  : Voxel51/Kolektor_Surface_Defect (HF)
  - NEU-CLS      : synthetic (OpenCV) — NEU resmi butuh registrasi

Jalankan:
  python dataset_manager.py              # download + reorganisasi semua
  python dataset_manager.py --dry-run    # preview tanpa download
  python dataset_manager.py --skip-download  # reorganisasi saja (sudah download)
"""

import argparse
import json
import logging
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import requests

# ── Setup ─────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).parent
DATA      = ROOT / "data"
RAW       = DATA / "raw"
MFG       = DATA / "MANUFACTURING_DEFECTS"
GT_DIR    = DATA / "ground_truth"
LOG_DIR   = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [MGR] %(levelname)s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / "dataset_manager.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

HEADERS   = {"User-Agent": "vlm-defect-triage/1.0"}
TIMEOUT   = 30
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# ══════════════════════════════════════════════════════════════════════════════
# TAKSONOMI — mapping dataset sumber → folder tujuan
# ══════════════════════════════════════════════════════════════════════════════

TAXONOMY = {
    "1_PCB_Solder": {
        "solder_bridge": {
            "defect_class": "Solder Bridge",
            "kpi_impact": "Short circuit, FPY drop, RMA increase",
            "mvtec_filter": [("transistor", "bent_lead")],
            "existing_dirs": ["deeppcb"],
            "existing_pattern": "*_test.jpg",
            "limit": 30,
        },
        "missing_misaligned": {
            "defect_class": "Missing / Misaligned Component",
            "kpi_impact": "Open circuit, functional test failure",
            "mvtec_filter": [
                ("transistor", "misplaced"),
                ("transistor", "damaged_case"),
            ],
            "existing_dirs": ["nvidia_cosmos_pcb"],
            "existing_pattern": "*Missing*.jpg",
            "limit": 30,
        },
        "cold_solder_joint": {
            "defect_class": "Cold Solder Joint",
            "kpi_impact": "Intermittent failure, FPY drop",
            "mvtec_filter": [("transistor", "cut_lead")],
            "existing_dirs": ["soldering_v3"],
            "existing_pattern": "*.jpg",
            "limit": 30,
        },
    },
    "2_Display_Glass": {
        "surface_scratch": {
            "defect_class": "Surface Scratch",
            "kpi_impact": "Cosmetic reject, customer return",
            "mvtec_filter": [
                ("screw", "scratch_head"),
                ("screw", "scratch_neck"),
            ],
            "existing_dirs": [],
            "neu_class": "scratches",
            "limit": 30,
        },
        "dust_bubble": {
            "defect_class": "Dust / Bubble Trapped",
            "kpi_impact": "Display lamination reject",
            "mvtec_filter": [
                ("grid", "glue"),
                ("grid", "metal_contamination"),
            ],
            "existing_dirs": [],
            "neu_class": "inclusion",
            "limit": 30,
        },
        "edge_crack": {
            "defect_class": "Edge Crack",
            "kpi_impact": "Glass panel structural failure",
            "mvtec_filter": [("grid", "broken")],
            "existing_dirs": [],
            "kolektor": True,
            "limit": 30,
        },
    },
    "3_Mechanical_Housing": {
        "missing_screw": {
            "defect_class": "Missing Screw",
            "kpi_impact": "Assembly integrity failure",
            "mvtec_filter": [
                ("screw", "manipulated_front"),
                ("screw", "thread_top"),
            ],
            "existing_dirs": [],
            "neu_class": "crazing",
            "limit": 30,
        },
        "gap_seam_defect": {
            "defect_class": "Gap / Seam Defect",
            "kpi_impact": "IP rating failure, aesthetic reject",
            "mvtec_filter": [
                ("metal_nut", "flip"),
                ("metal_nut", "bent"),
            ],
            "existing_dirs": [],
            "neu_class": "patches",
            "limit": 30,
        },
        "misaligned_connector": {
            "defect_class": "Misaligned Connector",
            "kpi_impact": "Functional failure, rework required",
            "mvtec_filter": [
                ("cable", "bent_wire"),
                ("cable", "missing_cable"),
                ("cable", "cable_swap"),
            ],
            "existing_dirs": [],
            "limit": 30,
        },
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# UTILITY
# ══════════════════════════════════════════════════════════════════════════════

def dl(url: str, dest: Path, retries: int = 3) -> bool:
    """Download satu file. Return True jika sukses."""
    if dest.exists() and dest.stat().st_size > 1024:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, headers=HEADERS, timeout=TIMEOUT, stream=True)
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(8192):
                    f.write(chunk)
            return True
        except Exception as exc:
            logger.warning("  attempt %d/%d gagal [%s]: %s", attempt, retries, dest.name, exc)
            if attempt < retries:
                time.sleep(2 ** attempt)
    return False


def copy_to(src: Path, dest_dir: Path, new_name: str = None) -> Path:
    """Salin file ke direktori tujuan."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / (new_name or src.name)
    if not dest.exists():
        shutil.copy2(src, dest)
    return dest


# ══════════════════════════════════════════════════════════════════════════════
# SOURCE 1: MVTec AD (Voxel51/mvtec-ad — HuggingFace)
# ══════════════════════════════════════════════════════════════════════════════

HF_MVTEC  = "https://huggingface.co/datasets/Voxel51/mvtec-ad/resolve/main"
HF_KOLEKTOR = "https://huggingface.co/datasets/Voxel51/Kolektor_Surface_Defect/resolve/main"


def load_mvtec_index() -> list:
    """Download dan parse samples.json dari MVTec AD."""
    cache = RAW / "_mvtec_samples.json"
    if cache.exists():
        with open(cache, encoding="utf-8") as f:
            return json.load(f)["samples"]
    logger.info("Mengunduh MVTec AD index (samples.json ~800KB)...")
    r = requests.get(f"{HF_MVTEC}/samples.json", headers=HEADERS, timeout=60)
    r.raise_for_status()
    data = r.json()
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data["samples"]


def download_mvtec_subset(samples: list, filters: list, dest_dir: Path,
                           limit: int, dry: bool) -> list:
    """
    Download gambar MVTec untuk kombinasi (category, defect) yang diminta.
    filters: list of (category_label, defect_label)
    """
    matched = [
        s for s in samples
        if any(
            s["category"]["label"] == cat and s["defect"]["label"] == defect
            for cat, defect in filters
        )
    ]
    random.shuffle(matched)
    matched = matched[:limit]

    records = []
    for s in matched:
        filepath = s["filepath"]          # e.g. "data/data_2/002-4.png"
        url  = f"{HF_MVTEC}/{filepath}"
        fname = (
            f"mvtec_{s['category']['label']}_{s['defect']['label']}_"
            f"{Path(filepath).name}"
        )
        dest = dest_dir / fname
        logger.debug("  MVTec: %s", fname)
        ok = True if dry else dl(url, dest)
        if ok:
            records.append({
                "filename": fname,
                "source": "MVTec_AD",
                "dataset_source": "Voxel51/mvtec-ad",
                "original_path": filepath,
                "mvtec_category": s["category"]["label"],
                "mvtec_defect": s["defect"]["label"],
                "license": "CC-BY-NC-SA-4.0 (non-commercial)",
            })
    return records


# ══════════════════════════════════════════════════════════════════════════════
# SOURCE 2: KolektorSDD (Voxel51/Kolektor_Surface_Defect — HuggingFace)
# ══════════════════════════════════════════════════════════════════════════════

def load_kolektor_index() -> list:
    """List file gambar KolektorSDD dari HF API."""
    cache = RAW / "_kolektor_files.json"
    if cache.exists():
        with open(cache, encoding="utf-8") as f:
            return json.load(f)
    logger.info("Mengambil index KolektorSDD dari HF API...")
    r = requests.get("https://huggingface.co/api/datasets/Voxel51/Kolektor_Surface_Defect",
                     headers=HEADERS, timeout=15)
    r.raise_for_status()
    siblings = r.json().get("siblings", [])
    imgs = [s["rfilename"] for s in siblings
            if s["rfilename"].startswith("data/") and s["rfilename"].endswith(".jpg")]
    with open(cache, "w") as f:
        json.dump(imgs, f)
    return imgs


def download_kolektor(dest_dir: Path, limit: int, dry: bool) -> list:
    """
    Download gambar KolektorSDD.
    Pola nama: PartX.jpg = normal, PartX-N.jpg = patch (kemungkinan defect).
    """
    all_files = load_kolektor_index()
    # Pisah: file dengan suffix angka = potensial defect area
    defect_files = [f for f in all_files if "-" in Path(f).stem]
    normal_files = [f for f in all_files if "-" not in Path(f).stem]

    logger.info("  KolektorSDD: %d defect patches, %d normal images",
                len(defect_files), len(normal_files))

    random.shuffle(defect_files)
    selected = defect_files[:limit]

    records = []
    for rfile in selected:
        url   = f"{HF_KOLEKTOR}/{rfile}"
        fname = f"kolektor_{Path(rfile).name}"
        dest  = dest_dir / fname
        ok    = True if dry else dl(url, dest)
        if ok:
            records.append({
                "filename": fname,
                "source": "KolektorSDD",
                "dataset_source": "Voxel51/Kolektor_Surface_Defect",
                "original_path": rfile,
                "license": "Research only (Kolektor)",
            })
    return records


# ══════════════════════════════════════════════════════════════════════════════
# SOURCE 3: NEU-CLS Synthetic (OpenCV)
# NEU resmi butuh registrasi di http://faculty.neu.edu.cn
# Kita generate gambar sintetis yang visual mirip 6 defect class NEU
# ══════════════════════════════════════════════════════════════════════════════

RNG = np.random.default_rng(RANDOM_SEED)


def _neu_crazing(size=200) -> np.ndarray:
    """Jaringan retakan halus — mirip crazing pada permukaan logam."""
    img = np.full((size, size), 160, dtype=np.uint8)
    img = img + RNG.integers(-10, 10, img.shape).astype(np.int16).clip(0, 255).astype(np.uint8)
    for _ in range(RNG.integers(8, 20)):
        x1, y1 = RNG.integers(0, size, 2)
        length = RNG.integers(20, 80)
        angle  = RNG.uniform(0, np.pi * 2)
        x2 = int(x1 + length * np.cos(angle))
        y2 = int(y1 + length * np.sin(angle))
        cv2.line(img, (x1, y1), (np.clip(x2,0,size-1), np.clip(y2,0,size-1)),
                 int(RNG.integers(40, 90)), 1)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _neu_inclusion(size=200) -> np.ndarray:
    """Titik-titik inklusi gelap — mirip inclusion/dust."""
    img = np.full((size, size), 155, dtype=np.uint8)
    noise = RNG.integers(-8, 8, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for _ in range(RNG.integers(3, 10)):
        cx, cy = RNG.integers(20, size-20, 2)
        r = RNG.integers(3, 12)
        cv2.circle(img, (cx, cy), r, int(RNG.integers(30, 70)), -1)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _neu_patches(size=200) -> np.ndarray:
    """Patch area terang/gelap — mirip rolled-in patches."""
    img = np.full((size, size), 150, dtype=np.uint8)
    for _ in range(RNG.integers(2, 6)):
        x, y = RNG.integers(0, size-60, 2)
        w, h = RNG.integers(20, 60, 2)
        bright = int(RNG.choice([RNG.integers(200, 240), RNG.integers(50, 90)]))
        cv2.rectangle(img, (x, y), (x+w, y+h), bright, -1)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _neu_pitted(size=200) -> np.ndarray:
    """Permukaan berbintik-bintik — mirip pitted surface."""
    img = np.full((size, size), 145, dtype=np.uint8)
    for _ in range(RNG.integers(15, 40)):
        cx, cy = RNG.integers(5, size-5, 2)
        r = RNG.integers(2, 8)
        cv2.circle(img, (cx, cy), r, int(RNG.integers(60, 110)), -1)
        cv2.circle(img, (cx, cy), r+1, int(RNG.integers(170, 210)), 1)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _neu_rolled(size=200) -> np.ndarray:
    """Garis-garis horizontal — mirip rolled-in scale."""
    img = np.full((size, size), 140, dtype=np.uint8)
    for _ in range(RNG.integers(5, 15)):
        y = RNG.integers(0, size)
        thickness = RNG.integers(2, 8)
        color = int(RNG.integers(60, 110))
        cv2.line(img, (0, y), (size-1, y+RNG.integers(-3,3)), color, thickness)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _neu_scratch(size=200) -> np.ndarray:
    """Goresan linear tegas — mirip scratch."""
    img = np.full((size, size), 148, dtype=np.uint8)
    noise = RNG.integers(-6, 6, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for _ in range(RNG.integers(1, 4)):
        x1, y1 = RNG.integers(0, size//4), RNG.integers(0, size)
        x2, y2 = RNG.integers(3*size//4, size), RNG.integers(0, size)
        cv2.line(img, (x1, y1), (x2, y2), int(RNG.integers(30, 70)),
                 RNG.integers(1, 3))
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


NEU_GENERATORS = {
    "crazing":   _neu_crazing,
    "inclusion": _neu_inclusion,
    "patches":   _neu_patches,
    "pitted":    _neu_pitted,
    "rolled":    _neu_rolled,
    "scratches": _neu_scratch,
}


def generate_neu_synthetic(neu_class: str, dest_dir: Path, n: int = 20,
                            dry: bool = False) -> list:
    """Generate n gambar sintetis bergaya NEU-CLS untuk satu defect class."""
    gen_fn = NEU_GENERATORS.get(neu_class)
    if gen_fn is None:
        logger.warning("NEU class tidak dikenal: %s", neu_class)
        return []

    dest_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(n):
        fname = f"neu_synthetic_{neu_class}_{i:03d}.jpg"
        dest  = dest_dir / fname
        if not dry:
            img = gen_fn(size=200)
            cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        records.append({
            "filename": fname,
            "source": "NEU_Synthetic",
            "dataset_source": "synthetic_opencv",
            "neu_class": neu_class,
            "note": "Synthetic image mimicking NEU-CLS visual patterns (NEU official requires registration)",
            "license": "Public domain (synthetic)",
        })
    logger.info("  NEU synthetic '%s': %d gambar", neu_class, n)
    return records


# ══════════════════════════════════════════════════════════════════════════════
# REORGANISASI — copy existing raw data ke taksonomi
# ══════════════════════════════════════════════════════════════════════════════

def collect_existing(existing_dirs: list, pattern: str, limit: int) -> list:
    """Kumpulkan gambar dari direktori existing di data/raw/."""
    found = []
    for d in existing_dirs:
        src_dir = RAW / d
        if not src_dir.exists():
            continue
        imgs = list(src_dir.glob(pattern))
        if not imgs:
            imgs = list(src_dir.rglob("*.jpg")) + list(src_dir.rglob("*.png"))
        random.shuffle(imgs)
        found.extend(imgs[:limit])
    return found[:limit]


def build_taxonomy_structure(dry: bool = False):
    """Buat direktori taksonomi."""
    for cat_key, defects in TAXONOMY.items():
        for defect_key in defects:
            d = MFG / cat_key / defect_key
            if not dry:
                d.mkdir(parents=True, exist_ok=True)
    logger.info("Struktur direktori taksonomi dibuat.")


# ══════════════════════════════════════════════════════════════════════════════
# GROUND TRUTH BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def save_taxonomy_gt(all_records: dict):
    """Simpan ground truth JSON terstruktur per kategori."""
    flat   = []
    by_cat = defaultdict(list)

    for cat_key, defect_records in all_records.items():
        for defect_key, records in defect_records.items():
            cfg = TAXONOMY[cat_key][defect_key]
            for r in records:
                r.update({
                    "taxonomy_category": cat_key,
                    "taxonomy_defect": defect_key,
                    "defect_class": cfg["defect_class"],
                    "kpi_impact": cfg["kpi_impact"],
                    "status_cacat": "DEFECT",
                })
                flat.append(r)
                by_cat[cat_key].append(r)

    # Simpan flat
    flat_path = GT_DIR / "taxonomy_ground_truth.json"
    with open(flat_path, "w", encoding="utf-8") as f:
        json.dump(flat, f, indent=2, ensure_ascii=False)
    logger.info("GT flat: %s (%d records)", flat_path.name, len(flat))

    # Simpan per kategori
    for cat_key, records in by_cat.items():
        p = GT_DIR / f"gt_{cat_key}.json"
        with open(p, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)

    return flat


# ══════════════════════════════════════════════════════════════════════════════
# README per folder
# ══════════════════════════════════════════════════════════════════════════════

CAT_READMES = {
    "1_PCB_Solder": """\
Kategori: PCB & Solder (SMT Line)
===================================
Berisi gambar cacat pada proses Surface Mount Technology (SMT).
Target komponen: IC, Resistor, Kapasitor, Transistor.

Sub-folder:
  solder_bridge/       — Timah menyambung antar-pin yang berdekatan
  missing_misaligned/  — Komponen tidak terpasang atau bergeser dari pad
  cold_solder_joint/   — Timah tidak meleleh sempurna (sambungan retak/kering)

Sumber dataset: DeepPCB (GitHub), NVIDIA Cosmos PCB (HF), MVTec AD transistor
""",
    "2_Display_Glass": """\
Kategori: Display & Glass (Module Assembly)
============================================
Berisi gambar cacat pada panel layar dan proses laminasi kaca.
Target: Layar OLED/LCD, kaca pelindung, proses OCA bonding.

Sub-folder:
  surface_scratch/  — Goresan linear pada permukaan panel
  dust_bubble/      — Partikel debu atau gelembung udara terperangkap di laminasi
  edge_crack/       — Retakan mikro pada sudut atau tepi panel kaca

Sumber dataset: NEU-CLS synthetic (OpenCV), MVTec AD screw/grid, KolektorSDD
""",
    "3_Mechanical_Housing": """\
Kategori: Mechanical & Housing (Final Assembly)
================================================
Berisi gambar cacat pada perakitan mekanikal dan housing perangkat.
Target: Baut, casing plastik/logam, konektor fleksibel, ribbon cable.

Sub-folder:
  missing_screw/        — Baut tidak terpasang atau terdeteksi posisi salah
  gap_seam_defect/      — Celah antar-casing melebihi toleransi
  misaligned_connector/ — Kabel fleksibel/ribbon tidak masuk soket dengan benar

Sumber dataset: MVTec AD screw/metal_nut/cable, NEU-CLS synthetic
""",
}


def write_readmes(dry: bool):
    """Tulis README.txt di setiap folder taksonomi."""
    # Root MANUFACTURING_DEFECTS
    root_readme = """\
MANUFACTURING DEFECTS — Smartphone Assembly Inspection Dataset
===============================================================
Struktur:
  1_PCB_Solder/         ← Cacat solder & komponen PCB (SMT Line)
  2_Display_Glass/      ← Cacat panel layar & kaca (Module Assembly)
  3_Mechanical_Housing/ ← Cacat mekanikal & housing (Final Assembly)

Setiap sub-folder berisi gambar berlabel untuk digunakan sebagai:
  - Input test VLM Defect Triage (upload ke app.py atau watchdog_inbox/)
  - Dataset evaluasi (evaluate.py --gt data/ground_truth/taxonomy_ground_truth.json)

Lisensi dataset:
  MVTec AD    : CC-BY-NC-SA-4.0 (non-commercial research only)
  KolektorSDD : Research only
  Synthetic   : Public domain
  DeepPCB     : Research only

Dibuat oleh: dataset_manager.py
"""
    if not dry:
        MFG.mkdir(parents=True, exist_ok=True)
        (MFG / "README.txt").write_text(root_readme, encoding="utf-8")
    for cat_key, content in CAT_READMES.items():
        p = MFG / cat_key / "README.txt"
        if not dry:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")


# ══════════════════════════════════════════════════════════════════════════════
# MASTER PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run(dry: bool = False, skip_download: bool = False):
    mode = "[DRY RUN]" if dry else "[EKSEKUSI]"
    print(f"\n{'='*65}")
    print(f"  Dataset Manager — VLM Defect Triage  {mode}")
    print(f"{'='*65}\n")

    build_taxonomy_structure(dry)
    write_readmes(dry)

    # Load MVTec index sekali
    mvtec_samples = [] if skip_download else load_mvtec_index()
    logger.info("MVTec index: %d samples", len(mvtec_samples))

    all_records = defaultdict(lambda: defaultdict(list))
    totals = defaultdict(int)

    for cat_key, defects in TAXONOMY.items():
        logger.info("\n── %s ──────────────────────────", cat_key)

        for defect_key, cfg in defects.items():
            dest_dir = MFG / cat_key / defect_key
            logger.info("  [%s/%s]", cat_key, defect_key)
            records = []
            limit   = cfg["limit"]

            # ── 1. Existing raw data ────────────────────────────────────────
            existing = collect_existing(cfg.get("existing_dirs", []),
                                        cfg.get("existing_pattern", "*.jpg"),
                                        limit // 2)
            for src in existing:
                dest = dest_dir / f"raw_{src.parent.name}_{src.name}"
                if not dry:
                    copy_to(src, dest_dir, dest.name)
                records.append({
                    "filename": dest.name,
                    "source": src.parent.name,
                    "dataset_source": f"existing_raw/{src.parent.name}",
                    "license": "see source dataset",
                })
            if existing:
                logger.info("    existing: %d gambar", len(existing))

            # ── 2. MVTec AD ─────────────────────────────────────────────────
            mvtec_filters = cfg.get("mvtec_filter", [])
            if mvtec_filters and not skip_download:
                remaining = max(5, limit - len(records))
                mvtec_recs = download_mvtec_subset(
                    mvtec_samples, mvtec_filters, dest_dir,
                    limit=remaining, dry=dry)
                records.extend(mvtec_recs)
                logger.info("    MVTec AD: %d gambar (filter=%s)",
                            len(mvtec_recs), mvtec_filters)

            # ── 3. KolektorSDD ──────────────────────────────────────────────
            if cfg.get("kolektor") and not skip_download:
                remaining = max(5, limit - len(records))
                kolektor_recs = download_kolektor(dest_dir, remaining, dry)
                records.extend(kolektor_recs)
                logger.info("    KolektorSDD: %d gambar", len(kolektor_recs))

            # ── 4. NEU Synthetic ────────────────────────────────────────────
            neu_class = cfg.get("neu_class")
            if neu_class:
                remaining = max(10, limit - len(records))
                neu_recs = generate_neu_synthetic(neu_class, dest_dir,
                                                  n=remaining, dry=dry)
                records.extend(neu_recs)

            all_records[cat_key][defect_key] = records
            totals[cat_key] += len(records)
            logger.info("    TOTAL: %d gambar → %s", len(records),
                        dest_dir.relative_to(ROOT))

    # Simpan GT
    flat = [] if dry else save_taxonomy_gt(all_records)

    # ── Ringkasan ──────────────────────────────────────────────────────────
    grand_total = sum(totals.values())
    print(f"\n{'='*65}")
    print("  HASIL AKHIR")
    print(f"{'='*65}")
    for cat_key, defects in TAXONOMY.items():
        print(f"\n  {cat_key}/  ({totals[cat_key]} gambar)")
        for defect_key in defects:
            n = len(all_records[cat_key][defect_key])
            print(f"    ├─ {defect_key:<28} {n:>3} gambar")
    print(f"\n  GRAND TOTAL : {grand_total} gambar")
    if not dry:
        print(f"  GT JSON     : {GT_DIR}/taxonomy_ground_truth.json")
    print(f"  Lokasi      : {MFG}")
    print(f"\n{'='*65}\n")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset Manager — VLM Defect Triage")
    parser.add_argument("--dry-run",       action="store_true", help="Preview tanpa download/copy")
    parser.add_argument("--skip-download", action="store_true", help="Reorganisasi saja, skip download")
    args = parser.parse_args()
    run(dry=args.dry_run, skip_download=args.skip_download)
