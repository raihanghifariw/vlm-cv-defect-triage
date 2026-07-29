"""
Open-Source Dataset Downloader
Downloads PCB / component images from 3 free sources without registration:

  SOURCE 1 -- DeepPCB (GitHub: tangsanli5201/DeepPCB)
    1,500 pairs of 640x640 PCB images, 6 annotated defect types.
    Downloaded via GitHub raw content API (subset of 50 tested images + templates).

  SOURCE 2 -- NVIDIA Cosmos AnomalyGen PCB (Hugging Face: nvidia/Cosmos-AnomalyGen-PCB-Dataset)
    86 PCB component images from FoxConn factory, PNG/JPG format, ~2 MB.
    License: NVIDIA Sample Data License (non-commercial / research).

  SOURCE 3 -- Soldering Data V3 (Hugging Face: AndyLiu0104/Soldering-Data-V3)
    Solder joint dataset with bridge/excess/short defect labels.
    Downloaded via Hugging Face Datasets parquet API.

All images saved to: data/sample_images/<source>/
Metadata JSON saved to: data/ground_truth/downloaded_metadata.json

Usage:
  python dataset_downloader.py                     # all sources
  python dataset_downloader.py --source deeppcb    # DeepPCB only
  python dataset_downloader.py --source nvidia     # NVIDIA HF only
  python dataset_downloader.py --source soldering  # Soldering only
  python dataset_downloader.py --limit 30          # max 30 images per source
"""

import argparse
import io
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import requests

ROOT_DIR    = Path(__file__).parent
SAMPLE_DIR  = ROOT_DIR / "data" / "raw"
GT_DIR      = ROOT_DIR / "data" / "ground_truth"
GT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [DOWNLOAD] %(levelname)s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(ROOT_DIR / "logs" / "download.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": "vlm-defect-triage/1.0 (research; https://github.com)",
    "Accept": "application/json",
}
REQUEST_TIMEOUT = 30  # seconds


# Shared Utilities

def download_image(url: str, dest: Path, retries: int = 3) -> bool:
    """Download a single image from URL to dest path. Returns True on success."""
    if dest.exists() and dest.stat().st_size > 0:
        logger.debug("Already exists, skipping: %s", dest.name)
        return True

    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT, stream=True)
            r.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            logger.debug("OK: %s (%.1f KB)", dest.name, dest.stat().st_size / 1024)
            return True
        except requests.exceptions.RequestException as exc:
            logger.warning("Attempt %d/%d failed [%s]: %s", attempt, retries, dest.name, exc)
            if attempt < retries:
                time.sleep(2 ** attempt)
    return False


def save_metadata(records: list, filename: str):
    """Save/update metadata JSON in GT_DIR."""
    path = GT_DIR / filename
    existing = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            existing = json.load(f)
    existing.extend(records)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)
    logger.info("Metadata saved: %s (%d total records)", path.name, len(existing))


# SOURCE 1 -- DeepPCB via GitHub

DEEPPCB_API = "https://api.github.com/repos/tangsanli5201/DeepPCB/contents/PCBData"
DEEPPCB_RAW = "https://raw.githubusercontent.com/tangsanli5201/DeepPCB/master"

DEEPPCB_DEFECT_MAP = {
    "1": "open",
    "2": "short",
    "3": "mousebite",
    "4": "spur",
    "5": "spurious_copper",
    "6": "pin_hole",
}


def _api_get(url: str) -> list:
    """GET a GitHub API URL. Returns list of items or []."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        return data if isinstance(data, list) else []
    except Exception as exc:
        logger.warning("GitHub API failed [%s]: %s", url, exc)
        return []


def _parse_annotation(ann_text: str) -> list:
    """Parse DeepPCB annotation file (format: x1,y1,x2,y2,type per line)."""
    defects = []
    for line in ann_text.strip().splitlines():
        parts = line.strip().split(",")
        if len(parts) == 5:
            x1, y1, x2, y2, t = parts
            defects.append({
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "defect_type": DEEPPCB_DEFECT_MAP.get(t.strip(), f"type_{t.strip()}"),
            })
    return defects


def download_deeppcb(limit: int = 50) -> list:
    """Download a subset of DeepPCB (3-level structure: PCBData/groupXXX/XXXX/).
    Uses download_url from GitHub API for reliable access.
    Downloads tested images (*_test.jpg) and template images (*_temp.jpg)."""
    dest_dir = SAMPLE_DIR / "deeppcb"
    dest_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("SOURCE 1: DeepPCB (GitHub tangsanli5201/DeepPCB)")
    logger.info("Target: %d tested images | Dest: %s", limit, dest_dir)

    # Level 1: PCBData/
    level1_items = _api_get(DEEPPCB_API)
    group_folders = [i for i in level1_items if i["type"] == "dir"]
    logger.info("Found %d group folders.", len(group_folders))

    records = []
    downloaded = 0

    for grp in group_folders:
        if downloaded >= limit:
            break

        grp_name = grp["name"]

        # Level 2: PCBData/groupXXX/ -- contains sub-subfolders (XXXXX and XXXXX_not)
        level2_items = _api_get(grp["url"])
        # Take subfolders that are NOT _not (defect images)
        defect_folders = [i for i in level2_items if i["type"] == "dir" and not i["name"].endswith("_not")]

        for sub in defect_folders:
            if downloaded >= limit:
                break

            sub_name = sub["name"]

            # Level 3: PCBData/groupXXX/XXXXX/ -- image files + annotations
            level3_items = _api_get(sub["url"])
            if not level3_items:
                continue

            file_index = {f["name"]: f for f in level3_items if f["type"] == "file"}

            # Group by stem (e.g. "00041000" from "00041000_test.jpg")
            stems = set()
            for fname in file_index:
                if fname.endswith("_test.jpg") or fname.endswith("_temp.jpg"):
                    stems.add(fname.replace("_test.jpg", "").replace("_temp.jpg", ""))

            for stem in sorted(stems):
                if downloaded >= limit:
                    break

                test_key = f"{stem}_test.jpg"
                temp_key = f"{stem}_temp.jpg"
                ann_key  = f"{stem}.txt"

                # Download tested image using download_url from API
                test_ok = False
                if test_key in file_index:
                    dl_url   = file_index[test_key]["download_url"]
                    dest_img = dest_dir / f"deeppcb_{grp_name}_{test_key}"
                    if dl_url:
                        test_ok = download_image(dl_url, dest_img)

                # Download template (optional)
                if temp_key in file_index:
                    temp_dl = file_index[temp_key]["download_url"]
                    if temp_dl:
                        dest_tmp = dest_dir / f"deeppcb_{grp_name}_{temp_key}"
                        download_image(temp_dl, dest_tmp)

                # Fetch and parse annotations
                defects = []
                if ann_key in file_index:
                    ann_dl = file_index[ann_key]["download_url"]
                    if ann_dl:
                        try:
                            ra = requests.get(ann_dl, headers=HEADERS, timeout=REQUEST_TIMEOUT)
                            ra.raise_for_status()
                            defects = _parse_annotation(ra.text)
                        except Exception as exc:
                            logger.debug("Failed to fetch annotation %s: %s", ann_key, exc)

                if test_ok:
                    status = "DEFECT" if defects else "PASS"
                    records.append({
                        "source":       "DeepPCB",
                        "filename":     f"deeppcb_{grp_name}_{test_key}",
                        "group":        grp_name,
                        "subfolder":    sub_name,
                        "status_cacat": status,
                        "defects":      defects,
                        "n_defects":    len(defects),
                        "license":      "Research only (non-commercial)",
                    })
                    downloaded += 1
                    if downloaded % 10 == 0:
                        logger.info("DeepPCB: %d/%d images downloaded...", downloaded, limit)

    logger.info("DeepPCB complete: %d images downloaded.", len(records))
    return records


# SOURCE 2 -- NVIDIA Cosmos AnomalyGen PCB (Hugging Face)

NVIDIA_HF_REPO = "nvidia/Cosmos-AnomalyGen-PCB-Dataset"
HF_API_BASE    = "https://huggingface.co"
HF_CDN_BASE    = "https://huggingface.co/datasets"


def _hf_list_files(repo_id: str) -> list:
    """List all files in a Hugging Face dataset repo via API."""
    url = f"{HF_API_BASE}/api/datasets/{repo_id}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        siblings = data.get("siblings", [])
        return [s["rfilename"] for s in siblings]
    except Exception as exc:
        logger.error("Failed to list files in HF repo %s: %s", repo_id, exc)
        return []


def download_nvidia_pcb(limit: int = 86) -> list:
    """Download NVIDIA Cosmos AnomalyGen PCB dataset from Hugging Face.
    86 PCB images from FoxConn factory (~2 MB total).
    License: NVIDIA Sample Data License (research/non-commercial)."""
    dest_dir = SAMPLE_DIR / "nvidia_cosmos_pcb"
    dest_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("SOURCE 2: NVIDIA Cosmos AnomalyGen PCB (Hugging Face)")
    logger.info("Repo : %s", NVIDIA_HF_REPO)
    logger.info("Target: %d images | Dest: %s", limit, dest_dir)

    all_files = _hf_list_files(NVIDIA_HF_REPO)
    img_files = [
        f for f in all_files
        if any(f.lower().endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".bmp"))
    ]

    if not img_files:
        logger.warning("No image files found in NVIDIA repo. Try accessing manually.")
        return []

    logger.info("Found %d image files in repo.", len(img_files))
    img_files = img_files[:limit]

    records = []
    ok_count = 0

    for rfile in img_files:
        fname    = Path(rfile).name
        dest_img = dest_dir / fname
        dl_url   = f"{HF_CDN_BASE}/{NVIDIA_HF_REPO}/resolve/main/{rfile}"

        if download_image(dl_url, dest_img):
            ok_count += 1
            records.append({
                "source":       "NVIDIA_Cosmos_PCB",
                "filename":     fname,
                "hf_path":      rfile,
                "status_cacat": "UNKNOWN",   # this dataset has no defect/pass labels
                "defects":      [],
                "note":         "NVIDIA FoxConn factory PCB component image",
                "license":      "NVIDIA Sample Data License (non-commercial)",
            })

    logger.info("NVIDIA Cosmos PCB complete: %d/%d images downloaded.",
                ok_count, len(img_files))
    return records


# SOURCE 3 -- Soldering-Data-V3 (Hugging Face)

SOLDERING_REPO = "AndyLiu0104/Soldering-Data-V3"


def _hf_get_parquet_urls(repo_id: str) -> list:
    """Find parquet file URLs in a Hugging Face dataset repo."""
    all_files = _hf_list_files(repo_id)
    return [f for f in all_files if f.endswith(".parquet")]


def _extract_images_from_parquet(parquet_url: str, dest_dir: Path,
                                  limit: int = 50) -> list:
    """Download parquet from HF, extract 'image' column (bytes), save as JPG.
    Uses pyarrow if available, otherwise warns and skips."""
    try:
        import pyarrow.parquet as pq
        import pyarrow as pa
        HAS_PYARROW = True
    except ImportError:
        HAS_PYARROW = False

    records = []

    try:
        r = requests.get(parquet_url, headers=HEADERS, timeout=60, stream=True)
        r.raise_for_status()
        parquet_bytes = io.BytesIO(r.content)
        logger.info("Parquet downloaded: %.1f KB", len(r.content) / 1024)
    except Exception as exc:
        logger.error("Failed to download parquet %s: %s", parquet_url, exc)
        return []

    if not HAS_PYARROW:
        logger.warning("pyarrow not installed -- cannot extract images from parquet.")
        logger.warning("Install with: pip install pyarrow")
        return []

    try:
        table = pq.read_table(parquet_bytes)
        df    = table.to_pandas()
        logger.info("Parquet read: %d rows, columns: %s", len(df), list(df.columns))
    except Exception as exc:
        logger.error("Failed to parse parquet: %s", exc)
        return []

    # Find image column (may be named 'image', 'img', 'image_bytes', etc.)
    img_col = next(
        (c for c in df.columns if "image" in c.lower() or "img" in c.lower()),
        None,
    )
    if img_col is None:
        logger.warning("Image column not found. Available columns: %s", list(df.columns))
        return []

    label_col = next(
        (c for c in df.columns if any(k in c.lower() for k in
                                      ("label", "defect", "class", "type", "status"))),
        None,
    )

    saved = 0
    for idx, row in df.iterrows():
        if saved >= limit:
            break

        cell = row[img_col]
        img_bytes = None

        # HF parquet typically stores images as dict {'bytes': b'...', 'path': '...'}
        if isinstance(cell, dict):
            img_bytes = cell.get("bytes")
        elif isinstance(cell, (bytes, bytearray)):
            img_bytes = bytes(cell)

        if not img_bytes:
            continue

        fname    = f"soldering_{idx:05d}.jpg"
        dest_img = dest_dir / fname

        try:
            with open(dest_img, "wb") as f:
                f.write(img_bytes)
            saved += 1
        except Exception as exc:
            logger.warning("Failed to save image idx=%d: %s", idx, exc)
            continue

        label = str(row[label_col]) if label_col else "UNKNOWN"
        status = "DEFECT" if any(
            kw in label.lower() for kw in ("bridge", "excess", "cold", "crack",
                                            "burn", "defect", "fail", "solder")
        ) else "PASS"

        records.append({
            "source":        "Soldering_Data_V3",
            "filename":      fname,
            "status_cacat":  status,
            "raw_label":     label,
            "defects":       [{"defect_type": label}] if status == "DEFECT" else [],
            "license":       "CC-BY-NC-SA 4.0 (non-commercial)",
        })

    logger.info("Soldering-Data-V3: %d images extracted from parquet.", saved)
    return records


def download_soldering(limit: int = 50) -> list:
    """Download AndyLiu0104/Soldering-Data-V3 from Hugging Face via parquet API."""
    dest_dir = SAMPLE_DIR / "soldering_v3"
    dest_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("SOURCE 3: Soldering-Data-V3 (Hugging Face)")
    logger.info("Repo : %s", SOLDERING_REPO)
    logger.info("Target: %d images | Dest: %s", limit, dest_dir)

    parquet_files = _hf_get_parquet_urls(SOLDERING_REPO)
    if not parquet_files:
        logger.warning("No parquet files found in Soldering-Data-V3 repo.")
        return []

    logger.info("Found %d parquet files.", len(parquet_files))
    records = []

    for pfile in parquet_files:
        if len(records) >= limit:
            break
        remaining = limit - len(records)
        purl = f"{HF_CDN_BASE}/{SOLDERING_REPO}/resolve/main/{pfile}"
        batch = _extract_images_from_parquet(purl, dest_dir, limit=remaining)
        records.extend(batch)

    logger.info("Soldering complete: %d images processed.", len(records))
    return records


# Master Downloader

def run_all(sources: list = None, limit: int = 50) -> dict:
    """Run all downloaders.

    Args:
        sources : ['deeppcb', 'nvidia', 'soldering'] or a subset
        limit   : max images per source

    Returns:
        dict {source_name: [records]}
    """
    sources = sources or ["deeppcb", "nvidia", "soldering"]
    results: dict[str, list] = {}
    all_records: list = []

    for src in sources:
        logger.info("\n" + "=" * 60)
        if src == "deeppcb":
            recs = download_deeppcb(limit=limit)
        elif src == "nvidia":
            recs = download_nvidia_pcb(limit=limit)
        elif src == "soldering":
            recs = download_soldering(limit=limit)
        else:
            logger.warning("Unknown source: %s", src)
            recs = []

        results[src] = recs
        all_records.extend(recs)

    if all_records:
        save_metadata(all_records, "downloaded_metadata.json")

    total = sum(len(v) for v in results.values())
    logger.info("\n" + "=" * 60)
    logger.info("DOWNLOAD COMPLETE")
    for src, recs in results.items():
        logger.info("  %-20s : %d images", src, len(recs))
    logger.info("  %-20s : %d images", "TOTAL", total)
    logger.info("  Metadata : %s", GT_DIR / "downloaded_metadata.json")
    logger.info("  Images   : %s", SAMPLE_DIR)

    return results


# CLI

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download open-source PCB defect datasets",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--source",
        choices=["deeppcb", "nvidia", "soldering", "all"],
        default="all",
        help="Dataset source to download",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum images per source",
    )
    args = parser.parse_args()

    sources = ["deeppcb", "nvidia", "soldering"] if args.source == "all" else [args.source]

    print("\n" + "=" * 65)
    print("  VLM Defect Triage -- Dataset Downloader")
    print("=" * 65)
    print(f"  Sources : {', '.join(sources)}")
    print(f"  Limit   : {args.limit} images per source")
    print(f"  Output  : {SAMPLE_DIR}")
    print("=" * 65 + "\n")

    t0 = time.perf_counter()
    results = run_all(sources=sources, limit=args.limit)
    elapsed = time.perf_counter() - t0

    total = sum(len(v) for v in results.values())
    print(f"\n{'=' * 65}")
    print(f"  Completed in {elapsed:.1f} seconds")
    print(f"  Total images downloaded: {total}")
    for src, recs in results.items():
        status_counts = {}
        for r in recs:
            s = r.get("status_cacat", "UNKNOWN")
            status_counts[s] = status_counts.get(s, 0) + 1
        print(f"  {src:<20}: {len(recs):>3} images | {status_counts}")
    print(f"{'=' * 65}\n")
