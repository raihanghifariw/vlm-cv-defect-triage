# Dataset Recovery Guide

## Overview
Dataset gambar untuk VLM Defect Triage **TIDAK** disimpan di Git repository karena ukuran besar (252 images, ~50+ MB). File-file ini di-`.gitignore` dan harus di-download ulang jika hilang.

## Dataset Structure
```
data/MANUFACTURING_DEFECTS/
├── 1_PCB_Solder/                  (40 images)
│   ├── solder_bridge/             (10 images - MVTec transistor)
│   ├── missing_misaligned/        (20 images - MVTec transistor)
│   └── cold_solder_joint/         (10 images - MVTec transistor)
├── 2_Display_Glass/               (102 images)
│   ├── surface_scratch/           (40 images - MVTec screw + synthetic NEU)
│   ├── dust_bubble/               (32 images - MVTec grid + synthetic NEU)
│   └── edge_crack/                (30 images - MVTec grid + KolektorSDD)
└── 3_Mechanical_Housing/          (110 images)
    ├── missing_screw/             (40 images - MVTec screw + synthetic NEU)
    ├── gap_seam_defect/           (40 images - MVTec metal_nut + synthetic NEU)
    └── misaligned_connector/      (30 images - MVTec cable)
```

**Total: 252 images** dari 3 sumber:
- **MVTec AD** (Hugging Face: Voxel51/mvtec-ad)
- **KolektorSDD** (Hugging Face: Voxel51/Kolektor_Surface_Defect)
- **Synthetic NEU** (Generated dengan OpenCV)

---

## Recovery Instructions

### Method 1: Automatic Download (Recommended)
```bash
# Download + reorganize all datasets
python dataset_manager.py

# Preview only (dry-run)
python dataset_manager.py --dry-run

# Skip download, reorganize only (if raw data exists)
python dataset_manager.py --skip-download
```

Script akan:
1. Download MVTec AD samples dari Hugging Face (license: CC-BY-NC-SA-4.0)
2. Download KolektorSDD micro-cracks dari Hugging Face
3. Generate NEU-style synthetic defects dengan OpenCV
4. Reorganisasi ke struktur `MANUFACTURING_DEFECTS/` taxonomy
5. Membuat metadata JSON di `data/ground_truth/`

**Estimasi waktu:** 2-3 menit (tergantung koneksi internet)

---

### Method 2: Manual Restore from Backup
Jika Anda memiliki backup folder `data/MANUFACTURING_DEFECTS/`, cukup copy kembali:

```bash
# Windows PowerShell
Copy-Item -Recurse "PATH_TO_BACKUP\data\MANUFACTURING_DEFECTS" "data\"

# Linux/Mac
cp -r "PATH_TO_BACKUP/data/MANUFACTURING_DEFECTS" "data/"
```

---

## Verification

Cek apakah dataset berhasil di-restore:

```bash
# Count total images
python -c "from pathlib import Path; print(f'Total: {len(list(Path(\"data/MANUFACTURING_DEFECTS\").rglob(\"*.png\")) + list(Path(\"data/MANUFACTURING_DEFECTS\").rglob(\"*.jpg\")))} images')"

# PowerShell verification
Get-ChildItem data\MANUFACTURING_DEFECTS -Recurse -Include *.png,*.jpg,*.bmp | Measure-Object | Select-Object Count
```

Expected output: **252 files**

---

## Data Sources & Licenses

| Source | License | Used For |
|--------|---------|----------|
| MVTec AD | CC-BY-NC-SA-4.0 | Transistor, screw, grid, cable, metal_nut defects |
| KolektorSDD | Research Use | Micro-cracks on metal surfaces |
| NEU Synthetic | Generated (no license) | Scratch, inclusion, crazing, patches |

**Note:** All datasets are for **research and non-commercial use only**.

---

## Troubleshooting

### Issue: `dataset_manager.py` fails with network error
**Solution:**
```bash
# Try with retry and longer timeout
python dataset_manager.py
```

### Issue: Some categories have 0 images
**Solution:** Re-run `dataset_manager.py` - it will skip existing files and only download missing ones.

### Issue: Git shows "data/MANUFACTURING_DEFECTS/" as deleted
**Solution:** This is expected! These folders are in `.gitignore`. Do **NOT** commit them. Just run `dataset_manager.py` to restore locally.

---

## Important Notes

⚠️ **DO NOT:**
- Commit `data/MANUFACTURING_DEFECTS/` to Git (it's intentionally ignored)
- Delete `dataset_manager.py` (it's your recovery script)
- Modify images manually (they're indexed by ground truth JSON)

✅ **DO:**
- Keep `dataset_manager.py` in version control
- Run `dataset_manager.py` after fresh clone
- Document any new dataset sources in this file

---

## Contact
For issues or questions about dataset recovery:
- Check `logs/dataset_manager.log` for errors
- Review `dataset_manager.py` source code for customization
- Open an issue in the project repository

Last updated: 2026-08-01
