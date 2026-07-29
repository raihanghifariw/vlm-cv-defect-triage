# 🏭 VLM Defect Triage — Smart Manufacturing Inspection

Multi-Modal Vision-LLM (VLM) untuk inspeksi cacat komponen smartphone secara explainable.
100% lokal, zero-cost, berbasis Ollama + OpenCV + Streamlit.

---

## Arsitektur Sistem

```
watchdog_inbox/  ──┐
REST API upload  ──┤─► [Preprocessor (OpenCV)] ─► [VLM Engine (Ollama)]
app.py upload    ──┘         │                           │
                        AOI Crop                   JSON Parser
                        CLAHE                      (3-layer)
                        Gaussian Blur                   │
                                               [Heuristic Engine]
                                                KPI Mapping
                                                Severity + Action Plan
                                                        │
                                               [Streamlit Dashboard]
                                               Verdict | Metrics | History
```

---

## Struktur Folder

```
vlm_defect_triage/
├── app.py                        # Streamlit dashboard utama
├── evaluate.py                   # Evaluation & validation suite (Fase 4)
├── requirements.txt
├── modules/
│   ├── __init__.py
│   ├── image_ingestion.py        # Fase 1.1 — Folder watchdog & REST API
│   ├── preprocessor.py           # Fase 1.2 — OpenCV preprocessing pipeline
│   ├── vlm_engine.py             # Fase 1.3 — Ollama VLM client + output parser
│   ├── heuristic_engine.py       # Fase 1.4 — Rules-based KPI mapper
│   └── data_augmentation.py      # Fase 2.1 — Synthetic defect dataset generator
├── data/
│   ├── sample_images/            # Gambar komponen asli (tambahkan secara manual)
│   ├── augmented/                # Output augmentasi (auto-generated)
│   └── ground_truth/             # Label JSON untuk evaluasi
├── watchdog_inbox/               # Drop gambar di sini untuk auto-ingest
└── logs/                         # Evaluation reports (JSON)
```

---

## Instalasi

### 1. Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) terinstal dan berjalan secara lokal

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Pull model VLM

```bash
ollama pull llava
# Alternatif model yang lebih besar (butuh RAM lebih):
# ollama pull llava:13b
# ollama pull qwen-vl
```

### 4. Jalankan Ollama server

```bash
ollama serve
```

---

## Cara Pakai

### Jalankan Dashboard Streamlit

```bash
cd "C:\Users\DELL\Downloads\AI Project ME\vlm_defect_triage"
streamlit run app.py
```

Buka browser di `http://localhost:8501`

### Tab-tab yang tersedia

| Tab | Fungsi |
|-----|--------|
| 📤 Upload Gambar | Upload gambar komponen & analisis langsung |
| 📂 Watchdog Inbox | Browse & analisis gambar dari folder `watchdog_inbox/` |
| 📋 History | Tabel riwayat inspeksi sesi ini + export CSV |
| 🔧 Data Augmentation | Generate dataset sintetis cacat dari gambar normal |

### Folder Watchdog (Otomatis)

Jalankan service watchdog terpisah untuk monitoring folder secara real-time:

```bash
python modules/image_ingestion.py
```

Kemudian salin/drop gambar ke folder `watchdog_inbox/` — gambar akan otomatis terpantau.

---

## Pipeline Teknis

### Preprocessing (OpenCV)

| Langkah | Metode | Tujuan |
|---------|--------|--------|
| Noise Reduction | Gaussian Blur (3×3) | Reduksi noise sensor kamera |
| Lighting Norm. | CLAHE pada L-channel (LAB) | Standarisasi pencahayaan |
| AOI Crop | Contour + Otsu threshold | Fokus ke area komponen |
| Resize | Letterbox ke 640×640 | Standarisasi input VLM |
| Edge Map | Canny edge detection | Representasi tambahan untuk VLM |

### VLM Inference

- Model: LLaVA / Qwen-VL via Ollama local API (`http://localhost:11434`)
- System Prompt: Chain-of-Thought internal, output JSON murni
- Retry: 3x dengan delay 2 detik
- Timeout: 60 detik per request
- JSON Parser: 3-layer (direct → regex → markdown code block)

### Output JSON Standard (Fase 1.2)

```json
{
  "status_cacat": "DEFECT",
  "jenis_cacat": "Solder Bridge",
  "probabilitas": 0.92,
  "alasan_teknis": "Koneksi timah tidak diinginkan antara pin 4 dan 5 pada IC U12...",
  "dampak_kpi": "Penurunan First Pass Yield (FPY) dan peningkatan risiko RMA.",
  "rekomendasi_tindakan": "Turunkan suhu wave soldering sebesar 5 derajat Celcius..."
}
```

### Heuristic Rules Engine

| Rule | Logika |
|------|--------|
| Probability Override | Prob < 0.40 → paksa UNCERTAIN walaupun VLM bilang DEFECT |
| Severity Mapping | Kamus cacat → CRITICAL / MAJOR / MINOR |
| FPY Impact | Estimasi penurunan % berdasarkan severity × probabilitas |
| Escalation | CRITICAL → stop line + eskalasi, MAJOR → eskalasi engineer |
| Keyword Compliance | Validasi ≥2 kata kunci teknis manufacturing di rekomendasi |

---

## Data Augmentation

Teknik yang tersedia:

| Teknik | Simulasi Cacat | Severity |
|--------|---------------|----------|
| `solder_bridge` | Kelebihan timah antar pad | CRITICAL |
| `cold_joint` | Sambungan solder dingin | MAJOR |
| `component_shift` | Misalignment komponen | MAJOR |
| `scratch` | Goresan permukaan | MINOR |
| `contamination` | Bercak flux/debu | MINOR |
| `brightness` | Variasi pencahayaan kamera | MINOR |
| `gaussian_noise` | Noise sensor kamera | MINOR |

```bash
# Generate dataset dari sample_images/
python modules/data_augmentation.py --copies 3

# Pilih teknik tertentu
python modules/data_augmentation.py --techniques solder_bridge,cold_joint --copies 5
```

> Jika `data/sample_images/` kosong, script otomatis membuat 5 gambar PCB sintetis sebagai fallback.

---

## Evaluasi (Fase 4)

```bash
# Semua suite
python evaluate.py

# Hanya F1 + Confusion Matrix
python evaluate.py --mode metrics --gt data/ground_truth/augmented_ground_truth.json

# Hanya latency benchmark
python evaluate.py --mode latency --latency-runs 20

# Hanya JSON compliance unit tests
python evaluate.py --mode compliance

# Hanya keyword compliance
python evaluate.py --mode keywords
```

### Target KPI

| Metrik | Target |
|--------|--------|
| Macro F1-Score | ≥ 0.80 |
| P-95 Latency (Preprocessing) | < 200 ms |
| P-95 Latency (VLM Inference) | < 3000 ms |
| JSON Parse Failure Rate | < 1% |
| Keyword Compliance Rate | ≥ 80% |

---

## Catatan Deployment

- **Model kuantisasi 4-bit**: Jika latensi > 3 detik, gunakan `llava:7b-q4_0` di Ollama untuk trade-off kecepatan vs akurasi.
- **Dataset publik**: Unduh [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) atau [Kaggle DeepPCB](https://www.kaggle.com/datasets/lauthomas/deeppcb) dan letakkan di `data/sample_images/`.
- **GPU**: Ollama secara otomatis menggunakan GPU jika tersedia (NVIDIA CUDA / Apple Metal).

---

## Tech Stack

| Komponen | Library |
|----------|---------|
| Vision Preprocessing | OpenCV 4.10 |
| VLM Backend | Ollama (LLaVA / Qwen-VL) |
| Dashboard | Streamlit 1.36 |
| Data Processing | NumPy, Pandas |
| File Monitoring | Watchdog |
| Optional API | Flask |
| Optional Semantics | BERTScore |
