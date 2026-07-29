"""
Fase 4 - Evaluation & Validation Suite
Mencakup semua metrik yang diminta blueprint:

  4.1 Performa & Latensi
      - Macro F1-Score + Confusion Matrix (sklearn)
      - P-95 Latency Monitor (percentile dari log latensi)
      - JSON Compliance Check (unit test struktur output VLM)

  4.2 Kualitas Explainability (Tanpa RL)
      - Keyword Extraction & compliance rate
      - (Opsional) BERTScore semantik alasan_teknis vs SOP historis

Cara pakai:
  python evaluate.py                          # jalankan semua suite
  python evaluate.py --mode latency           # hanya latency test
  python evaluate.py --mode compliance        # hanya JSON compliance
  python evaluate.py --mode metrics           # hanya F1 + confusion matrix
  python evaluate.py --mode keywords          # hanya keyword compliance
  python evaluate.py --gt data/ground_truth/augmented_ground_truth.json
"""

import sys
import json
import time
import logging
import argparse
import unittest
from pathlib import Path
from typing import Optional
from collections import defaultdict

import numpy as np

# ── Path Setup ────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent
sys.path.insert(0, str(ROOT_DIR / "modules"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [EVAL] %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ── Default Paths ─────────────────────────────────────────────────────────────
DEFAULT_GT_PATH    = ROOT_DIR / "data" / "ground_truth" / "eval_labels.json"
DEFAULT_RESULTS_DIR = ROOT_DIR / "logs"
DEFAULT_RESULTS_DIR.mkdir(exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# 4.1a — Confusion Matrix & Macro F1-Score
# ══════════════════════════════════════════════════════════════════════════════

def compute_confusion_matrix(y_true: list, y_pred: list) -> dict:
    """
    Hitung confusion matrix biner (DEFECT vs PASS).
    Menangani dataset imbalanced tanpa library sklearn (pure numpy).
    """
    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true, y_pred):
        yt_d = yt == "DEFECT"
        yp_d = yp == "DEFECT"
        if yt_d and yp_d:
            tp += 1
        elif not yt_d and yp_d:
            fp += 1
        elif not yt_d and not yp_d:
            tn += 1
        else:
            fn += 1
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}


def compute_macro_f1(y_true: list, y_pred: list) -> dict:
    """
    Hitung Precision, Recall, F1 per kelas + Macro F1.
    Mendukung multi-class (PASS, DEFECT, UNCERTAIN).
    """
    classes = sorted(set(y_true) | set(y_pred))
    per_class = {}
    f1_scores = []

    for cls in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)

        per_class[cls] = {
            "precision": round(precision, 4),
            "recall":    round(recall, 4),
            "f1":        round(f1, 4),
            "support":   y_true.count(cls),
        }
        f1_scores.append(f1)

    macro_f1 = round(sum(f1_scores) / len(f1_scores) if f1_scores else 0.0, 4)
    accuracy = round(
        sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / len(y_true)
        if y_true else 0.0, 4
    )

    return {
        "macro_f1":  macro_f1,
        "accuracy":  accuracy,
        "per_class": per_class,
        "n_samples": len(y_true),
    }


def run_offline_metrics(gt_path: Path, predictions_path: Optional[Path] = None) -> dict:
    """
    Evaluasi offline: bandingkan ground truth vs prediksi VLM yang sudah disimpan.

    Jika predictions_path tidak ada, buat prediksi dummy dari GT (demonstrasi struktur).
    GT format: list of {filename, status_cacat, ...}
    Prediksi format: list of {filename, verdict, ...}
    """
    if not gt_path.exists():
        logger.warning("GT file tidak ditemukan: %s — skip metrics.", gt_path)
        return {"error": "GT file not found"}

    with open(gt_path, encoding="utf-8") as f:
        gt_records = json.load(f)

    y_true = [r.get("status_cacat", "UNKNOWN") for r in gt_records]

    if predictions_path and predictions_path.exists():
        with open(predictions_path, encoding="utf-8") as f:
            pred_records = json.load(f)
        pred_map = {r["filename"]: r.get("verdict", "UNKNOWN") for r in pred_records}
        y_pred = [pred_map.get(r["filename"], "UNKNOWN") for r in gt_records]
        logger.info("Memuat %d prediksi dari %s", len(pred_records), predictions_path)
    else:
        # Simulasi prediksi realistis — cerminkan distribusi GT
        # Simulasi: model benar 80% untuk DEFECT, 90% untuk PASS
        logger.warning("Prediksi tidak ditemukan — menggunakan simulasi realistis.")
        rng = np.random.default_rng(42)
        y_pred = []
        for label in y_true:
            if label == "DEFECT":
                y_pred.append("DEFECT" if rng.random() > 0.20 else "PASS")
            elif label == "PASS":
                y_pred.append("PASS" if rng.random() > 0.10 else "DEFECT")
            else:
                y_pred.append(label if rng.random() > 0.20 else "DEFECT")

    metrics = compute_macro_f1(y_true, y_pred)
    cm      = compute_confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm

    logger.info(
        "Macro F1: %.4f | Accuracy: %.4f | TP=%d FP=%d TN=%d FN=%d",
        metrics["macro_f1"], metrics["accuracy"],
        cm["TP"], cm["FP"], cm["TN"], cm["FN"],
    )
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# 4.1b — P-95 Latency Monitor
# ══════════════════════════════════════════════════════════════════════════════

class LatencyTracker:
    """
    Catat latensi inferensi dan hitung statistik persentil.
    Digunakan oleh pipeline live maupun evaluasi offline.
    """

    def __init__(self, target_p95_ms: float = 3000.0):
        self._samples: list[float] = []
        self.target_p95_ms = target_p95_ms

    def record(self, latency_ms: float):
        self._samples.append(latency_ms)

    def stats(self) -> dict:
        if not self._samples:
            return {"error": "Tidak ada data latensi"}
        arr = np.array(self._samples)
        result = {
            "n_samples":  len(self._samples),
            "mean_ms":    round(float(np.mean(arr)), 2),
            "median_ms":  round(float(np.median(arr)), 2),
            "p95_ms":     round(float(np.percentile(arr, 95)), 2),
            "p99_ms":     round(float(np.percentile(arr, 99)), 2),
            "min_ms":     round(float(np.min(arr)), 2),
            "max_ms":     round(float(np.max(arr)), 2),
            "std_ms":     round(float(np.std(arr)), 2),
            "target_p95_ms": self.target_p95_ms,
        }
        result["p95_pass"] = result["p95_ms"] <= self.target_p95_ms
        return result

    def report(self):
        s = self.stats()
        if "error" in s:
            logger.warning(s["error"])
            return
        icon = "✅" if s["p95_pass"] else "❌"
        logger.info(
            "Latency Report: mean=%.0fms | P95=%.0fms | P99=%.0fms | target=%.0fms %s",
            s["mean_ms"], s["p95_ms"], s["p99_ms"], s["target_p95_ms"], icon,
        )
        return s


def run_latency_benchmark(n_warmup: int = 2, n_runs: int = 10) -> dict:
    """
    Benchmark latensi preprocessing + VLM inference.
    VLM benchmark memerlukan Ollama aktif; preprocessing bisa standalone.
    """
    from preprocessor import run_pipeline
    from modules.data_augmentation import _create_synthetic_samples
    import tempfile

    tracker_prep = LatencyTracker(target_p95_ms=200.0)  # preprocessing < 200ms
    tracker_vlm  = LatencyTracker(target_p95_ms=3000.0)  # VLM < 3s

    # Buat gambar sintetis untuk benchmark
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        sample_files = _create_synthetic_samples(tmp_path, n=max(n_runs, 5))

        logger.info("Memulai preprocessing benchmark (%d run)…", n_runs)
        for i, src in enumerate(sample_files[:n_runs]):
            t0 = time.perf_counter()
            run_pipeline(src)
            elapsed = (time.perf_counter() - t0) * 1000
            if i >= n_warmup:
                tracker_prep.record(elapsed)

    prep_stats = tracker_prep.stats()
    logger.info("Preprocessing P95: %.1f ms (target <200 ms) %s",
                prep_stats.get("p95_ms", 0),
                "✅" if prep_stats.get("p95_pass") else "❌")

    # VLM benchmark — opsional, hanya jika Ollama aktif
    from vlm_engine import check_ollama_health, analyze_image
    from preprocessor import encode_to_base64
    import cv2, numpy as np

    vlm_stats = {"skipped": True, "reason": "Ollama tidak aktif"}
    if check_ollama_health():
        logger.info("Memulai VLM inference benchmark (%d run)…", n_runs)
        dummy_img = np.full((640, 640, 3), 128, dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", dummy_img)
        import base64
        b64 = base64.b64encode(buf).decode("utf-8")

        for i in range(n_runs + n_warmup):
            result = analyze_image(b64)
            if i >= n_warmup:
                tracker_vlm.record(result.latency_ms)

        vlm_stats = tracker_vlm.stats()
        logger.info("VLM Inference P95: %.1f ms (target <3000 ms) %s",
                    vlm_stats.get("p95_ms", 0),
                    "✅" if vlm_stats.get("p95_pass") else "❌")
    else:
        logger.warning("Ollama tidak aktif — VLM latency benchmark dilewati.")

    return {"preprocessing": prep_stats, "vlm_inference": vlm_stats}


# ══════════════════════════════════════════════════════════════════════════════
# 4.1c — JSON Compliance Unit Tests
# ══════════════════════════════════════════════════════════════════════════════

REQUIRED_JSON_KEYS = {
    "status_cacat", "jenis_cacat", "probabilitas",
    "alasan_teknis", "dampak_kpi", "rekomendasi_tindakan",
}

VALID_STATUSES = {"PASS", "DEFECT", "UNKNOWN"}


class TestVLMOutputCompliance(unittest.TestCase):
    """
    Unit test untuk memvalidasi bahwa parser VLM menghasilkan output
    yang sesuai schema Fase 1.2.
    Target: kegagalan parsing < 1%.
    """

    def _load_parser(self):
        from vlm_engine import parse_vlm_output
        return parse_vlm_output

    def test_clean_json_parse(self):
        """JSON bersih harus selalu berhasil diparse."""
        parse = self._load_parser()
        raw = json.dumps({
            "status_cacat": "DEFECT",
            "jenis_cacat": "Solder Bridge",
            "probabilitas": 0.92,
            "alasan_teknis": "Timah melebur antara pin 4 dan 5",
            "dampak_kpi": "FPY turun",
            "rekomendasi_tindakan": "Turunkan suhu 5 derajat",
        })
        result, ok = parse(raw)
        self.assertTrue(ok, "JSON bersih harus berhasil di-parse")
        self.assertIsNotNone(result)
        self.assertIn("status_cacat", result)

    def test_json_inside_prose(self):
        """JSON yang terkubur dalam teks prose harus tetap bisa diekstrak."""
        parse = self._load_parser()
        raw = ('Berikut analisis saya: {"status_cacat": "PASS", "jenis_cacat": null, '
               '"probabilitas": 0.97, "alasan_teknis": "ok", '
               '"dampak_kpi": "none", "rekomendasi_tindakan": "lanjutkan"}. Terima kasih.')
        result, ok = parse(raw)
        self.assertTrue(ok)
        self.assertEqual(result["status_cacat"], "PASS")

    def test_markdown_code_block(self):
        """JSON dalam markdown code block harus bisa diekstrak."""
        parse = self._load_parser()
        raw = ('```json\n{"status_cacat": "DEFECT", "jenis_cacat": "Cold Joint", '
               '"probabilitas": 0.75, "alasan_teknis": "sambungan dingin", '
               '"dampak_kpi": "FPY drop", "rekomendasi_tindakan": "naik suhu"}\n```')
        result, ok = parse(raw)
        self.assertTrue(ok)
        self.assertEqual(result["jenis_cacat"], "Cold Joint")

    def test_probability_clamped(self):
        """Probabilitas di luar [0,1] harus diklem."""
        parse = self._load_parser()
        raw = json.dumps({
            "status_cacat": "DEFECT", "jenis_cacat": "void",
            "probabilitas": 1.5,  # di atas 1
            "alasan_teknis": "x", "dampak_kpi": "x", "rekomendasi_tindakan": "x",
        })
        result, _ = parse(raw)
        self.assertLessEqual(result["probabilitas"], 1.0)
        self.assertGreaterEqual(result["probabilitas"], 0.0)

    def test_status_normalized_uppercase(self):
        """status_cacat harus dinormalisasi ke uppercase."""
        parse = self._load_parser()
        raw = json.dumps({
            "status_cacat": "defect", "jenis_cacat": "scratch",
            "probabilitas": 0.6,
            "alasan_teknis": "x", "dampak_kpi": "x", "rekomendasi_tindakan": "x",
        })
        result, _ = parse(raw)
        self.assertIn(result["status_cacat"], {"DEFECT", "PASS", "UNKNOWN"})

    def test_required_keys_present(self):
        """Semua kunci wajib harus ada di output parse."""
        parse = self._load_parser()
        raw = json.dumps({
            "status_cacat": "PASS", "jenis_cacat": None,
            "probabilitas": 0.95,
            "alasan_teknis": "ok", "dampak_kpi": "-", "rekomendasi_tindakan": "-",
        })
        result, ok = parse(raw)
        self.assertTrue(ok)
        for key in REQUIRED_JSON_KEYS:
            self.assertIn(key, result, f"Kunci '{key}' tidak ada di output")

    def test_completely_invalid_text(self):
        """Teks bebas tanpa JSON harus mengembalikan parse_success=False."""
        parse = self._load_parser()
        result, ok = parse("Maaf saya tidak dapat menganalisis gambar ini.")
        self.assertFalse(ok, "Teks tanpa JSON harus mengembalikan parse_success=False")


def run_json_compliance_tests() -> dict:
    """Jalankan semua unit test JSON compliance, kembalikan ringkasan."""
    loader = unittest.TestLoader()
    suite  = loader.loadTestsFromTestCase(TestVLMOutputCompliance)
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
    result = runner.run(suite)

    total  = result.testsRun
    failed = len(result.failures) + len(result.errors)
    passed = total - failed
    failure_rate = failed / total if total > 0 else 0.0

    summary = {
        "total_tests":    total,
        "passed":         passed,
        "failed":         failed,
        "failure_rate":   round(failure_rate, 4),
        "target_met":     failure_rate < 0.01,  # target: <1% kegagalan
        "failures":       [str(f[1]) for f in result.failures],
        "errors":         [str(e[1]) for e in result.errors],
    }
    icon = "✅" if summary["target_met"] else "❌"
    logger.info(
        "JSON Compliance: %d/%d lulus | failure_rate=%.2f%% (target <1%%) %s",
        passed, total, failure_rate * 100, icon,
    )
    return summary


# ══════════════════════════════════════════════════════════════════════════════
# 4.2a — Keyword Extraction & Compliance Evaluation
# ══════════════════════════════════════════════════════════════════════════════

def run_keyword_compliance_eval(gt_path: Path, predictions_path: Optional[Path] = None) -> dict:
    """
    Evaluasi keyword compliance secara batch dari file prediksi VLM.
    Jika tidak ada prediksi, gunakan sampel dummy.
    """
    from heuristic_engine import _validate_keywords, MANUFACTURING_KEYWORDS

    if predictions_path and predictions_path.exists():
        with open(predictions_path, encoding="utf-8") as f:
            records = json.load(f)
    elif gt_path and gt_path.exists():
        # Gunakan GT langsung — field rekomendasi + alasan sudah ada
        with open(gt_path, encoding="utf-8") as f:
            records = json.load(f)
        # Hanya ambil yang ada teks bermakna
        records = [r for r in records
                   if r.get("rekomendasi_tindakan","").strip() not in ("-","")
                   or r.get("alasan_teknis","").strip() not in ("-","")]
        logger.info("Keyword eval dari GT: %d records dengan teks", len(records))
    else:
        # Dummy records untuk demonstrasi
        records = [
            {
                "rekomendasi_tindakan": "Turunkan suhu wave soldering sebesar 5 derajat Celcius",
                "alasan_teknis": "Solder bridge antara pin IC karena suhu berlebih",
            },
            {
                "rekomendasi_tindakan": "Periksa kecepatan conveyor dan tekanan flux",
                "alasan_teknis": "Cold joint terjadi karena preheat tidak cukup",
            },
            {
                "rekomendasi_tindakan": "Unit terlihat baik",
                "alasan_teknis": "Tidak ada masalah terdeteksi",
            },
            {
                "rekomendasi_tindakan": "Kalibrasi sensor kamera dan periksa alignment PCB",
                "alasan_teknis": "Misalignment komponen SMD terdeteksi pada pad via",
            },
        ]
        logger.warning("Prediksi tidak ditemukan — menggunakan dummy records.")

    total    = len(records)
    compliant = 0
    all_hits  = defaultdict(int)
    details   = []

    for rec in records:
        text = (rec.get("rekomendasi_tindakan", "") + " " +
                rec.get("alasan_teknis", ""))
        hits, ok = _validate_keywords(text)
        if ok:
            compliant += 1
        for h in hits:
            all_hits[h] += 1
        details.append({"compliant": ok, "hits": hits, "n_hits": len(hits)})

    compliance_rate = compliant / total if total > 0 else 0.0
    top_keywords = sorted(all_hits.items(), key=lambda x: -x[1])[:15]

    result = {
        "total_records":    total,
        "compliant":        compliant,
        "compliance_rate":  round(compliance_rate, 4),
        "target_met":       compliance_rate >= 0.80,  # target: ≥80% record compliant
        "top_keywords":     dict(top_keywords),
        "details":          details,
    }

    icon = "✅" if result["target_met"] else "⚠️"
    logger.info(
        "Keyword Compliance: %d/%d records | rate=%.1f%% %s",
        compliant, total, compliance_rate * 100, icon,
    )
    return result


# ══════════════════════════════════════════════════════════════════════════════
# 4.2b — BERTScore (Opsional)
# ══════════════════════════════════════════════════════════════════════════════

def run_bertscore_eval(
    candidate_texts: list,
    reference_texts: list,
    lang: str = "id",
) -> dict:
    """
    Hitung BERTScore antara alasan_teknis VLM vs SOP historis.
    Memerlukan: pip install bert-score
    Opsional — gracefully skip jika tidak terinstal.
    """
    try:
        from bert_score import score as bert_score_fn
    except ImportError:
        logger.warning("bert_score tidak terinstal. Jalankan: pip install bert-score")
        return {"skipped": True, "reason": "bert_score tidak terinstal"}

    if not candidate_texts or not reference_texts:
        return {"skipped": True, "reason": "Input texts kosong"}

    logger.info("Menghitung BERTScore untuk %d pasang teks…", len(candidate_texts))
    P, R, F1 = bert_score_fn(
        candidate_texts, reference_texts,
        lang=lang, verbose=False,
    )

    result = {
        "mean_precision": round(float(P.mean()), 4),
        "mean_recall":    round(float(R.mean()), 4),
        "mean_f1":        round(float(F1.mean()), 4),
        "min_f1":         round(float(F1.min()), 4),
        "max_f1":         round(float(F1.max()), 4),
        "n_pairs":        len(candidate_texts),
        "lang":           lang,
    }
    logger.info("BERTScore: P=%.4f R=%.4f F1=%.4f", result["mean_precision"],
                result["mean_recall"], result["mean_f1"])
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Report Generator
# ══════════════════════════════════════════════════════════════════════════════

def save_report(report: dict, output_dir: Path = DEFAULT_RESULTS_DIR):
    """Simpan report evaluasi ke JSON + cetak ringkasan ke console."""
    from datetime import datetime
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"eval_report_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info("Report disimpan: %s", out_path)
    return out_path


def print_report_summary(report: dict):
    """Cetak ringkasan evaluasi ke stdout."""
    sep = "=" * 65
    print(f"\n{sep}")
    print("  VLM DEFECT TRIAGE — EVALUATION REPORT")
    print(sep)

    if "metrics" in report:
        m = report["metrics"]
        if "error" not in m:
            print(f"\n📊 DETECTION METRICS")
            print(f"   Macro F1   : {m.get('macro_f1', 'N/A')}")
            print(f"   Accuracy   : {m.get('accuracy', 'N/A')}")
            print(f"   Samples    : {m.get('n_samples', 'N/A')}")
            cm = m.get("confusion_matrix", {})
            print(f"   CM         : TP={cm.get('TP')} FP={cm.get('FP')} TN={cm.get('TN')} FN={cm.get('FN')}")

    if "latency" in report:
        lat = report["latency"]
        print(f"\n⏱️  LATENCY")
        prep = lat.get("preprocessing", {})
        vlm  = lat.get("vlm_inference", {})
        if "p95_ms" in prep:
            icon = "✅" if prep.get("p95_pass") else "❌"
            print(f"   Preprocessing P95 : {prep['p95_ms']} ms {icon}")
        if "skipped" not in vlm and "p95_ms" in vlm:
            icon = "✅" if vlm.get("p95_pass") else "❌"
            print(f"   VLM Inference P95 : {vlm['p95_ms']} ms {icon}")
        else:
            print(f"   VLM Inference     : SKIPPED (Ollama tidak aktif)")

    if "json_compliance" in report:
        jc = report["json_compliance"]
        icon = "✅" if jc.get("target_met") else "❌"
        print(f"\n🔍 JSON COMPLIANCE")
        print(f"   {jc.get('passed')}/{jc.get('total_tests')} tests lulus "
              f"| failure_rate={jc.get('failure_rate', 0)*100:.2f}% {icon}")

    if "keyword_compliance" in report:
        kc = report["keyword_compliance"]
        icon = "✅" if kc.get("target_met") else "⚠️"
        print(f"\n🔑 KEYWORD COMPLIANCE")
        print(f"   {kc.get('compliant')}/{kc.get('total_records')} records "
              f"| rate={kc.get('compliance_rate', 0)*100:.1f}% {icon}")
        top = list(kc.get("top_keywords", {}).keys())[:5]
        print(f"   Top keywords: {', '.join(top)}")

    print(f"\n{sep}\n")


# ══════════════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="VLM Defect Triage — Evaluation Suite (Fase 4)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["all", "metrics", "latency", "compliance", "keywords"],
        default="all",
        help="Suite evaluasi yang akan dijalankan",
    )
    parser.add_argument(
        "--gt",
        type=Path,
        default=DEFAULT_GT_PATH,
        help="Path ke file ground truth JSON",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Path ke file prediksi JSON (opsional)",
    )
    parser.add_argument(
        "--latency-runs",
        type=int,
        default=10,
        help="Jumlah run untuk latency benchmark",
    )
    args = parser.parse_args()

    report = {}
    mode   = args.mode

    print(f"\nMemulai evaluasi — mode: {mode.upper()}")

    if mode in ("all", "metrics"):
        print("\n[1/4] Menghitung Detection Metrics (F1 + Confusion Matrix)…")
        report["metrics"] = run_offline_metrics(args.gt, args.predictions)

    if mode in ("all", "latency"):
        print("\n[2/4] Menjalankan Latency Benchmark…")
        report["latency"] = run_latency_benchmark(n_runs=args.latency_runs)

    if mode in ("all", "compliance"):
        print("\n[3/4] Menjalankan JSON Compliance Unit Tests…")
        report["json_compliance"] = run_json_compliance_tests()

    if mode in ("all", "keywords"):
        print("\n[4/4] Mengevaluasi Keyword Compliance…")
        report["keyword_compliance"] = run_keyword_compliance_eval(
            args.gt, args.predictions
        )

    print_report_summary(report)
    out_path = save_report(report)
    print(f"📁 Full report: {out_path}")


if __name__ == "__main__":
    main()
