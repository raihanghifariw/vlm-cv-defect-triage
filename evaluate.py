"""
Evaluation and Validation Suite
Covers all metrics required by the blueprint:

  4.1 Performance and Latency
      - Macro F1-Score + Confusion Matrix (sklearn)
      - P-95 Latency Monitor (percentile from latency log)
      - JSON Compliance Check (unit tests for VLM output structure)

  4.2 Explainability Quality (Without RL)
      - Keyword extraction and compliance rate
      - (Optional) BERTScore for alasan_teknis vs historical SOP

Usage:
  python evaluate.py                          # run all suites
  python evaluate.py --mode latency           # latency test only
  python evaluate.py --mode compliance        # JSON compliance only
  python evaluate.py --mode metrics           # F1 + confusion matrix only (simulated)
  python evaluate.py --mode keywords          # keyword compliance only
  python evaluate.py --mode realmetrics       # real F1 from inspection_history.db
  python evaluate.py --mode realmetrics --days 30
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

# Path setup
ROOT_DIR = Path(__file__).parent
sys.path.insert(0, str(ROOT_DIR / "modules"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [EVAL] %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_GT_PATH    = ROOT_DIR / "data" / "ground_truth" / "eval_labels.json"
DEFAULT_RESULTS_DIR = ROOT_DIR / "logs"
DEFAULT_RESULTS_DIR.mkdir(exist_ok=True)


# Confusion Matrix and Macro F1-Score

def compute_confusion_matrix(y_true: list, y_pred: list) -> dict:
    """Compute binary confusion matrix (DEFECT vs PASS) using pure numpy (no sklearn)."""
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
    """Compute Precision, Recall, F1 per class + Macro F1.
    Supports multi-class (PASS, DEFECT, UNCERTAIN)."""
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
    """Offline evaluation: compare ground truth vs saved VLM predictions.

    If predictions_path is not provided, generate dummy predictions from GT
    (for structural demonstration).
    GT format: list of {filename, status_cacat, ...}
    Predictions format: list of {filename, verdict, ...}
    """
    if not gt_path.exists():
        logger.warning("GT file not found: %s -- skipping metrics.", gt_path)
        return {"error": "GT file not found"}

    with open(gt_path, encoding="utf-8") as f:
        gt_records = json.load(f)

    y_true = [r.get("status_cacat", "UNKNOWN") for r in gt_records]

    if predictions_path and predictions_path.exists():
        with open(predictions_path, encoding="utf-8") as f:
            pred_records = json.load(f)
        pred_map = {r["filename"]: r.get("verdict", "UNKNOWN") for r in pred_records}
        y_pred = [pred_map.get(r["filename"], "UNKNOWN") for r in gt_records]
        logger.info("Loaded %d predictions from %s", len(pred_records), predictions_path)
    else:
        # Simulate realistic predictions mirroring GT distribution.
        # Model is correct 80% for DEFECT, 90% for PASS.
        logger.warning("Predictions not found -- using realistic simulation.")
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


# P-95 Latency Monitor

class LatencyTracker:
    """Record inference latencies and compute percentile statistics."""

    def __init__(self, target_p95_ms: float = 3000.0):
        self._samples: list[float] = []
        self.target_p95_ms = target_p95_ms

    def record(self, latency_ms: float):
        self._samples.append(latency_ms)

    def stats(self) -> dict:
        if not self._samples:
            return {"error": "No latency data"}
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
        status = "PASS" if s["p95_pass"] else "FAIL"
        logger.info(
            "Latency Report: mean=%.0fms | P95=%.0fms | P99=%.0fms | target=%.0fms [%s]",
            s["mean_ms"], s["p95_ms"], s["p99_ms"], s["target_p95_ms"], status,
        )
        return s


def run_latency_benchmark(n_warmup: int = 2, n_runs: int = 10) -> dict:
    """Benchmark latency for preprocessing + VLM inference.
    VLM benchmark requires Ollama running; preprocessing can run standalone."""
    from preprocessor import run_pipeline
    from modules.data_augmentation import _create_synthetic_samples
    import tempfile

    tracker_prep = LatencyTracker(target_p95_ms=200.0)  # preprocessing target: < 200ms
    tracker_vlm  = LatencyTracker(target_p95_ms=3000.0)  # VLM target: < 3s

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        sample_files = _create_synthetic_samples(tmp_path, n=max(n_runs, 5))

        logger.info("Starting preprocessing benchmark (%d runs)...", n_runs)
        for i, src in enumerate(sample_files[:n_runs]):
            t0 = time.perf_counter()
            run_pipeline(src)
            elapsed = (time.perf_counter() - t0) * 1000
            if i >= n_warmup:
                tracker_prep.record(elapsed)

    prep_stats = tracker_prep.stats()
    status = "PASS" if prep_stats.get("p95_pass") else "FAIL"
    logger.info("Preprocessing P95: %.1f ms (target <200 ms) [%s]",
                prep_stats.get("p95_ms", 0), status)

    from vlm_engine import check_ollama_health, analyze_image
    from preprocessor import encode_to_base64
    import cv2, numpy as np

    vlm_stats = {"skipped": True, "reason": "Ollama not running"}
    if check_ollama_health():
        logger.info("Starting VLM inference benchmark (%d runs)...", n_runs)
        dummy_img = np.full((640, 640, 3), 128, dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", dummy_img)
        import base64
        b64 = base64.b64encode(buf).decode("utf-8")

        for i in range(n_runs + n_warmup):
            result = analyze_image(b64)
            if i >= n_warmup:
                tracker_vlm.record(result.latency_ms)

        vlm_stats = tracker_vlm.stats()
        status = "PASS" if vlm_stats.get("p95_pass") else "FAIL"
        logger.info("VLM Inference P95: %.1f ms (target <3000 ms) [%s]",
                    vlm_stats.get("p95_ms", 0), status)
    else:
        logger.warning("Ollama not running -- VLM latency benchmark skipped.")

    return {"preprocessing": prep_stats, "vlm_inference": vlm_stats}


# JSON Compliance Unit Tests

REQUIRED_JSON_KEYS = {
    "status_cacat", "jenis_cacat", "probabilitas",
    "alasan_teknis", "dampak_kpi", "rekomendasi_tindakan",
}

VALID_STATUSES = {"PASS", "DEFECT", "UNKNOWN"}


class TestVLMOutputCompliance(unittest.TestCase):
    """Unit tests validating that the VLM parser produces output conforming to the schema.
    Target: parse failure rate < 1%."""

    def _load_parser(self):
        from vlm_engine import parse_vlm_output
        return parse_vlm_output

    def test_clean_json_parse(self):
        """Clean JSON must always parse successfully."""
        parse = self._load_parser()
        raw = json.dumps({
            "status_cacat": "DEFECT",
            "jenis_cacat": "Solder Bridge",
            "probabilitas": 0.92,
            "alasan_teknis": "Solder bridge between pins 4 and 5",
            "dampak_kpi": "FPY decrease",
            "rekomendasi_tindakan": "Reduce temperature by 5 degrees",
        })
        result, ok = parse(raw)
        self.assertTrue(ok, "Clean JSON must parse successfully")
        self.assertIsNotNone(result)
        self.assertIn("status_cacat", result)

    def test_json_inside_prose(self):
        """JSON embedded in prose text must still be extractable."""
        parse = self._load_parser()
        raw = ('Here is my analysis: {"status_cacat": "PASS", "jenis_cacat": null, '
               '"probabilitas": 0.97, "alasan_teknis": "ok", '
               '"dampak_kpi": "none", "rekomendasi_tindakan": "proceed"}. Thank you.')
        result, ok = parse(raw)
        self.assertTrue(ok)
        self.assertEqual(result["status_cacat"], "PASS")

    def test_markdown_code_block(self):
        """JSON inside a markdown code block must be extractable."""
        parse = self._load_parser()
        raw = ('```json\n{"status_cacat": "DEFECT", "jenis_cacat": "Cold Joint", '
               '"probabilitas": 0.75, "alasan_teknis": "cold solder joint", '
               '"dampak_kpi": "FPY drop", "rekomendasi_tindakan": "increase temperature"}\n```')
        result, ok = parse(raw)
        self.assertTrue(ok)
        self.assertEqual(result["jenis_cacat"], "Cold Joint")

    def test_probability_clamped(self):
        """Probability values outside [0,1] must be clamped."""
        parse = self._load_parser()
        raw = json.dumps({
            "status_cacat": "DEFECT", "jenis_cacat": "void",
            "probabilitas": 1.5,  # above 1
            "alasan_teknis": "x", "dampak_kpi": "x", "rekomendasi_tindakan": "x",
        })
        result, _ = parse(raw)
        self.assertLessEqual(result["probabilitas"], 1.0)
        self.assertGreaterEqual(result["probabilitas"], 0.0)

    def test_status_normalized_uppercase(self):
        """status_cacat must be normalized to uppercase."""
        parse = self._load_parser()
        raw = json.dumps({
            "status_cacat": "defect", "jenis_cacat": "scratch",
            "probabilitas": 0.6,
            "alasan_teknis": "x", "dampak_kpi": "x", "rekomendasi_tindakan": "x",
        })
        result, _ = parse(raw)
        self.assertIn(result["status_cacat"], {"DEFECT", "PASS", "UNKNOWN"})

    def test_required_keys_present(self):
        """All required keys must be present in parsed output."""
        parse = self._load_parser()
        raw = json.dumps({
            "status_cacat": "PASS", "jenis_cacat": None,
            "probabilitas": 0.95,
            "alasan_teknis": "ok", "dampak_kpi": "-", "rekomendasi_tindakan": "-",
        })
        result, ok = parse(raw)
        self.assertTrue(ok)
        for key in REQUIRED_JSON_KEYS:
            self.assertIn(key, result, f"Key '{key}' missing from output")

    def test_completely_invalid_text(self):
        """Free text with no JSON must return parse_success=False."""
        parse = self._load_parser()
        result, ok = parse("Sorry, I cannot analyze this image.")
        self.assertFalse(ok, "Text without JSON must return parse_success=False")


def run_json_compliance_tests() -> dict:
    """Run all JSON compliance unit tests and return a summary."""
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
        "target_met":     failure_rate < 0.01,  # target: < 1% failure
        "failures":       [str(f[1]) for f in result.failures],
        "errors":         [str(e[1]) for e in result.errors],
    }
    status = "PASS" if summary["target_met"] else "FAIL"
    logger.info(
        "JSON Compliance: %d/%d passed | failure_rate=%.2f%% (target <1%%) [%s]",
        passed, total, failure_rate * 100, status,
    )
    return summary


# Keyword Extraction and Compliance Evaluation

def run_keyword_compliance_eval(gt_path: Path, predictions_path: Optional[Path] = None) -> dict:
    """Batch keyword compliance evaluation from VLM prediction file.
    Falls back to dummy samples if no predictions are found."""
    from heuristic_engine import _validate_keywords, MANUFACTURING_KEYWORDS

    if predictions_path and predictions_path.exists():
        with open(predictions_path, encoding="utf-8") as f:
            records = json.load(f)
    elif gt_path and gt_path.exists():
        # Use GT directly -- rekomendasi_tindakan and alasan_teknis fields
        with open(gt_path, encoding="utf-8") as f:
            records = json.load(f)
        # Only keep records with meaningful text
        records = [r for r in records
                   if r.get("rekomendasi_tindakan","").strip() not in ("-","")
                   or r.get("alasan_teknis","").strip() not in ("-","")]
        logger.info("Keyword eval from GT: %d records with text", len(records))
    else:
        # Dummy records for demonstration
        records = [
            {
                "rekomendasi_tindakan": "Reduce wave soldering temperature by 5 degrees Celsius",
                "alasan_teknis": "Solder bridge between IC pins due to excess temperature",
            },
            {
                "rekomendasi_tindakan": "Check conveyor speed and flux pressure",
                "alasan_teknis": "Cold joint occurred due to insufficient preheat",
            },
            {
                "rekomendasi_tindakan": "Unit looks normal",
                "alasan_teknis": "No issues detected",
            },
            {
                "rekomendasi_tindakan": "Calibrate camera sensor and check PCB alignment",
                "alasan_teknis": "SMD component misalignment detected on pad via",
            },
        ]
        logger.warning("Predictions not found -- using dummy records.")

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
        "target_met":       compliance_rate >= 0.80,  # target: >= 80% compliant
        "top_keywords":     dict(top_keywords),
        "details":          details,
    }

    status = "PASS" if result["target_met"] else "WARN"
    logger.info(
        "Keyword Compliance: %d/%d records | rate=%.1f%% [%s]",
        compliant, total, compliance_rate * 100, status,
    )
    return result


# BERTScore (Optional)

def run_bertscore_eval(
    candidate_texts: list,
    reference_texts: list,
    lang: str = "id",
) -> dict:
    """Compute BERTScore between alasan_teknis VLM output and historical SOP.
    Requires: pip install bert-score. Gracefully skipped if not installed."""
    try:
        from bert_score import score as bert_score_fn
    except ImportError:
        logger.warning("bert_score not installed. Run: pip install bert-score")
        return {"skipped": True, "reason": "bert_score not installed"}

    if not candidate_texts or not reference_texts:
        return {"skipped": True, "reason": "Input texts are empty"}

    logger.info("Computing BERTScore for %d text pairs...", len(candidate_texts))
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


# Report Generator

def save_report(report: dict, output_dir: Path = DEFAULT_RESULTS_DIR):
    """Save evaluation report to JSON and print summary to console."""
    from datetime import datetime
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"eval_report_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info("Report saved: %s", out_path)
    return out_path


def print_report_summary(report: dict):
    """Print evaluation summary to stdout."""
    sep = "=" * 65
    print(f"\n{sep}")
    print("  VLM DEFECT TRIAGE -- EVALUATION REPORT")
    print(sep)

    if "metrics" in report:
        m = report["metrics"]
        if "error" not in m:
            print(f"\nDETECTION METRICS")
            print(f"   Macro F1   : {m.get('macro_f1', 'N/A')}")
            print(f"   Accuracy   : {m.get('accuracy', 'N/A')}")
            print(f"   Samples    : {m.get('n_samples', 'N/A')}")
            cm = m.get("confusion_matrix", {})
            print(f"   CM         : TP={cm.get('TP')} FP={cm.get('FP')} TN={cm.get('TN')} FN={cm.get('FN')}")

    if "latency" in report:
        lat = report["latency"]
        print(f"\nLATENCY")
        prep = lat.get("preprocessing", {})
        vlm  = lat.get("vlm_inference", {})
        if "p95_ms" in prep:
            status = "PASS" if prep.get("p95_pass") else "FAIL"
            print(f"   Preprocessing P95 : {prep['p95_ms']} ms [{status}]")
        if "skipped" not in vlm and "p95_ms" in vlm:
            status = "PASS" if vlm.get("p95_pass") else "FAIL"
            print(f"   VLM Inference P95 : {vlm['p95_ms']} ms [{status}]")
        else:
            print(f"   VLM Inference     : SKIPPED (Ollama not running)")

    if "json_compliance" in report:
        jc = report["json_compliance"]
        status = "PASS" if jc.get("target_met") else "FAIL"
        print(f"\nJSON COMPLIANCE")
        print(f"   {jc.get('passed')}/{jc.get('total_tests')} tests passed "
              f"| failure_rate={jc.get('failure_rate', 0)*100:.2f}% [{status}]")

    if "keyword_compliance" in report:
        kc = report["keyword_compliance"]
        status = "PASS" if kc.get("target_met") else "WARN"
        print(f"\nKEYWORD COMPLIANCE")
        print(f"   {kc.get('compliant')}/{kc.get('total_records')} records "
              f"| rate={kc.get('compliance_rate', 0)*100:.1f}% [{status}]")
        top = list(kc.get("top_keywords", {}).keys())[:5]
        print(f"   Top keywords: {', '.join(top)}")

    print(f"\n{sep}\n")


def run_realmetrics(days: int = 30) -> dict:
    """Compute real metrics from inspection_history.db + feedback.

    Requires:
      - modules/db.py (inspection_history.db)
      - At least 5 feedback records to compute real F1

    Returns dict with macro_f1, false_negative_rate, defect_rate,
    p95_latency_ms, cv_override_rate, keyword_compliance_rate.
    """
    try:
        from db import query_metrics, db_size_mb
    except ImportError:
        logger.error("modules/db.py not found — run this after executing sqlite_persistence.md")
        return {"error": "db module not available"}

    metrics = query_metrics(days=days)

    if metrics.get("total", 0) == 0:
        return {"error": "no_data", "days": days,
                "hint": "Run some analyses first, then submit feedback via the app UI"}

    logger.info(
        "Real metrics (last %d days): total=%d defect_rate=%.1f%% "
        "p95=%.0fms macro_f1=%s fn_rate=%s",
        days, metrics["total"],
        metrics.get("defect_rate", 0) * 100,
        metrics.get("p95_latency_ms", 0),
        metrics.get("macro_f1", "N/A (need >= 5 feedback records)"),
        metrics.get("false_negative_rate", "N/A"),
    )

    db_mb = db_size_mb()
    metrics["db_size_mb"] = db_mb
    metrics["source"] = "inspection_history.db"

    if metrics.get("macro_f1") is None:
        metrics["macro_f1_note"] = (
            f"Need >= 5 feedback records. Currently {metrics.get('feedback_count', 0)}. "
            "Submit feedback via Inspector Feedback UI in the app."
        )

    return metrics


# CLI Entry Point

def main():
    parser = argparse.ArgumentParser(
        description="VLM Defect Triage -- Evaluation Suite",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["all", "metrics", "latency", "compliance", "keywords", "realmetrics"],
        default="all",
        help="Evaluation suite to run",
    )
    parser.add_argument(
        "--gt",
        type=Path,
        default=DEFAULT_GT_PATH,
        help="Path to ground truth JSON file",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Path to predictions JSON file (optional)",
    )
    parser.add_argument(
        "--latency-runs",
        type=int,
        default=10,
        help="Number of runs for latency benchmark",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=30,
        help="Days of history for --mode realmetrics (default: 30)",
    )
    args = parser.parse_args()

    report = {}
    mode   = args.mode

    print(f"\nStarting evaluation -- mode: {mode.upper()}")

    # Real metrics from DB (sqlite_persistence.md)
    if mode == "realmetrics":
        print(f"\nQuerying inspection_history.db (last {args.days} days)...")
        rm = run_realmetrics(days=args.days)
        report["realmetrics"] = rm
        print(f"\nREAL METRICS (last {args.days} days)")
        print(f"   Total inspections : {rm.get('total', 'N/A')}")
        print(f"   Defect rate       : {rm.get('defect_rate', 0)*100:.1f}%")
        print(f"   UNCERTAIN rate    : {rm.get('uncertain_rate', 0)*100:.1f}%")
        print(f"   CV override rate  : {rm.get('cv_override_rate', 0)*100:.1f}%")
        print(f"   Parse failure rate: {rm.get('parse_failure_rate', 0)*100:.1f}%")
        print(f"   Keyword compliance: {rm.get('keyword_compliance_rate', 0)*100:.1f}%")
        print(f"   P50 latency       : {rm.get('p50_latency_ms', 0):.0f} ms")
        print(f"   P95 latency       : {rm.get('p95_latency_ms', 0):.0f} ms")
        f1 = rm.get("macro_f1")
        if f1 is not None:
            print(f"   Macro F1 (real)   : {f1:.4f}")
            print(f"   False neg rate    : {rm.get('false_negative_rate', 'N/A')}")
        else:
            print(f"   Macro F1          : {rm.get('macro_f1_note', 'Need >= 5 feedback records')}")
        print(f"   DB size           : {rm.get('db_size_mb', 0):.1f} MB")
        out_path = save_report(report)
        print(f"\nFull report: {out_path}")
        return

    if mode in ("all", "metrics"):
        print("\n[1/4] Computing Detection Metrics (F1 + Confusion Matrix)...")
        report["metrics"] = run_offline_metrics(args.gt, args.predictions)

    if mode in ("all", "latency"):
        print("\n[2/4] Running Latency Benchmark...")
        report["latency"] = run_latency_benchmark(n_runs=args.latency_runs)

    if mode in ("all", "compliance"):
        print("\n[3/4] Running JSON Compliance Unit Tests...")
        report["json_compliance"] = run_json_compliance_tests()

    if mode in ("all", "keywords"):
        print("\n[4/4] Evaluating Keyword Compliance...")
        report["keyword_compliance"] = run_keyword_compliance_eval(
            args.gt, args.predictions
        )

    print_report_summary(report)
    out_path = save_report(report)
    print(f"Full report: {out_path}")


if __name__ == "__main__":
    main()
