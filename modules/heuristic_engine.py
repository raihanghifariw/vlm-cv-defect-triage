"""
Fase 1.4 - Heuristic Rules Engine & KPI Mapper
Tanggung jawab:
  - Terima output VLMResult dan petakan ke KPI operasional pabrik
  - Rules-Based Engine: threshold probabilitas, kategori cacat, severity
  - Keyword validation: pastikan rekomendasi mengandung istilah teknis manufacturing
  - Generate tindakan operasional terstruktur (Action Plan)
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ── Kamus Teknis Manufacturing (Fase 4.2) ────────────────────────────────────
MANUFACTURING_KEYWORDS = {
    # Proses soldering
    "suhu", "temperature", "wave soldering", "reflow", "flux", "timah", "solder",
    "soldering", "peak temperature", "preheat", "spi", "paste",
    # Mekanik / konveyor
    "conveyor", "kecepatan", "speed", "tekanan", "pressure", "tension",
    "vibration", "getaran", "alignment", "torque", "force",
    # Elektronik & PCB
    "pcb", "smd", "ic", "resistor", "kapasitor", "transistor", "diode",
    "pad", "via", "trace", "pin", "lead", "nozzle", "pick-and-place",
    # Cacat PCB
    "solder bridge", "cold joint", "tombstoning", "void", "short circuit",
    "open circuit", "misalignment", "scratch", "crack", "contamination",
    # Cacat Display / Glass
    "glass", "kaca", "panel", "display", "layar", "oca", "lamination",
    "laminasi", "bubble", "gelembung", "delamination", "coating", "edge",
    "autoclave", "bonding", "optical", "light leakage",
    # Cacat Mekanikal
    "screw", "baut", "housing", "casing", "bracket", "connector", "konektor",
    "ribbon", "fpc", "zif", "gap", "seam", "snap-fit", "clip", "mold",
    "misaligned", "fastener", "chassis",
    # KPI pabrik
    "fpy", "first pass yield", "rma", "dppm", "scrap", "rework",
    "cycle time", "throughput", "yield", "takt time", "reject",
    # Tindakan
    "kalibrasi", "calibrate", "inspection", "inspeksi", "pembersihan",
    "penggantian", "adjustment", "penyesuaian", "turunkan", "naikkan",
    "reduce", "increase", "verify", "periksa", "replace", "check",
}

# ── Kategori & Severity Cacat ─────────────────────────────────────────────────
DEFECT_SEVERITY_MAP = {
    # ── CRITICAL: stop line immediately ───────────────────────────────────────
    "solder bridge":          "CRITICAL",
    "solder short":           "CRITICAL",
    "short circuit":          "CRITICAL",
    "open circuit":           "CRITICAL",
    "missing component":      "CRITICAL",
    "missing part":           "CRITICAL",
    "pcb crack":              "CRITICAL",
    "broken":                 "CRITICAL",
    "edge crack":             "CRITICAL",
    "delamination":           "CRITICAL",
    "missing screw":          "CRITICAL",
    "missing fastener":       "CRITICAL",
    "bent pin":               "CRITICAL",
    "broken connector":       "CRITICAL",
    # ── MAJOR: rework required ────────────────────────────────────────────────
    "cold joint":             "MAJOR",
    "cold solder":            "MAJOR",
    "tombstoning":            "MAJOR",
    "misalignment":           "MAJOR",
    "misaligned":             "MAJOR",
    "lifted pad":             "MAJOR",
    "component shift":        "MAJOR",
    "missing wire":           "MAJOR",
    "cable swap":             "MAJOR",
    "bent wire":              "MAJOR",
    "misaligned connector":   "MAJOR",
    "gap defect":             "MAJOR",
    "seam defect":            "MAJOR",
    "gap":                    "MAJOR",
    "bubble":                 "MAJOR",
    "dust bubble":            "MAJOR",
    "inclusion":              "MAJOR",
    # ── MINOR: monitor and log ────────────────────────────────────────────────
    "void":                   "MINOR",
    "scratch":                "MINOR",
    "surface scratch":        "MINOR",
    "flux residue":           "MINOR",
    "contamination":          "MINOR",
    "cosmetic defect":        "MINOR",
    "discoloration":          "MINOR",
    "stain":                  "MINOR",
    "mark":                   "MINOR",
    "pitted":                 "MINOR",
    "crazing":                "MINOR",
    "patches":                "MINOR",
}

# ── Threshold KPI ─────────────────────────────────────────────────────────────
KPI_THRESHOLDS = {
    # Threshold untuk memutuskan DEFECT vs UNCERTAIN vs PASS
    "probability_defect_high":    0.70,  # prob >= ini → DEFECT konfiden tinggi
    "probability_defect_low":     0.50,  # prob >= ini → DEFECT tapi perlu verifikasi
    "probability_pass":           0.55,  # prob DEFECT < ini → override ke UNCERTAIN
    "probability_pass_confident": 0.75,  # prob PASS >= ini → PASS konfiden tinggi
    # Threshold severity dari probabilitas (jika jenis_cacat tidak dikenali)
    "probability_defect_critical": 0.85,
    "probability_defect_major":    0.70,
    "probability_defect_minor":    0.50,
    # FPY impact estimates
    "fpy_impact_critical_pct":     2.0,
    "fpy_impact_major_pct":        0.8,
    "fpy_impact_minor_pct":        0.2,
}

# ── Data Structures ───────────────────────────────────────────────────────────
@dataclass
class KPIReport:
    """Output terstruktur dari Heuristic Engine."""
    # Keputusan akhir
    final_verdict:        str   = "UNKNOWN"   # PASS / DEFECT / UNCERTAIN
    severity:             str   = "N/A"       # CRITICAL / MAJOR / MINOR / N/A
    confidence_level:     str   = "LOW"       # HIGH / MEDIUM / LOW

    # KPI impact
    fpy_impact_pct:       float = 0.0
    kpi_flags:            list  = field(default_factory=list)  # list string flag

    # Tindakan
    action_plan:          list  = field(default_factory=list)  # list string instruksi
    escalate_to_engineer: bool  = False
    stop_line_recommended: bool = False

    # Validasi explainability
    keyword_hits:         list  = field(default_factory=list)
    keyword_compliance:   bool  = False

    # Metadata
    vlm_status:           str   = ""
    vlm_probability:      float = 0.0
    jenis_cacat:          Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "final_verdict":           self.final_verdict,
            "severity":                self.severity,
            "confidence_level":        self.confidence_level,
            "fpy_impact_pct":          self.fpy_impact_pct,
            "kpi_flags":               self.kpi_flags,
            "action_plan":             self.action_plan,
            "escalate_to_engineer":    self.escalate_to_engineer,
            "stop_line_recommended":   self.stop_line_recommended,
            "keyword_compliance":      self.keyword_compliance,
            "keyword_hits":            self.keyword_hits,
            "vlm_status":              self.vlm_status,
            "vlm_probability":         self.vlm_probability,
            "jenis_cacat":             self.jenis_cacat,
        }


# ── Rules Engine ─────────────────────────────────────────────────────────────

def _determine_severity(jenis_cacat: Optional[str]) -> str:
    """Lookup severity dari kamus cacat (case-insensitive, partial match)."""
    if not jenis_cacat:
        return "UNKNOWN"
    jenis_lower = jenis_cacat.lower()
    for defect_key, sev in DEFECT_SEVERITY_MAP.items():
        if defect_key in jenis_lower:
            return sev
    return "UNKNOWN"


def _determine_confidence(probability: float, status: str) -> str:
    """Tetapkan confidence level berdasarkan probabilitas VLM."""
    if status == "PASS":
        if probability >= 0.85:
            return "HIGH"
        elif probability >= 0.70:
            return "MEDIUM"
        return "LOW"
    else:  # DEFECT atau UNKNOWN
        if probability >= 0.80:
            return "HIGH"
        elif probability >= 0.60:
            return "MEDIUM"
        return "LOW"


def _validate_keywords(text: str) -> tuple[list, bool]:
    """
    Fase 4.2: Periksa apakah teks rekomendasi mengandung kata kunci teknis pabrik.
    Returns (keyword_hits, is_compliant)
    """
    if not text:
        return [], False
    text_lower = text.lower()
    hits = [kw for kw in MANUFACTURING_KEYWORDS if kw in text_lower]
    is_compliant = len(hits) >= 2  # minimal 2 kata kunci teknis
    return hits, is_compliant


def _build_action_plan(severity: str, jenis_cacat: Optional[str], rekomendasi: str) -> list:
    """Susun daftar tindakan berurutan berdasarkan severity."""
    actions = []

    if severity == "CRITICAL":
        actions.append("🚨 STOP LINE SEGERA — eskalasi ke Line Supervisor")
        actions.append("🔒 Karantina batch produksi saat ini untuk inspeksi penuh")
        actions.append(f"🔧 Tindakan VLM: {rekomendasi}")
        actions.append("📋 Isi Defect Report Form sebelum restart lini")

    elif severity == "MAJOR":
        actions.append("⚠️  Keluarkan unit dari lini untuk rework station")
        actions.append(f"🔧 Tindakan VLM: {rekomendasi}")
        actions.append("📊 Update counter defect di MES/ERP system")
        actions.append("👁️  Tingkatkan sampling rate inspeksi ke 100% selama 30 menit")

    elif severity == "MINOR":
        actions.append(f"📝 Catat defect minor: {jenis_cacat or 'tidak teridentifikasi'}")
        actions.append(f"🔧 Tindakan VLM: {rekomendasi}")
        actions.append("📈 Monitor trend — jika muncul >3x, eskalasi ke Major")

    else:  # UNKNOWN severity tapi DEFECT
        actions.append(f"🔧 Tindakan VLM: {rekomendasi}")
        actions.append("👁️  Review manual oleh QC Inspector")

    return actions


def _estimate_fpy_impact(severity: str, probability: float) -> float:
    """Estimasi penurunan FPY (%) berdasarkan severity dan probabilitas."""
    base_map = {
        "CRITICAL": KPI_THRESHOLDS["fpy_impact_critical_pct"],
        "MAJOR":    KPI_THRESHOLDS["fpy_impact_major_pct"],
        "MINOR":    KPI_THRESHOLDS["fpy_impact_minor_pct"],
        "UNKNOWN":  0.5,
    }
    base = base_map.get(severity, 0.0)
    return round(base * probability, 3)


# ── Entry Point ───────────────────────────────────────────────────────────────

def evaluate(vlm_result) -> KPIReport:
    """
    Terima VLMResult, jalankan rules engine, kembalikan KPIReport.

    Logika keputusan yang diperbaiki:
    ─────────────────────────────────────────────────────────────────────
    VLM says DEFECT:
      prob >= 0.70  → DEFECT (konfiden)
      prob 0.50–0.69 → DEFECT (perlu verifikasi, severity max MAJOR)
      prob < 0.50   → UNCERTAIN (jangan pass komponen yang meragukan)

    VLM says PASS:
      prob >= 0.75  → PASS (konfiden)
      prob < 0.75   → UNCERTAIN (VLM tidak yakin, jangan loloskan begitu saja)

    VLM says UNKNOWN / parse gagal:
      → selalu UNCERTAIN (lebih aman daripada PASS)
    ─────────────────────────────────────────────────────────────────────
    Prinsip: lebih baik false positive (UNCERTAIN yg sebenarnya ok)
             daripada false negative (PASS yg sebenarnya defect).
    """
    report = KPIReport(
        vlm_status      = vlm_result.status_cacat,
        vlm_probability = vlm_result.probabilitas,
        jenis_cacat     = vlm_result.jenis_cacat,
    )

    status = vlm_result.status_cacat
    prob   = vlm_result.probabilitas

    # ── Rule 1: Keputusan berdasarkan status + probability ────────────────────
    if status == "DEFECT":
        if prob >= KPI_THRESHOLDS["probability_defect_low"]:
            report.final_verdict = "DEFECT"
        else:
            # Probabilitas terlalu rendah — tidak cukup bukti untuk DEFECT
            # Jangan loloskan begitu saja: UNCERTAIN → manual review
            report.final_verdict = "UNCERTAIN"
            report.kpi_flags.append(f"LOW_DEFECT_CONFIDENCE_{prob:.0%}")

    elif status == "PASS":
        if prob >= KPI_THRESHOLDS["probability_pass_confident"]:
            report.final_verdict = "PASS"
        else:
            # PASS dengan keyakinan rendah — wajib cek manual
            report.final_verdict = "UNCERTAIN"
            report.kpi_flags.append(f"LOW_PASS_CONFIDENCE_{prob:.0%}")

    else:
        # UNKNOWN / parse fail — jangan pernah jadi PASS otomatis
        report.final_verdict = "UNCERTAIN"
        report.kpi_flags.append("UNKNOWN_VLM_STATUS")

    # ── Rule 2: Severity mapping (hanya untuk DEFECT) ─────────────────────────
    if report.final_verdict == "DEFECT":
        report.severity = _determine_severity(vlm_result.jenis_cacat)
        if report.severity == "UNKNOWN":
            # Fallback dari probabilitas
            if prob >= KPI_THRESHOLDS["probability_defect_critical"]:
                report.severity = "CRITICAL"
            elif prob >= KPI_THRESHOLDS["probability_defect_major"]:
                report.severity = "MAJOR"
            else:
                report.severity = "MINOR"
            report.kpi_flags.append("SEVERITY_INFERRED_FROM_PROB")
        # DEFECT dengan prob rendah (0.50–0.69): cap severity ke MAJOR maksimal
        if prob < KPI_THRESHOLDS["probability_defect_high"] and report.severity == "CRITICAL":
            report.severity = "MAJOR"
            report.kpi_flags.append("SEVERITY_DOWNGRADED_LOW_PROB")

    # ── Rule 3: Confidence level ──────────────────────────────────────────────
    report.confidence_level = _determine_confidence(prob, status)

    # ── Rule 4: FPY impact ────────────────────────────────────────────────────
    if report.final_verdict == "DEFECT":
        report.fpy_impact_pct = _estimate_fpy_impact(report.severity, prob)
        report.kpi_flags.append(f"FPY_IMPACT_{report.fpy_impact_pct:.3f}%")

    # ── Rule 5: Escalation flags ──────────────────────────────────────────────
    if report.severity == "CRITICAL":
        report.escalate_to_engineer  = True
        report.stop_line_recommended = True
        report.kpi_flags.extend(["STOP_LINE", "ESCALATE_TO_ENGINEER"])
    elif report.severity == "MAJOR":
        report.escalate_to_engineer = True
        report.kpi_flags.append("ESCALATE_TO_ENGINEER")
    elif report.final_verdict == "UNCERTAIN":
        # UNCERTAIN selalu eskalasi ke inspektor manual
        report.escalate_to_engineer = True
        report.kpi_flags.append("MANUAL_INSPECTION_REQUIRED")

    # ── Rule 6: Keyword compliance ────────────────────────────────────────────
    combined_text = (vlm_result.rekomendasi_tindakan or "") + " " + (vlm_result.alasan_teknis or "")
    report.keyword_hits, report.keyword_compliance = _validate_keywords(combined_text)
    if not report.keyword_compliance:
        report.kpi_flags.append("KEYWORD_COMPLIANCE_FAIL")
        logger.warning("Keyword compliance GAGAL — rekomendasi kurang istilah teknis pabrik.")

    # ── Rule 7: Action plan ───────────────────────────────────────────────────
    if report.final_verdict == "DEFECT":
        report.action_plan = _build_action_plan(
            report.severity,
            vlm_result.jenis_cacat,
            vlm_result.rekomendasi_tindakan,
        )
    elif report.final_verdict == "UNCERTAIN":
        report.action_plan = [
            "❓ Status tidak pasti — JANGAN loloskan ke lini berikutnya",
            "👁️  Kirim ke QC Inspector untuk inspeksi manual",
            "📸  Ambil ulang gambar jika pencahayaan kurang",
            f"   (VLM: {status} | prob: {prob:.0%})",
        ]
    else:  # PASS dengan konfiden tinggi
        report.action_plan = ["✅ Unit LOLOS inspeksi — lanjutkan ke stasiun berikutnya"]

    logger.info(
        "Heuristic engine: verdict=%s | severity=%s | confidence=%s | prob=%.0f%% | fpy_impact=%.3f%%",
        report.final_verdict,
        report.severity,
        report.confidence_level,
        prob * 100,
        report.fpy_impact_pct,
    )

    return report


# ── CLI Demo ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import pprint
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Simulasi VLMResult dummy
    class _MockVLMResult:
        status_cacat         = "DEFECT"
        jenis_cacat          = "Solder Bridge"
        probabilitas         = 0.92
        alasan_teknis        = "Terdapat koneksi timah yang tidak diinginkan antara pin 4 dan 5 pada IC U12."
        dampak_kpi           = "Penurunan First Pass Yield (FPY) dan peningkatan resiko RMA."
        rekomendasi_tindakan = "Turunkan suhu wave soldering sebesar 5 derajat Celcius dan periksa kecepatan conveyor."

    mock = _MockVLMResult()
    report = evaluate(mock)
    print("\n── KPI Report ───────────────────────────────────────")
    pprint.pprint(report.to_dict())
