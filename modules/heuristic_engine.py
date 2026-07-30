"""
Heuristic Rules Engine and KPI Mapper
Responsibilities:
  - Accept VLMResult and map it to operational factory KPIs
  - Rules-based engine: probability thresholds, defect categories, severity
  - Keyword validation: ensure recommendations contain manufacturing technical terms
  - Generate structured operational action plans
  - Wire ConfidenceEngine + RiskEngine outputs into KPIReport (docs/confidence_engine.md,
    docs/risk_engine.md)
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# Manufacturing technical keyword dictionary
MANUFACTURING_KEYWORDS = {
    # Soldering process
    "suhu", "temperature", "wave soldering", "reflow", "flux", "timah", "solder",
    "soldering", "peak temperature", "preheat", "spi", "paste",
    # Mechanical / conveyor
    "conveyor", "kecepatan", "speed", "tekanan", "pressure", "tension",
    "vibration", "getaran", "alignment", "torque", "force",
    # Electronics and PCB
    "pcb", "smd", "ic", "resistor", "kapasitor", "transistor", "diode",
    "pad", "via", "trace", "pin", "lead", "nozzle", "pick-and-place",
    # PCB defects
    "solder bridge", "cold joint", "tombstoning", "void", "short circuit",
    "open circuit", "misalignment", "scratch", "crack", "contamination",
    # Display / Glass defects
    "glass", "kaca", "panel", "display", "layar", "oca", "lamination",
    "laminasi", "bubble", "gelembung", "delamination", "coating", "edge",
    "autoclave", "bonding", "optical", "light leakage",
    # Mechanical defects
    "screw", "baut", "housing", "casing", "bracket", "connector", "konektor",
    "ribbon", "fpc", "zif", "gap", "seam", "snap-fit", "clip", "mold",
    "misaligned", "fastener", "chassis",
    # Factory KPIs
    "fpy", "first pass yield", "rma", "dppm", "scrap", "rework",
    "cycle time", "throughput", "yield", "takt time", "reject",
    # Actions
    "kalibrasi", "calibrate", "inspection", "inspeksi", "pembersihan",
    "penggantian", "adjustment", "penyesuaian", "turunkan", "naikkan",
    "reduce", "increase", "verify", "periksa", "replace", "check",
}

# Defect categories and severity
DEFECT_SEVERITY_MAP = {
    # CRITICAL: stop line immediately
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
    # MAJOR: rework required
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
    # MINOR: monitor and log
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

# KPI thresholds
KPI_THRESHOLDS = {
    # Thresholds for DEFECT vs UNCERTAIN vs PASS decisions
    "probability_defect_high":    0.70,  # prob >= this -> DEFECT (high confidence)
    "probability_defect_low":     0.50,  # prob >= this -> DEFECT but needs verification
    "probability_pass":           0.55,  # prob DEFECT < this -> override to UNCERTAIN
    "probability_pass_confident": 0.75,  # prob PASS >= this -> PASS (high confidence)
    # Severity thresholds from probability (if defect type is unrecognized)
    "probability_defect_critical": 0.85,
    "probability_defect_major":    0.70,
    "probability_defect_minor":    0.50,
    # FPY impact estimates
    "fpy_impact_critical_pct":     2.0,
    "fpy_impact_major_pct":        0.8,
    "fpy_impact_minor_pct":        0.2,
}


@dataclass
class KPIReport:
    """Structured output from the Heuristic Engine."""
    # Final decision
    final_verdict:        str   = "UNKNOWN"   # PASS / DEFECT / UNCERTAIN
    severity:             str   = "N/A"       # CRITICAL / MAJOR / MINOR / N/A
    confidence_level:     str   = "LOW"       # HIGH / MEDIUM / LOW (legacy, from VLM prob)

    # Calibrated confidence (confidence_engine.py)
    calibrated_confidence: float = 0.0        # fused signal [0,1]
    confidence_tier:       str   = "LOW"      # HIGH / MEDIUM / LOW / UNRELIABLE

    # Risk score (risk_engine.py)
    risk_score:            float = 0.0        # [0,1]
    risk_tier:             str   = "NEGLIGIBLE"

    # Explainability (ai_explain_engine.py)
    reasoning_quality:     float = 0.0        # [0,1]

    # KPI impact
    fpy_impact_pct:       float = 0.0
    kpi_flags:            list  = field(default_factory=list)

    # Actions
    action_plan:          list  = field(default_factory=list)
    escalate_to_engineer: bool  = False
    stop_line_recommended: bool = False

    # Explainability validation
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
            "calibrated_confidence":   self.calibrated_confidence,
            "confidence_tier":         self.confidence_tier,
            "risk_score":              self.risk_score,
            "risk_tier":               self.risk_tier,
            "reasoning_quality":       self.reasoning_quality,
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


def _determine_severity(jenis_cacat: Optional[str]) -> str:
    """Look up severity from the defect map (case-insensitive, partial match)."""
    if not jenis_cacat:
        return "UNKNOWN"
    jenis_lower = jenis_cacat.lower()
    for defect_key, sev in DEFECT_SEVERITY_MAP.items():
        if defect_key in jenis_lower:
            return sev
    return "UNKNOWN"


def _determine_confidence(probability: float, status: str) -> str:
    """Assign confidence level based on VLM probability."""
    if status == "PASS":
        if probability >= 0.85:
            return "HIGH"
        elif probability >= 0.70:
            return "MEDIUM"
        return "LOW"
    else:  # DEFECT or UNKNOWN
        if probability >= 0.80:
            return "HIGH"
        elif probability >= 0.60:
            return "MEDIUM"
        return "LOW"


def _validate_keywords(text: str) -> tuple[list, bool]:
    """Check whether recommendation text contains manufacturing technical keywords.
    Returns (keyword_hits, is_compliant)."""
    if not text:
        return [], False
    text_lower = text.lower()
    hits = [kw for kw in MANUFACTURING_KEYWORDS if kw in text_lower]
    is_compliant = len(hits) >= 2  # require at least 2 technical keywords
    return hits, is_compliant


def _build_action_plan(severity: str, jenis_cacat: Optional[str], rekomendasi: str) -> list:
    """Build ordered action list based on severity."""
    actions = []

    if severity == "CRITICAL":
        actions.append("STOP LINE IMMEDIATELY -- escalate to Line Supervisor")
        actions.append("Quarantine current production batch for full inspection")
        actions.append(f"VLM action: {rekomendasi}")
        actions.append("Complete Defect Report Form before restarting the line")

    elif severity == "MAJOR":
        actions.append("Remove unit from line and send to rework station")
        actions.append(f"VLM action: {rekomendasi}")
        actions.append("Update defect counter in MES/ERP system")
        actions.append("Increase inspection sampling rate to 100% for 30 minutes")

    elif severity == "MINOR":
        actions.append(f"Log minor defect: {jenis_cacat or 'unidentified'}")
        actions.append(f"VLM action: {rekomendasi}")
        actions.append("Monitor trend -- if it occurs more than 3 times, escalate to Major")

    else:  # UNKNOWN severity but DEFECT
        actions.append(f"VLM action: {rekomendasi}")
        actions.append("Manual review by QC Inspector")

    return actions


def _estimate_fpy_impact(severity: str, probability: float) -> float:
    """Estimate FPY decrease (%) based on severity and probability."""
    base_map = {
        "CRITICAL": KPI_THRESHOLDS["fpy_impact_critical_pct"],
        "MAJOR":    KPI_THRESHOLDS["fpy_impact_major_pct"],
        "MINOR":    KPI_THRESHOLDS["fpy_impact_minor_pct"],
        "UNKNOWN":  0.5,
    }
    base = base_map.get(severity, 0.0)
    return round(base * probability, 3)


def evaluate(vlm_result, cv_score: float = 0.0) -> KPIReport:
    """Accept VLMResult, run rules engine, return KPIReport.

    Decision logic:
        VLM says DEFECT:
          prob >= 0.70  -> DEFECT (confident)
          prob 0.50-0.69 -> DEFECT (needs verification, severity capped at MAJOR)
          prob < 0.50   -> UNCERTAIN (insufficient evidence)

        VLM says PASS:
          prob >= 0.75  -> PASS (confident)
          prob < 0.75   -> UNCERTAIN (VLM not confident, do not release)

        VLM says UNKNOWN / parse failed:
          -> always UNCERTAIN (safer than PASS)

    Principle: prefer false positives (UNCERTAIN that is actually OK)
               over false negatives (PASS that is actually defective).
    """
    report = KPIReport(
        vlm_status      = vlm_result.status_cacat,
        vlm_probability = vlm_result.probabilitas,
        jenis_cacat     = vlm_result.jenis_cacat,
    )

    status = vlm_result.status_cacat
    prob   = vlm_result.probabilitas

    # Rule 0: CV anomaly override
    # When classical CV flags an anomaly but LLaVA returned PASS,
    # override to UNCERTAIN. LLaVA-7B is unreliable on texture defects.
    CV_THRESHOLD = 0.04
    if status == "PASS" and cv_score >= CV_THRESHOLD:
        logger.info(
            "Rule 0: CV override PASS -> UNCERTAIN (cv_score=%.4f, vlm_prob=%.0f%%)",
            cv_score, prob * 100,
        )
        report.final_verdict = "UNCERTAIN"
        report.kpi_flags.append(f"CV_ANOMALY_OVERRIDE_{cv_score:.4f}")
        report.confidence_level = _determine_confidence(prob, status)
        combined_text = (vlm_result.rekomendasi_tindakan or "") + " " + (vlm_result.alasan_teknis or "")
        report.keyword_hits, report.keyword_compliance = _validate_keywords(combined_text)
        if not report.keyword_compliance:
            report.kpi_flags.append("KEYWORD_COMPLIANCE_FAIL")
        report.escalate_to_engineer = True
        report.kpi_flags.append("MANUAL_INSPECTION_REQUIRED")
        report.action_plan = [
            f"CV detector flagged anomaly (score={cv_score:.4f}) but VLM returned PASS.",
            "Do not release unit -- send to QC Inspector for manual inspection.",
            "Re-run with higher VLM resolution (448px) or better lighting if needed.",
        ]
        logger.info(
            "Heuristic engine: verdict=UNCERTAIN | cv_override | prob=%.0f%% | fpy_impact=0.000%%",
            prob * 100,
        )
        return report

    # Rule 1: Decision based on status + probability
    if status == "DEFECT":
        if prob >= KPI_THRESHOLDS["probability_defect_low"]:
            report.final_verdict = "DEFECT"
            # Low-confidence DEFECT band: 0.50 <= prob < 0.70
            if prob < KPI_THRESHOLDS["probability_defect_high"]:
                report.kpi_flags.append(f"LOW_DEFECT_CONFIDENCE_{prob:.0%}")
        else:
            # Probability too low -- insufficient evidence for DEFECT
            # Do not pass automatically: UNCERTAIN -> manual review
            report.final_verdict = "UNCERTAIN"
            report.kpi_flags.append(f"LOW_DEFECT_CONFIDENCE_{prob:.0%}")

    elif status == "PASS":
        if prob >= KPI_THRESHOLDS["probability_pass_confident"]:
            report.final_verdict = "PASS"
        else:
            # Low-confidence PASS -- manual check required
            report.final_verdict = "UNCERTAIN"
            report.kpi_flags.append(f"LOW_PASS_CONFIDENCE_{prob:.0%}")

    else:
        # UNKNOWN / parse failure -- never auto-PASS
        report.final_verdict = "UNCERTAIN"
        report.kpi_flags.append("UNKNOWN_VLM_STATUS")

    # Rule 2: Severity mapping (DEFECT only)
    if report.final_verdict == "DEFECT":
        report.severity = _determine_severity(vlm_result.jenis_cacat)
        if report.severity == "UNKNOWN":
            # Fallback from probability
            if prob >= KPI_THRESHOLDS["probability_defect_critical"]:
                report.severity = "CRITICAL"
            elif prob >= KPI_THRESHOLDS["probability_defect_major"]:
                report.severity = "MAJOR"
            else:
                report.severity = "MINOR"
            report.kpi_flags.append("SEVERITY_INFERRED_FROM_PROB")
        # Low-prob DEFECT (0.50-0.69): cap severity at MAJOR
        if prob < KPI_THRESHOLDS["probability_defect_high"] and report.severity == "CRITICAL":
            report.severity = "MAJOR"
            report.kpi_flags.append("SEVERITY_DOWNGRADED_LOW_PROB")

    # Rule 3: Confidence level
    report.confidence_level = _determine_confidence(prob, status)

    # Rule 4: FPY impact
    if report.final_verdict == "DEFECT":
        report.fpy_impact_pct = _estimate_fpy_impact(report.severity, prob)
        report.kpi_flags.append(f"FPY_IMPACT_{report.fpy_impact_pct:.3f}%")

    # Rule 5: Escalation flags
    if report.severity == "CRITICAL":
        report.escalate_to_engineer  = True
        report.stop_line_recommended = True
        report.kpi_flags.extend(["STOP_LINE", "ESCALATE_TO_ENGINEER"])
    elif report.severity == "MAJOR":
        report.escalate_to_engineer = True
        report.kpi_flags.append("ESCALATE_TO_ENGINEER")
    elif report.final_verdict == "UNCERTAIN":
        # UNCERTAIN always escalates to manual inspector
        report.escalate_to_engineer = True
        report.kpi_flags.append("MANUAL_INSPECTION_REQUIRED")

    # Rule 6: Keyword compliance
    combined_text = (vlm_result.rekomendasi_tindakan or "") + " " + (vlm_result.alasan_teknis or "")
    report.keyword_hits, report.keyword_compliance = _validate_keywords(combined_text)
    if not report.keyword_compliance:
        report.kpi_flags.append("KEYWORD_COMPLIANCE_FAIL")
        logger.warning("Keyword compliance failed -- recommendation lacks manufacturing technical terms.")

    # Rule 7: Action plan
    if report.final_verdict == "DEFECT":
        report.action_plan = _build_action_plan(
            report.severity,
            vlm_result.jenis_cacat,
            vlm_result.rekomendasi_tindakan,
        )
    elif report.final_verdict == "UNCERTAIN":
        report.action_plan = [
            f"Status uncertain -- do not pass to next station (VLM: {status} | prob: {prob:.0%})",
            "Send to QC Inspector for manual inspection",
            "Re-capture image if lighting is insufficient",
        ]
    else:  # PASS with high confidence
        report.action_plan = ["Unit passed inspection -- proceed to next station"]

    # Confidence Engine — calibrated confidence + confidence tier
    try:
        from confidence_engine import calibrate as _calibrate
        conf = _calibrate(vlm_result, cv_score=cv_score, verdict=report.final_verdict)
        report.calibrated_confidence = conf["calibrated_confidence"]
        report.confidence_tier       = conf["confidence_tier"]
        # Rule 8 (Phase 1): UNRELIABLE confidence forces UNCERTAIN
        if conf["confidence_tier"] == "UNRELIABLE" and report.final_verdict == "PASS":
            report.final_verdict = "UNCERTAIN"
            report.kpi_flags.append("CONFIDENCE_UNRELIABLE")
            report.escalate_to_engineer = True
            report.kpi_flags.append("MANUAL_INSPECTION_REQUIRED")
    except Exception as _ce:
        logger.debug("confidence_engine not available: %s", _ce)

    # Risk Engine — risk score + tier
    try:
        from risk_engine import score as _risk_score, write_risk_log as _write_risk
        risk = _risk_score(
            final_verdict         = report.final_verdict,
            severity              = report.severity,
            calibrated_confidence = report.calibrated_confidence or prob,
            cv_score              = cv_score,
        )
        report.risk_score = risk["risk_score"]
        report.risk_tier  = risk["risk_tier"]
        report.kpi_flags.append(f"RISK_{report.risk_tier.replace(' ', '_')}")
    except Exception as _re:
        logger.debug("risk_engine not available: %s", _re)

    # AI Explain Engine — reasoning quality score
    try:
        from ai_explain_engine import score_reasoning as _score_reasoning
        rq = _score_reasoning(
            getattr(vlm_result, "alasan_teknis", None),
            getattr(vlm_result, "rekomendasi_tindakan", None),
        )
        report.reasoning_quality = rq["reasoning_quality"]
        if not rq["is_acceptable"]:
            report.kpi_flags.append(f"REASONING_QUALITY_LOW_{rq['reasoning_quality']:.2f}")
    except Exception as _ee:
        logger.debug("ai_explain_engine not available: %s", _ee)

    logger.info(
        "Heuristic engine: verdict=%s | severity=%s | confidence=%s | "
        "calibrated=%.3f [%s] | risk=%.3f [%s] | prob=%.0f%% | fpy=%.3f%%",
        report.final_verdict,
        report.severity,
        report.confidence_level,
        report.calibrated_confidence,
        report.confidence_tier,
        report.risk_score,
        report.risk_tier,
        prob * 100,
        report.fpy_impact_pct,
    )

    return report


# CLI Demo
if __name__ == "__main__":
    import pprint
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    class _MockVLMResult:
        status_cacat         = "DEFECT"
        jenis_cacat          = "Solder Bridge"
        probabilitas         = 0.92
        alasan_teknis        = "Unwanted solder connection between pins 4 and 5 on IC U12."
        dampak_kpi           = "First Pass Yield (FPY) decrease and increased RMA risk."
        rekomendasi_tindakan = "Reduce wave soldering temperature by 5 degrees Celsius and check conveyor speed."

    mock = _MockVLMResult()
    report = evaluate(mock)
    print("\nKPI Report")
    pprint.pprint(report.to_dict())