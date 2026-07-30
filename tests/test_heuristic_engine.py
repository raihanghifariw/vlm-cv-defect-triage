"""
Unit tests for modules/heuristic_engine.py

Covers every rule in evaluate() plus all helper functions:
- Rule 0: CV anomaly override (PASS + cv_score >= 0.04 -> UNCERTAIN)
- Rule 1a: DEFECT verdict thresholds (prob >= 0.70, 0.50-0.69, < 0.50)
- Rule 1b: PASS verdict thresholds (prob >= 0.75 -> PASS, < 0.75 -> UNCERTAIN)
- Rule 1c: Unknown/parse-failure status -> always UNCERTAIN
- Rule 2: Severity mapping from defect map + probability fallback + downgrade
- Rule 3: Confidence level (HIGH/MEDIUM/LOW)
- Rule 4: FPY impact estimate
- Rule 5: Escalation flags (stop_line, escalate_to_engineer)
- Rule 6: Keyword compliance
- Rule 7: Action plan content
- Helper: _determine_severity(), _determine_confidence(), _validate_keywords()
- KPIReport.to_dict() completeness
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "modules"))

from heuristic_engine import (
    evaluate,
    KPIReport,
    KPI_THRESHOLDS,
    DEFECT_SEVERITY_MAP,
    MANUFACTURING_KEYWORDS,
    _determine_severity,
    _determine_confidence,
    _validate_keywords,
    _estimate_fpy_impact,
    _build_action_plan,
)


# ---------------------------------------------------------------------------
# Mock VLMResult
# ---------------------------------------------------------------------------

class MockVLM:
    """Minimal VLMResult stand-in for unit testing."""
    def __init__(
        self,
        status="PASS",
        prob=1.0,
        jenis=None,
        rekomendasi="check temperature solder pcb wave soldering",
        alasan="no visible defect on solder joint",
        parse_success=True,
    ):
        self.status_cacat         = status
        self.probabilitas         = prob
        self.jenis_cacat          = jenis
        self.rekomendasi_tindakan = rekomendasi
        self.alasan_teknis        = alasan
        self.parse_success        = parse_success


def defect(prob=0.92, jenis="solder bridge", **kw) -> MockVLM:
    return MockVLM(status="DEFECT", prob=prob, jenis=jenis, **kw)


def passing(prob=1.0, **kw) -> MockVLM:
    return MockVLM(status="PASS", prob=prob, **kw)


def unknown(**kw) -> MockVLM:
    return MockVLM(status="UNKNOWN", prob=0.0, **kw)


# ---------------------------------------------------------------------------
# Helper: _determine_severity
# ---------------------------------------------------------------------------

class TestDetermineSeverity:
    def test_exact_match_critical(self):
        assert _determine_severity("solder bridge") == "CRITICAL"

    def test_exact_match_major(self):
        assert _determine_severity("cold joint") == "MAJOR"

    def test_exact_match_minor(self):
        assert _determine_severity("scratch") == "MINOR"

    def test_case_insensitive(self):
        assert _determine_severity("Solder Bridge") == "CRITICAL"
        assert _determine_severity("COLD JOINT") == "MAJOR"

    def test_partial_match(self):
        # "solder bridge" is a substring of longer string
        assert _determine_severity("PCB solder bridge detected") == "CRITICAL"

    def test_unknown_defect_returns_unknown(self):
        assert _determine_severity("alien artifact") == "UNKNOWN"

    def test_none_returns_unknown(self):
        assert _determine_severity(None) == "UNKNOWN"

    def test_empty_string_returns_unknown(self):
        assert _determine_severity("") == "UNKNOWN"

    def test_bent_wire_major(self):
        assert _determine_severity("bent wire") == "MAJOR"

    def test_missing_screw_critical(self):
        assert _determine_severity("missing screw") == "CRITICAL"

    def test_contamination_minor(self):
        assert _determine_severity("contamination") == "MINOR"


# ---------------------------------------------------------------------------
# Helper: _determine_confidence
# ---------------------------------------------------------------------------

class TestDetermineConfidence:
    # PASS path
    def test_pass_high(self):
        assert _determine_confidence(0.90, "PASS") == "HIGH"

    def test_pass_medium(self):
        assert _determine_confidence(0.75, "PASS") == "MEDIUM"

    def test_pass_low(self):
        assert _determine_confidence(0.50, "PASS") == "LOW"

    def test_pass_boundary_85(self):
        assert _determine_confidence(0.85, "PASS") == "HIGH"

    def test_pass_boundary_70(self):
        assert _determine_confidence(0.70, "PASS") == "MEDIUM"

    # DEFECT path
    def test_defect_high(self):
        assert _determine_confidence(0.92, "DEFECT") == "HIGH"

    def test_defect_medium(self):
        assert _determine_confidence(0.65, "DEFECT") == "MEDIUM"

    def test_defect_low(self):
        assert _determine_confidence(0.45, "DEFECT") == "LOW"

    def test_defect_boundary_80(self):
        assert _determine_confidence(0.80, "DEFECT") == "HIGH"

    def test_defect_boundary_60(self):
        assert _determine_confidence(0.60, "DEFECT") == "MEDIUM"

    def test_unknown_status_treated_as_defect_path(self):
        # UNKNOWN falls through to the else branch (DEFECT path)
        result = _determine_confidence(0.90, "UNKNOWN")
        assert result == "HIGH"


# ---------------------------------------------------------------------------
# Helper: _validate_keywords
# ---------------------------------------------------------------------------

class TestValidateKeywords:
    def test_two_keywords_compliant(self):
        hits, ok = _validate_keywords("reduce solder temperature on pcb")
        assert ok is True
        assert len(hits) >= 2

    def test_one_keyword_not_compliant(self):
        _, ok = _validate_keywords("just solder nothing else here")
        assert ok is False

    def test_zero_keywords_not_compliant(self):
        _, ok = _validate_keywords("this text has no relevant words at all")
        assert ok is False

    def test_empty_string_not_compliant(self):
        hits, ok = _validate_keywords("")
        assert ok is False
        assert hits == []

    def test_none_not_compliant(self):
        hits, ok = _validate_keywords(None)
        assert ok is False

    def test_case_insensitive_matching(self):
        _, ok = _validate_keywords("SOLDER PCB check temperature")
        assert ok is True

    def test_returns_list_of_hits(self):
        hits, _ = _validate_keywords("check solder temperature pcb wave")
        assert isinstance(hits, list)
        assert len(hits) >= 2


# ---------------------------------------------------------------------------
# Helper: _estimate_fpy_impact
# ---------------------------------------------------------------------------

class TestEstimateFpyImpact:
    def test_critical_full_prob(self):
        val = _estimate_fpy_impact("CRITICAL", 1.0)
        assert val == KPI_THRESHOLDS["fpy_impact_critical_pct"]

    def test_major_full_prob(self):
        val = _estimate_fpy_impact("MAJOR", 1.0)
        assert val == KPI_THRESHOLDS["fpy_impact_major_pct"]

    def test_minor_full_prob(self):
        val = _estimate_fpy_impact("MINOR", 1.0)
        assert val == KPI_THRESHOLDS["fpy_impact_minor_pct"]

    def test_scales_with_probability(self):
        full = _estimate_fpy_impact("CRITICAL", 1.0)
        half = _estimate_fpy_impact("CRITICAL", 0.5)
        assert abs(half - full * 0.5) < 1e-6

    def test_unknown_severity_uses_fallback(self):
        val = _estimate_fpy_impact("UNKNOWN", 1.0)
        assert val == 0.5

    def test_zero_prob_returns_zero(self):
        assert _estimate_fpy_impact("CRITICAL", 0.0) == 0.0


# ---------------------------------------------------------------------------
# Rule 0 — CV anomaly override
# ---------------------------------------------------------------------------

class TestRule0CVOverride:
    def test_pass_with_high_cv_score_becomes_uncertain(self):
        r = evaluate(passing(prob=1.0), cv_score=0.08)
        assert r.final_verdict == "UNCERTAIN"

    def test_pass_at_exact_threshold_triggers_override(self):
        r = evaluate(passing(prob=1.0), cv_score=0.04)
        assert r.final_verdict == "UNCERTAIN"

    def test_pass_below_threshold_stays_pass(self):
        r = evaluate(passing(prob=1.0), cv_score=0.03)
        assert r.final_verdict == "PASS"

    def test_pass_zero_cv_stays_pass(self):
        r = evaluate(passing(prob=1.0), cv_score=0.0)
        assert r.final_verdict == "PASS"

    def test_cv_override_sets_cv_flag(self):
        r = evaluate(passing(prob=1.0), cv_score=0.08)
        assert any("CV_ANOMALY_OVERRIDE" in f for f in r.kpi_flags)

    def test_cv_override_sets_manual_inspection_flag(self):
        r = evaluate(passing(prob=1.0), cv_score=0.08)
        assert "MANUAL_INSPECTION_REQUIRED" in r.kpi_flags

    def test_cv_override_sets_escalate(self):
        r = evaluate(passing(prob=1.0), cv_score=0.08)
        assert r.escalate_to_engineer is True

    def test_cv_override_does_not_affect_defect(self):
        """CV override only fires when VLM says PASS. DEFECT is unaffected."""
        r = evaluate(defect(prob=0.92), cv_score=0.99)
        assert r.final_verdict == "DEFECT"

    def test_cv_override_action_plan_not_empty(self):
        r = evaluate(passing(prob=1.0), cv_score=0.08)
        assert len(r.action_plan) >= 1

    def test_cv_override_stop_line_not_set(self):
        """CV override does not automatically stop the line — needs manual inspection."""
        r = evaluate(passing(prob=1.0), cv_score=0.08)
        assert r.stop_line_recommended is False


# ---------------------------------------------------------------------------
# Rule 1a — DEFECT verdict thresholds
# ---------------------------------------------------------------------------

class TestRule1aDefect:
    def test_high_confidence_defect(self):
        r = evaluate(defect(prob=0.92))
        assert r.final_verdict == "DEFECT"

    def test_at_defect_high_threshold(self):
        r = evaluate(defect(prob=KPI_THRESHOLDS["probability_defect_high"]))
        assert r.final_verdict == "DEFECT"

    def test_low_confidence_defect_still_defect(self):
        # prob >= 0.50 but < 0.70 -> DEFECT with LOW_DEFECT_CONFIDENCE flag
        r = evaluate(defect(prob=0.60))
        assert r.final_verdict == "DEFECT"

    def test_low_confidence_defect_flag_present(self):
        r = evaluate(defect(prob=0.60))
        assert any("LOW_DEFECT_CONFIDENCE" in f for f in r.kpi_flags)

    def test_prob_at_low_boundary_is_defect(self):
        r = evaluate(defect(prob=KPI_THRESHOLDS["probability_defect_low"]))
        assert r.final_verdict == "DEFECT"

    def test_prob_below_low_boundary_is_uncertain(self):
        r = evaluate(defect(prob=0.49))
        assert r.final_verdict == "UNCERTAIN"

    def test_prob_zero_defect_is_uncertain(self):
        r = evaluate(defect(prob=0.0))
        assert r.final_verdict == "UNCERTAIN"


# ---------------------------------------------------------------------------
# Rule 1b — PASS verdict thresholds
# ---------------------------------------------------------------------------

class TestRule1bPass:
    def test_high_confidence_pass(self):
        r = evaluate(passing(prob=1.0))
        assert r.final_verdict == "PASS"

    def test_at_pass_confident_threshold(self):
        r = evaluate(passing(prob=KPI_THRESHOLDS["probability_pass_confident"]))
        assert r.final_verdict == "PASS"

    def test_below_pass_threshold_is_uncertain(self):
        r = evaluate(passing(prob=0.70))
        assert r.final_verdict == "UNCERTAIN"

    def test_below_pass_threshold_flag_present(self):
        r = evaluate(passing(prob=0.70))
        assert any("LOW_PASS_CONFIDENCE" in f for f in r.kpi_flags)

    def test_zero_prob_pass_is_uncertain(self):
        r = evaluate(passing(prob=0.0))
        assert r.final_verdict == "UNCERTAIN"


# ---------------------------------------------------------------------------
# Rule 1c — Unknown / parse failure
# ---------------------------------------------------------------------------

class TestRule1cUnknown:
    def test_unknown_status_always_uncertain(self):
        r = evaluate(unknown())
        assert r.final_verdict == "UNCERTAIN"

    def test_unknown_status_flag_present(self):
        r = evaluate(unknown())
        assert "UNKNOWN_VLM_STATUS" in r.kpi_flags

    def test_parse_failure_flag_when_status_unknown(self):
        mock = MockVLM(status="GIBBERISH", prob=0.5, parse_success=False)
        r = evaluate(mock)
        assert r.final_verdict == "UNCERTAIN"

    def test_none_like_status_is_uncertain(self):
        mock = MockVLM(status="N/A", prob=0.99)
        r = evaluate(mock)
        assert r.final_verdict == "UNCERTAIN"


# ---------------------------------------------------------------------------
# Rule 2 — Severity mapping
# ---------------------------------------------------------------------------

class TestRule2Severity:
    def test_solder_bridge_is_critical(self):
        r = evaluate(defect(prob=0.92, jenis="solder bridge"))
        assert r.severity == "CRITICAL"

    def test_cold_joint_is_major(self):
        r = evaluate(defect(prob=0.92, jenis="cold joint"))
        assert r.severity == "MAJOR"

    def test_scratch_is_minor(self):
        r = evaluate(defect(prob=0.92, jenis="scratch"))
        assert r.severity == "MINOR"

    def test_unknown_defect_inferred_from_high_prob(self):
        r = evaluate(defect(prob=0.92, jenis="alien artifact xyz"))
        assert r.severity == "CRITICAL"
        assert "SEVERITY_INFERRED_FROM_PROB" in r.kpi_flags

    def test_unknown_defect_inferred_major_mid_prob(self):
        r = evaluate(defect(prob=0.75, jenis="alien artifact xyz"))
        assert r.severity == "MAJOR"

    def test_unknown_defect_inferred_minor_low_prob(self):
        r = evaluate(defect(prob=0.55, jenis="alien artifact xyz"))
        assert r.severity == "MINOR"

    def test_critical_downgraded_when_low_prob(self):
        # prob 0.50-0.69 + CRITICAL -> downgrade to MAJOR
        r = evaluate(defect(prob=0.65, jenis="solder bridge"))
        assert r.severity == "MAJOR"
        assert "SEVERITY_DOWNGRADED_LOW_PROB" in r.kpi_flags

    def test_critical_not_downgraded_at_high_prob(self):
        r = evaluate(defect(prob=0.92, jenis="solder bridge"))
        assert r.severity == "CRITICAL"
        assert "SEVERITY_DOWNGRADED_LOW_PROB" not in r.kpi_flags

    def test_pass_verdict_severity_is_na(self):
        r = evaluate(passing(prob=1.0))
        assert r.severity == "N/A"

    def test_uncertain_verdict_severity_is_na(self):
        r = evaluate(defect(prob=0.30))
        assert r.severity == "N/A"


# ---------------------------------------------------------------------------
# Rule 3 — Confidence level
# ---------------------------------------------------------------------------

class TestRule3ConfidenceLevel:
    def test_high_confidence_defect(self):
        r = evaluate(defect(prob=0.92))
        assert r.confidence_level == "HIGH"

    def test_medium_confidence_defect(self):
        r = evaluate(defect(prob=0.65))
        assert r.confidence_level == "MEDIUM"

    def test_low_confidence_defect(self):
        r = evaluate(defect(prob=0.55))
        assert r.confidence_level == "LOW"

    def test_high_confidence_pass(self):
        r = evaluate(passing(prob=0.95))
        assert r.confidence_level == "HIGH"

    def test_medium_confidence_pass(self):
        r = evaluate(passing(prob=0.75))
        assert r.confidence_level == "MEDIUM"


# ---------------------------------------------------------------------------
# Rule 4 — FPY impact
# ---------------------------------------------------------------------------

class TestRule4FpyImpact:
    def test_critical_defect_has_fpy_impact(self):
        r = evaluate(defect(prob=0.92, jenis="solder bridge"))
        assert r.fpy_impact_pct > 0.0

    def test_minor_defect_lower_fpy_than_critical(self):
        r_crit = evaluate(defect(prob=0.92, jenis="solder bridge"))
        r_minor = evaluate(defect(prob=0.92, jenis="scratch"))
        assert r_minor.fpy_impact_pct < r_crit.fpy_impact_pct

    def test_pass_has_zero_fpy_impact(self):
        r = evaluate(passing(prob=1.0))
        assert r.fpy_impact_pct == 0.0

    def test_uncertain_has_zero_fpy_impact(self):
        r = evaluate(defect(prob=0.30))
        assert r.fpy_impact_pct == 0.0

    def test_fpy_flag_present_for_defect(self):
        r = evaluate(defect(prob=0.92, jenis="solder bridge"))
        assert any("FPY_IMPACT" in f for f in r.kpi_flags)


# ---------------------------------------------------------------------------
# Rule 5 — Escalation flags
# ---------------------------------------------------------------------------

class TestRule5Escalation:
    def test_critical_stops_line(self):
        r = evaluate(defect(prob=0.92, jenis="solder bridge"))
        assert r.stop_line_recommended is True

    def test_critical_escalates(self):
        r = evaluate(defect(prob=0.92, jenis="solder bridge"))
        assert r.escalate_to_engineer is True

    def test_critical_stop_flag_in_kpi_flags(self):
        r = evaluate(defect(prob=0.92, jenis="solder bridge"))
        assert "STOP_LINE" in r.kpi_flags

    def test_major_escalates_no_stop(self):
        r = evaluate(defect(prob=0.92, jenis="cold joint"))
        assert r.escalate_to_engineer is True
        assert r.stop_line_recommended is False

    def test_minor_no_escalation(self):
        r = evaluate(defect(prob=0.92, jenis="scratch"))
        assert r.escalate_to_engineer is False
        assert r.stop_line_recommended is False

    def test_pass_no_escalation(self):
        r = evaluate(passing(prob=1.0))
        assert r.escalate_to_engineer is False
        assert r.stop_line_recommended is False

    def test_uncertain_escalates(self):
        r = evaluate(defect(prob=0.30))
        assert r.escalate_to_engineer is True

    def test_uncertain_manual_inspection_flag(self):
        r = evaluate(defect(prob=0.30))
        assert "MANUAL_INSPECTION_REQUIRED" in r.kpi_flags


# ---------------------------------------------------------------------------
# Rule 6 — Keyword compliance
# ---------------------------------------------------------------------------

class TestRule6KeywordCompliance:
    def test_good_recommendation_is_compliant(self):
        r = evaluate(defect(
            prob=0.92,
            rekomendasi="reduce solder temperature and check pcb wave soldering",
            alasan="solder bridge visible between pins",
        ))
        assert r.keyword_compliance is True

    def test_empty_recommendation_not_compliant(self):
        r = evaluate(defect(
            prob=0.92,
            rekomendasi="",
            alasan="",
        ))
        assert r.keyword_compliance is False
        assert "KEYWORD_COMPLIANCE_FAIL" in r.kpi_flags

    def test_vague_recommendation_not_compliant(self):
        r = evaluate(defect(
            prob=0.92,
            rekomendasi="please fix this",
            alasan="something looks wrong",
        ))
        assert r.keyword_compliance is False

    def test_keyword_hits_is_list(self):
        r = evaluate(defect(prob=0.92))
        assert isinstance(r.keyword_hits, list)


# ---------------------------------------------------------------------------
# Rule 7 — Action plan
# ---------------------------------------------------------------------------

class TestRule7ActionPlan:
    def test_critical_action_plan_not_empty(self):
        r = evaluate(defect(prob=0.92, jenis="solder bridge"))
        assert len(r.action_plan) >= 2

    def test_critical_action_mentions_stop(self):
        r = evaluate(defect(prob=0.92, jenis="solder bridge"))
        combined = " ".join(r.action_plan).upper()
        assert "STOP" in combined

    def test_major_action_mentions_rework(self):
        r = evaluate(defect(prob=0.92, jenis="cold joint"))
        combined = " ".join(r.action_plan).lower()
        assert "rework" in combined or "remove" in combined

    def test_minor_action_mentions_log(self):
        r = evaluate(defect(prob=0.92, jenis="scratch"))
        combined = " ".join(r.action_plan).lower()
        assert "log" in combined or "monitor" in combined

    def test_uncertain_action_says_do_not_pass(self):
        r = evaluate(defect(prob=0.30))
        combined = " ".join(r.action_plan).lower()
        assert "not pass" in combined or "uncertain" in combined

    def test_pass_action_says_proceed(self):
        r = evaluate(passing(prob=1.0))
        combined = " ".join(r.action_plan).lower()
        assert "proceed" in combined or "passed" in combined

    def test_action_plan_is_list_of_strings(self):
        for r in [
            evaluate(defect(prob=0.92, jenis="solder bridge")),
            evaluate(passing(prob=1.0)),
            evaluate(defect(prob=0.30)),
        ]:
            assert isinstance(r.action_plan, list)
            assert all(isinstance(s, str) for s in r.action_plan)


# ---------------------------------------------------------------------------
# KPIReport structure
# ---------------------------------------------------------------------------

class TestKPIReport:
    def test_to_dict_has_all_keys(self):
        r = evaluate(defect(prob=0.92, jenis="solder bridge"))
        d = r.to_dict()
        expected = {
            "final_verdict", "severity", "confidence_level",
            "fpy_impact_pct", "kpi_flags", "action_plan",
            "escalate_to_engineer", "stop_line_recommended",
            "keyword_compliance", "keyword_hits",
            "vlm_status", "vlm_probability", "jenis_cacat",
        }
        assert expected.issubset(d.keys())

    def test_vlm_status_preserved(self):
        r = evaluate(defect(prob=0.92))
        assert r.vlm_status == "DEFECT"

    def test_vlm_probability_preserved(self):
        r = evaluate(defect(prob=0.75))
        assert r.vlm_probability == 0.75

    def test_jenis_cacat_preserved(self):
        r = evaluate(defect(prob=0.92, jenis="cold joint"))
        assert r.jenis_cacat == "cold joint"

    def test_kpi_flags_is_list(self):
        r = evaluate(defect(prob=0.92))
        assert isinstance(r.kpi_flags, list)

    def test_pass_no_fpy_flags(self):
        r = evaluate(passing(prob=1.0))
        assert not any("FPY_IMPACT" in f for f in r.kpi_flags)


# ---------------------------------------------------------------------------
# Full-path integration scenarios
# ---------------------------------------------------------------------------

class TestFullPipelineScenarios:
    def test_solder_bridge_full_path(self):
        """Canonical CRITICAL defect path."""
        r = evaluate(defect(prob=0.92, jenis="solder bridge"))
        assert r.final_verdict == "DEFECT"
        assert r.severity == "CRITICAL"
        assert r.stop_line_recommended is True
        assert r.escalate_to_engineer is True
        assert r.fpy_impact_pct > 0.0
        assert len(r.action_plan) >= 2

    def test_clean_unit_full_path(self):
        """Canonical PASS path."""
        r = evaluate(passing(prob=1.0))
        assert r.final_verdict == "PASS"
        assert r.severity == "N/A"
        assert r.stop_line_recommended is False
        assert r.escalate_to_engineer is False
        assert r.fpy_impact_pct == 0.0

    def test_grid_broken_wire_cv_override_path(self):
        """MVTec grid broken wire: VLM says PASS at 100%, CV catches it."""
        r = evaluate(passing(prob=1.0), cv_score=0.089)
        assert r.final_verdict == "UNCERTAIN"
        assert r.escalate_to_engineer is True
        assert any("CV_ANOMALY_OVERRIDE" in f for f in r.kpi_flags)

    def test_low_confidence_defect_no_stop_line(self):
        """Defect at 0.60 prob -> DEFECT but no STOP_LINE."""
        r = evaluate(defect(prob=0.60, jenis="scratch"))
        assert r.final_verdict == "DEFECT"
        assert r.stop_line_recommended is False

    def test_parse_failure_never_passes(self):
        mock = MockVLM(status="PASS", prob=0.99, parse_success=False)
        mock.status_cacat = "UNKNOWN"  # parser sets status to UNKNOWN on failure
        r = evaluate(mock)
        assert r.final_verdict == "UNCERTAIN"

    def test_no_default_cv_score_does_not_override(self):
        """evaluate() with no cv_score arg should behave identically to cv_score=0."""
        r1 = evaluate(passing(prob=1.0))
        r2 = evaluate(passing(prob=1.0), cv_score=0.0)
        assert r1.final_verdict == r2.final_verdict
        assert r1.kpi_flags == r2.kpi_flags

    def test_multiple_calls_do_not_share_state(self):
        """KPIReport must not carry state between calls."""
        r1 = evaluate(defect(prob=0.92, jenis="solder bridge"))
        r2 = evaluate(passing(prob=1.0))
        assert r1.final_verdict == "DEFECT"
        assert r2.final_verdict == "PASS"
        # flags from r1 must not bleed into r2
        assert "STOP_LINE" not in r2.kpi_flags
