"""
tests/test_mcp_tools.py

15 deterministic unit tests for the 3 MCP tool implementations.
Run: python -m pytest tests/test_mcp_tools.py -v
All tests must pass before Phase 2 begins.
"""

import pytest
from mcp_server.industrial_tools import (
    _parse_tag_metadata_impl as parse_tag,
    _validate_measurement_compatibility_impl as validate_compat,
    _check_telemetry_quality_impl as check_telemetry,
)


# ── Tool 1: parse_tag_metadata — 5 tests ──────────────────────────────────

class TestParseTagMetadata:

    def test_clean_isa_tag_with_train(self):
        """101_TI_401A.PV — standard ISA tag, train A present."""
        r = parse_tag("101_TI_401A.PV")
        assert r["parser_status"]        == "PARSED"
        assert r["detected_variable"]    == "temperature"
        assert r["loop_number"]          == "401"
        assert r["train_suffix"]         == "A"
        assert r["instrument_type_code"] == "TI"
        assert r["tag_suffix"]           == "PV"
        assert r["parser_confidence"]    >= 0.90
        assert r["requires_review"]      is False

    def test_site_convention_amp_tag(self):
        """P201A_AMP.PV — site convention pattern, train A."""
        r = parse_tag("P201A_AMP.PV")
        assert r["parser_status"]     == "PARSED"
        assert r["detected_variable"] == "current"
        assert r["train_suffix"]      == "A"
        assert r["requires_review"]   is False

    def test_ambiguous_no_train_suffix(self):
        """TI_401_OUT.PV — no train suffix, ambiguous."""
        r = parse_tag("TI_401_OUT.PV")
        # Either AMBIGUOUS or UNKNOWN is acceptable — both flag for review
        assert r["parser_status"] in ("AMBIGUOUS", "UNKNOWN")
        assert r["requires_review"] is True

    def test_unknown_pattern(self):
        """AMP_CRUDE_FEED.PV — matches no known pattern."""
        r = parse_tag("AMP_CRUDE_FEED.PV")
        assert r["parser_status"]     in ("UNKNOWN", "AMBIGUOUS")
        assert r["requires_review"]   is True
        assert r["parser_confidence"] <= 0.65

    def test_setpoint_suffix_ambiguity(self):
        """LIC_501_SP.PV — 'SP' suffix is a setpoint, not a PV — class ambiguity."""
        r = parse_tag("LIC_501_SP.PV")
        # Should flag for review due to SP suffix
        assert r["requires_review"] is True


# ── Tool 2: validate_measurement_compatibility — 5 tests ──────────────────

class TestValidateMeasurementCompatibility:

    def test_matching_temperature_unit(self):
        """degC on a temperature instrument — valid."""
        r = validate_compat("degC", "temperature", "TI")
        assert r["is_compatible"] is True
        assert r["severity"]      == "OK"
        assert r["violation"]     is None

    def test_flow_unit_on_temperature_instrument(self):
        """m3/h on temperature — UNIT_MISMATCH blocker."""
        r = validate_compat("m3/h", "temperature", "TI")
        assert r["is_compatible"] is False
        assert r["severity"]      == "BLOCKER"
        assert "UNIT_MISMATCH"    in r["violation"]

    def test_pressure_unit_on_current_instrument(self):
        """barg on current instrument — UNIT_MISMATCH."""
        r = validate_compat("barg", "current", "AMP")
        assert r["is_compatible"] is False
        assert r["severity"]      == "BLOCKER"

    def test_valid_current_pair(self):
        """A on current instrument — valid."""
        r = validate_compat("A", "current", "AMP")
        assert r["is_compatible"] is True
        assert r["severity"]      == "OK"

    def test_bara_as_pressure_unit(self):
        """bara is a valid pressure unit."""
        r = validate_compat("bara", "pressure", "PI")
        assert r["is_compatible"] is True


# ── Tool 3: check_telemetry_quality — 5 tests ─────────────────────────────

class TestCheckTelemetryQuality:

    def test_plausible_clean_tag(self):
        """Normal temperature sensor within design range."""
        r = check_telemetry(185.4, 12.3, 0.0, 280.0)
        assert r["is_plausible"] is True
        assert r["flags"]        == []
        assert r["severity"]     == "OK"

    def test_flatlined_sensor(self):
        """std=0, mean≠0 → FLATLINED."""
        r = check_telemetry(142.0, 0.0, 0.0, 280.0)
        assert r["is_plausible"]  is False
        assert "FLATLINED"        in r["flags"]
        assert "DEAD_SENSOR"      not in r["flags"]

    def test_dead_sensor(self):
        """mean=0, std=0 → DEAD_SENSOR."""
        r = check_telemetry(0.0, 0.0, 0.0, 280.0)
        assert r["is_plausible"] is False
        assert "DEAD_SENSOR"     in r["flags"]
        assert r["severity"]     == "BLOCKER"

    def test_out_of_range_sensor(self):
        """mean=999 >> design_max=18 → OUT_OF_INSTRUMENT_RANGE."""
        r = check_telemetry(999.0, 5.1, 0.0, 18.0)
        assert r["is_plausible"]          is False
        assert "OUT_OF_INSTRUMENT_RANGE"  in r["flags"]
        assert r["severity"]              == "BLOCKER"

    def test_reading_exactly_at_design_max(self):
        """mean exactly at design_max — should NOT flag (within 5% tolerance)."""
        r = check_telemetry(280.0, 5.0, 0.0, 280.0)
        assert r["is_plausible"] is True
        assert r["flags"]        == []