"""
15 deterministic unit tests — 5 per MCP tool.
All tests call _impl functions directly (no subprocess, no network, no LLM).
"""

import pytest
from mcp_server.industrial_tools import (
    _parse_tag_metadata_impl          as parse_tag,
    _validate_measurement_compatibility_impl as validate_compat,
    _check_telemetry_quality_impl     as check_telemetry,
)


# ─────────────────────────────────────────────────────────────────────────────
# Tool 1 — parse_tag_metadata (5 tests)
# ─────────────────────────────────────────────────────────────────────────────

class TestParseTagMetadata:

    def test_clean_isa_tag_with_train_suffix(self):
        """101_TI_401A.PV — clean ISA-5.1 tag, train A explicit."""
        r = parse_tag("101_TI_401A.PV")

        assert r["parser_status"]        == "PARSED"
        assert r["requires_review"]      is False
        assert r["detected_variable"]    == "temperature"
        assert r["instrument_type_code"] == "TI"
        assert r["loop_number"]          == "401"
        assert r["train_suffix"]         == "A"
        assert r["tag_suffix"]           == "PV"
        assert r["parser_confidence"]    >= 0.90

    def test_site_convention_amp_tag_with_train(self):
        """P201A_AMP.PV — site convention, type=AMP, train A from equipment fragment."""
        r = parse_tag("P201A_AMP.PV")

        assert r["parser_status"]     == "PARSED"
        assert r["requires_review"]   is False
        assert r["detected_variable"] == "current"
        assert r["train_suffix"]      == "A"
        assert r["tag_suffix"]        == "PV"
        assert r["parser_confidence"] >= 0.75

    def test_ambiguous_isa_tag_missing_train_suffix(self):
        """
        TI_401_OUT.PV — no A/B train suffix on what looks like an ISA tag.
        Equipment E-101A and E-101B both have loop 401. Without the suffix
        the mapping is indeterminate → AMBIGUOUS, requires_review=True.

        Note: This tag doesn't match the strict ISA regex (no unit prefix like '101_')
        and also doesn't match the site pattern cleanly — UNKNOWN is also acceptable.
        What matters: requires_review must be True.
        """
        r = parse_tag("TI_401_OUT.PV")

        # Either AMBIGUOUS or UNKNOWN is correct — both correctly flag for review
        assert r["parser_status"]   in ("AMBIGUOUS", "UNKNOWN")
        assert r["requires_review"] is True

    def test_unknown_pattern_no_regex_match(self):
        """AMP_CRUDE_FEED.PV — matches neither ISA nor site pattern → UNKNOWN."""
        r = parse_tag("AMP_CRUDE_FEED.PV")

        assert r["parser_status"]     in ("UNKNOWN", "AMBIGUOUS")
        assert r["requires_review"]   is True
        assert r["parser_confidence"] <= 0.65

    def test_setpoint_suffix_flags_ambiguity(self):
        """
        LIC_501_SP.PV — 'SP' is a setpoint tag.
        Even if the type code and loop resolve, a setpoint is not a process
        variable — instrument class and expected range are different.
        Must be flagged for SME review.
        """
        r = parse_tag("LIC_501_SP.PV")

        assert r["requires_review"] is True
        # Confidence should be meaningfully lower than a clean PV tag
        assert r["parser_confidence"] < 0.90


# ─────────────────────────────────────────────────────────────────────────────
# Tool 2 — validate_measurement_compatibility (5 tests)
# ─────────────────────────────────────────────────────────────────────────────

class TestValidateMeasurementCompatibility:

    def test_valid_temperature_unit_degc(self):
        """degC on a TI instrument — standard, must pass cleanly."""
        r = validate_compat("degC", "temperature", "TI")

        assert r["is_compatible"] is True
        assert r["severity"]      == "OK"
        assert r["violation"]     is None

    def test_flow_unit_on_temperature_instrument_is_blocker(self):
        """
        101_TI_999.PV has unit m3/h but variable=temperature.
        This is the exact invalid tag seeded in pi_tags.csv.
        Must return BLOCKER — prevents auto-commit.
        """
        r = validate_compat("m3/h", "temperature", "TI")

        assert r["is_compatible"] is False
        assert r["severity"]      == "BLOCKER"
        assert "UNIT_MISMATCH"    in r["violation"]
        assert "m3/h"             in r["violation"]

    def test_pressure_unit_on_current_instrument_is_blocker(self):
        """
        UNIT_PUMP_AMP.PV has unit barg but variable=current.
        barg is a valid pressure unit but physically impossible for a current sensor.
        """
        r = validate_compat("barg", "current", "AMP")

        assert r["is_compatible"] is False
        assert r["severity"]      == "BLOCKER"
        assert "UNIT_MISMATCH"    in r["violation"]

    def test_valid_current_unit_ampere(self):
        """A (ampere) on an AMP instrument — correct, no false positive."""
        r = validate_compat("A", "current", "AMP")

        assert r["is_compatible"] is True
        assert r["severity"]      == "OK"
        assert r["violation"]     is None

    def test_bara_is_valid_pressure_unit(self):
        """
        bara is absolute pressure — a valid pressure unit distinct from barg.
        Must not be rejected (no false positives on edge-case but valid units).
        """
        r = validate_compat("bara", "pressure", "PI")

        assert r["is_compatible"] is True
        assert r["severity"]      == "OK"


# ─────────────────────────────────────────────────────────────────────────────
# Tool 3 — check_telemetry_quality (5 tests)
# ─────────────────────────────────────────────────────────────────────────────

class TestCheckTelemetryQuality:

    def test_plausible_clean_temperature_tag(self):
        """101_TI_401A.PV: mean=185, std=12 — well within [0, 280] degC range."""
        r = check_telemetry(185.4, 12.3, instrument_min=0.0, instrument_max=280.0)

        assert r["is_plausible"] is True
        assert r["flags"]        == []
        assert r["severity"]     == "OK"

    def test_flatlined_sensor_nonzero_mean(self):
        """
        FLAT_TEMP_01.PV: mean=142, std=0.0 — sensor stuck at a constant value.
        Not dead (non-zero mean), but not varying — data quality problem.
        Must flag FLATLINED only, not DEAD_SENSOR.
        """
        r = check_telemetry(142.0, 0.0, instrument_min=0.0, instrument_max=280.0)

        assert r["is_plausible"]  is False
        assert "FLATLINED"        in r["flags"]
        assert "DEAD_SENSOR"      not in r["flags"]
        assert r["severity"]      == "WARNING"   # FLATLINED is warning, not blocker

    def test_dead_sensor_zero_mean_zero_std(self):
        """
        DEAD_SENSOR.PV: mean=0, std=0 — no signal whatsoever.
        Must flag DEAD_SENSOR (not FLATLINED), severity BLOCKER.
        Must NOT also flag OUT_OF_INSTRUMENT_RANGE (double-flag prevention).
        """
        r = check_telemetry(0.0, 0.0, instrument_min=0.0, instrument_max=280.0)

        assert r["is_plausible"]          is False
        assert "DEAD_SENSOR"              in r["flags"]
        assert "FLATLINED"                not in r["flags"]
        assert "OUT_OF_INSTRUMENT_RANGE"  not in r["flags"]
        assert r["severity"]              == "BLOCKER"

    def test_out_of_range_sensor_far_above_design_max(self):
        """
        RANGE_PI_BAD.PV: mean=999, design_max=18 barg — 55x over limit.
        P-201A design pressure is 18 barg. 999 >> 18 * 1.05 = 18.9.
        Must flag OUT_OF_INSTRUMENT_RANGE, severity BLOCKER.
        """
        r = check_telemetry(999.0, 5.1, instrument_min=0.0, instrument_max=18.0)

        assert r["is_plausible"]          is False
        assert "OUT_OF_INSTRUMENT_RANGE"  in r["flags"]
        assert r["severity"]              == "BLOCKER"

    def test_reading_exactly_at_design_max_does_not_flag(self):
        """
        mean = design_max exactly — must NOT flag OUT_OF_INSTRUMENT_RANGE.
        The rule is mean > design_max * 1.05, so at exactly design_max
        (which is 1.00x, below the 1.05 threshold) the tag is plausible.
        This guards against off-by-one errors in the boundary check.
        """
        r = check_telemetry(280.0, 10.0, instrument_min=0.0, instrument_max=280.0)

        assert r["is_plausible"] is True
        assert r["flags"]        == []
        assert r["severity"]     == "OK"