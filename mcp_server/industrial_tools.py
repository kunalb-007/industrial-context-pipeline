"""
mcp_server/industrial_tools.py

Three deterministic PI tag validation tools.
Pure Python — no FastMCP dependency.

These functions ARE the MCP tools. The @mcp.tool() decorator has been
removed because FastMCP is no longer a project dependency.

For the demo / Loom video: run scripts/demo_mcp_tools.py to show
the validation logic working interactively in the terminal.

Usage in the pipeline (direct import — works everywhere):
    from mcp_server.industrial_tools import (
        _parse_tag_metadata_impl,
        _validate_measurement_compatibility_impl,
        _check_telemetry_quality_impl,
    )
"""

import re


# ─────────────────────────────────────────────────────────────────────────────
# Lookup tables
# ─────────────────────────────────────────────────────────────────────────────

VARIABLE_MAP: dict[str, str] = {
    "TI":    "temperature",
    "TE":    "temperature",
    "PI":    "pressure",
    "PT":    "pressure",
    "FI":    "flow",
    "FT":    "flow",
    "FIC":   "flow",
    "LI":    "level",
    "LT":    "level",
    "LIC":   "level",
    "AMP":   "current",
    "POS":   "position",
    "STATE": "state",      # discrete state tags e.g. PSV401_STATE.DI
    "PSV":   "state",      # safety valve open/close state
}

COMPATIBLE_UNITS: dict[str, set[str]] = {
    "temperature": {"degC", "degF", "K"},
    "pressure":    {"barg", "bara", "psi", "psig", "kPa", "MPa"},
    "flow":        {"m3/h", "kg/h", "t/h", "l/min", "USGPM"},
    "level":       {"%", "mm", "m"},
    "current":     {"A", "mA"},
    "position":    {"%"},
    "state":       {"bool", "0/1"},
}

# Suffixes that indicate a setpoint/feedback — structurally ambiguous
_REVIEW_SUFFIXES: set[str] = {"SP", "DO", "AO"}

# ISA-5.1:         101_TI_401A.PV
_ISA = re.compile(
    r"^(\d+)_([A-Z]+)_(\d+)([AB]?)\.(PV|SP|FB|DI|DO|AO|AI)$"
)
# Site convention: P201A_AMP.PV  /  FCV301_POS_FB.PV
_SITE = re.compile(
    r"^([A-Z]+-?\d+[AB]?)_([A-Z][A-Z0-9_]*)\.(PV|SP|FB|DI|DO|AO|AI)$"
)
_TRAIN = re.compile(r"([AB])$")

# Loop numbers that are single-train (no A/B variant exists).
# When the ISA parser finds no train suffix for these loops,
# it returns PARSED (not AMBIGUOUS) because there is no ambiguity.
_SINGLE_TRAIN_LOOPS: set[str] = {"301", "501"}

# ─────────────────────────────────────────────────────────────────────────────
# Tool 1 — parse_tag_metadata
# ─────────────────────────────────────────────────────────────────────────────

def _parse_tag_metadata_impl(tag_name: str) -> dict:
    """
    Extract structured metadata from a raw PI tag name.
    Rule-based only — no LLM, no I/O.
    """
    result: dict = {
        "raw_tag":               tag_name,
        "detected_variable":     None,
        "loop_number":           None,
        "train_suffix":          None,
        "instrument_type_code":  None,
        "tag_suffix":            None,
        "parser_confidence":     0.0,
        "parser_status":         "UNKNOWN",
        "requires_review":       True,
    }

    # Try ISA-5.1 pattern first
    m = _ISA.match(tag_name)
    if m:
        _, type_code, loop_num, train, suffix = m.groups()
        result.update({
            "instrument_type_code": type_code,
            "loop_number":          loop_num,
            "train_suffix":         train or None,
            "tag_suffix":           suffix,
            "detected_variable":    VARIABLE_MAP.get(type_code),
        })

        if suffix in _REVIEW_SUFFIXES:
            result.update({"parser_status": "AMBIGUOUS", "parser_confidence": 0.60})
        elif result["detected_variable"] is None:
            result.update({"parser_status": "AMBIGUOUS", "parser_confidence": 0.50})
        elif not train:
            # Only flag AMBIGUOUS if A/B trains are known for this loop.
            # Single-train loops (301 = FCV, 501 = LV) are unambiguous.
            if loop_num in _SINGLE_TRAIN_LOOPS:
                result.update({
                    "parser_status":    "PARSED",
                    "parser_confidence": 0.90,
                    "requires_review":  False,
                })
            else:
                result.update({
                    "parser_status":    "AMBIGUOUS",
                    "parser_confidence": 0.65,
                })
        else:
            result.update({
                "parser_status":    "PARSED",
                "parser_confidence": 0.95,
                "requires_review":  False,
            })
        return result

    # Try site convention pattern
    m = _SITE.match(tag_name)
    if m:
        equip_part, type_part, suffix = m.groups()
        type_code = type_part.split("_")[0]
        variable  = VARIABLE_MAP.get(type_code)
        train_m   = _TRAIN.search(equip_part.replace("-", ""))
        train     = train_m.group(1) if train_m else None

        # Extract loop number from numeric digits in equipment fragment
        loop_m = re.search(r"(\d{3})", equip_part.replace("-", ""))
        loop_number = loop_m.group(1) if loop_m else None

        result.update({
            "instrument_type_code": type_code,
            "tag_suffix":           suffix,
            "detected_variable":    variable,
            "train_suffix":         train,
            "loop_number":          loop_number
        })

        if suffix in _REVIEW_SUFFIXES:
            result.update({"parser_status": "AMBIGUOUS", "parser_confidence": 0.60})
        elif variable is None:
            result.update({"parser_status": "AMBIGUOUS", "parser_confidence": 0.50})
        else:
            result.update({
                "parser_status":    "PARSED",
                "parser_confidence": 0.80,
                "requires_review":  False,
            })
        return result

    # Neither pattern matched — return UNKNOWN defaults
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Tool 2 — validate_measurement_compatibility
# ─────────────────────────────────────────────────────────────────────────────

def _validate_measurement_compatibility_impl(
        tag_unit: str,
        measured_variable: str,
        instrument_type: str,
) -> dict:
    """
    Confirm tag unit is physically compatible with its measured variable.
    Hardcoded compatibility matrix — no LLM.
    """
    valid_units = COMPATIBLE_UNITS.get(measured_variable)

    if valid_units is None:
        return {
            "is_compatible": False,
            "violation": f"UNKNOWN_VARIABLE: '{measured_variable}' has no rules defined",
            "severity":  "WARNING",
        }

    if tag_unit in valid_units:
        return {"is_compatible": True, "violation": None, "severity": "OK"}

    return {
        "is_compatible": False,
        "violation": (
            f"UNIT_MISMATCH: unit '{tag_unit}' is not valid for a "
            f"{measured_variable} instrument (type: {instrument_type}). "
            f"Valid: {', '.join(sorted(valid_units))}"
        ),
        "severity": "BLOCKER",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool 3 — check_telemetry_quality
# ─────────────────────────────────────────────────────────────────────────────

def _check_telemetry_quality_impl(
        mean_val: float,
        std_val: float,
        instrument_min: float,
        instrument_max: float,
) -> dict:
    """
    Flag sensors with data quality problems using caller-supplied design limits.
    Design limits must come from instrument_index.csv — never from the LLM.
    """
    flags: list[str] = []

    # Rule 1 — dead sensor (checked before flatline to prevent double-flag)
    if mean_val == 0.0 and std_val == 0.0:
        flags.append("DEAD_SENSOR")
    # Rule 2 — flatlined (non-zero mean, zero std)
    elif std_val == 0.0:
        flags.append("FLATLINED")

    # Rule 3 — out of range (skipped for dead sensors)
    if "DEAD_SENSOR" not in flags:
        upper = instrument_max * 1.05
        lower = instrument_min - (0.05 * abs(instrument_min)) if instrument_min != 0 else -0.05
        if mean_val > upper or mean_val < lower:
            flags.append("OUT_OF_INSTRUMENT_RANGE")

    if not flags:
        return {"is_plausible": True, "flags": [], "severity": "OK"}

    _blockers = {"DEAD_SENSOR", "OUT_OF_INSTRUMENT_RANGE"}
    severity = "BLOCKER" if any(f in _blockers for f in flags) else "WARNING"
    return {"is_plausible": False, "flags": flags, "severity": severity}


# ─────────────────────────────────────────────────────────────────────────────
# Public aliases (the pipeline imports these names)
# ─────────────────────────────────────────────────────────────────────────────
# These exist so callers never need to know the _impl naming convention.
# Both names point to the same function object.

parse_tag_metadata                 = _parse_tag_metadata_impl
validate_measurement_compatibility = _validate_measurement_compatibility_impl
check_telemetry_quality            = _check_telemetry_quality_impl