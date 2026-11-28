"""
mcp_server/industrial_tools.py

Three deterministic engineering validation tools.
Dual-mode: FastMCP server (local demo) OR direct import (cloud deployment).

Usage (local demo):  python mcp_server/industrial_tools.py
Usage (cloud):       from mcp_server.industrial_tools import (
                         _parse_tag_metadata_impl,
                         _validate_measurement_compatibility_impl,
                         _check_telemetry_quality_impl
                     )
"""

import re
from fastmcp import FastMCP

mcp = FastMCP("industrial-tools")


# ── Lookup tables ──────────────────────────────────────────────────────────

# Instrument type code → measured variable
VARIABLE_MAP: dict[str, str] = {
    "TI":  "temperature",  "TE": "temperature",
    "PI":  "pressure",     "PT": "pressure",
    "FI":  "flow",         "FT": "flow",   "FIC": "flow",
    "LI":  "level",        "LT": "level",  "LIC": "level",
    "AMP": "current",
    "POS": "position",
}

# Measured variable → valid units
COMPATIBLE_UNITS: dict[str, set[str]] = {
    "temperature": {"degC", "degF", "K"},
    "pressure":    {"barg", "bara", "psi", "psig", "kPa", "MPa"},
    "flow":        {"m3/h", "kg/h", "t/h", "l/min", "USGPM"},
    "level":       {"%", "mm", "m"},
    "current":     {"A", "mA"},
    "position":    {"%"},
    "state":       {"bool", "0/1"},
}

# Equipment classes that always come in A/B trains
AB_TRAIN_CLASSES: set[str] = {"HEAT_EXCHANGER", "CENTRIFUGAL_PUMP"}

# Regex patterns for tag name parsing
# Pattern 1: ISA-5.1 — e.g. "101_TI_401A.PV"
_ISA_PATTERN = re.compile(
    r"^(\d+)_([A-Z]+)_(\d+)([AB]?)\.(PV|SP|FB|DI|DO|AO|AI)$"
)
# Pattern 2: Site convention — e.g. "P201A_AMP.PV", "FCV301_POS_FB.PV"
_SITE_PATTERN = re.compile(
    r"^([A-Z]+-?\d+[AB]?)_([A-Z_]+)\.(PV|SP|FB|DI|DO|AO|AI)$"
)


# ── Tool 1: parse_tag_metadata ─────────────────────────────────────────────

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
    m = _ISA_PATTERN.match(tag_name)
    if m:
        _, type_code, loop_num, train, suffix = m.groups()
        variable = VARIABLE_MAP.get(type_code)
        result["instrument_type_code"] = type_code
        result["loop_number"]          = loop_num
        result["train_suffix"]         = train if train else None
        result["tag_suffix"]           = suffix
        result["detected_variable"]    = variable

        # Setpoint suffix → class ambiguity
        if suffix == "SP":
            result["parser_status"]     = "AMBIGUOUS"
            result["parser_confidence"] = 0.60
            result["requires_review"]   = True
        elif variable and not train:
            # No train suffix — could be A or B
            result["parser_status"]     = "AMBIGUOUS"
            result["parser_confidence"] = 0.65
            result["requires_review"]   = True
        elif variable:
            result["parser_status"]     = "PARSED"
            result["parser_confidence"] = 0.95
            result["requires_review"]   = False
        else:
            result["parser_status"]     = "AMBIGUOUS"
            result["parser_confidence"] = 0.50
            result["requires_review"]   = True
        return result

    # Try site convention pattern
    m = _SITE_PATTERN.match(tag_name)
    if m:
        equip_part, type_part, suffix = m.groups()
        # Extract type code (last segment of type_part if underscore-joined)
        type_code = type_part.split("_")[0]
        variable  = VARIABLE_MAP.get(type_code)
        # Train suffix from equipment part (e.g. "P201A" → "A")
        train_match = re.search(r"([AB])$", equip_part.replace("-", ""))
        train = train_match.group(1) if train_match else None

        result["instrument_type_code"] = type_code
        result["tag_suffix"]           = suffix
        result["detected_variable"]    = variable
        result["train_suffix"]         = train

        if variable:
            result["parser_status"]     = "PARSED"
            result["parser_confidence"] = 0.80
            result["requires_review"]   = False
        else:
            result["parser_status"]     = "AMBIGUOUS"
            result["parser_confidence"] = 0.50
            result["requires_review"]   = True
        return result

    # Neither pattern matched
    result["parser_status"]     = "UNKNOWN"
    result["parser_confidence"] = 0.0
    result["requires_review"]   = True
    return result


@mcp.tool()
def parse_tag_metadata(tag_name: str) -> dict:
    """Extract structured metadata from a raw PI tag name."""
    return _parse_tag_metadata_impl(tag_name)


# ── Tool 2: validate_measurement_compatibility ─────────────────────────────

def _validate_measurement_compatibility_impl(
        tag_unit: str,
        measured_variable: str,
        instrument_type: str,
) -> dict:
    """
    Confirm tag unit is physically compatible with its measured variable.
    Hardcoded compatibility matrix — no LLM.
    """
    valid_units = COMPATIBLE_UNITS.get(measured_variable, set())

    if not measured_variable or not valid_units:
        return {
            "is_compatible": False,
            "violation": f"UNKNOWN_VARIABLE: '{measured_variable}' has no compatibility rules",
            "severity": "WARNING",
        }

    if tag_unit in valid_units:
        return {"is_compatible": True, "violation": None, "severity": "OK"}

    return {
        "is_compatible": False,
        "violation": (
            f"UNIT_MISMATCH: unit '{tag_unit}' cannot apply to "
            f"{measured_variable} instrument (valid: {', '.join(sorted(valid_units))})"
        ),
        "severity": "BLOCKER",
    }


@mcp.tool()
def validate_measurement_compatibility(
        tag_unit: str,
        measured_variable: str,
        instrument_type: str,
) -> dict:
    """Confirm tag unit is physically compatible with its measured variable."""
    return _validate_measurement_compatibility_impl(tag_unit, measured_variable, instrument_type)


# ── Tool 3: check_telemetry_quality ───────────────────────────────────────

def _check_telemetry_quality_impl(
        mean_val: float,
        std_val: float,
        instrument_min: float,
        instrument_max: float,
) -> dict:
    """
    Flag sensors with data quality problems.
    Design limits must be passed in — this function never looks them up itself.
    """
    flags: list[str] = []

    if std_val == 0.0 and mean_val == 0.0:
        flags.append("DEAD_SENSOR")
    elif std_val == 0.0:
        flags.append("FLATLINED")

    upper_limit = instrument_max * 1.05
    lower_limit = instrument_min - (0.05 * abs(instrument_min)) if instrument_min != 0 else -0.05
    if mean_val > upper_limit or mean_val < lower_limit:
        # Don't double-flag dead sensors as out-of-range
        if "DEAD_SENSOR" not in flags:
            flags.append("OUT_OF_INSTRUMENT_RANGE")

    if not flags:
        return {"is_plausible": True, "flags": [], "severity": "OK"}

    # Severity: any blocker-class flag → BLOCKER
    blocker_flags = {"DEAD_SENSOR", "OUT_OF_INSTRUMENT_RANGE"}
    severity = "BLOCKER" if any(f in blocker_flags for f in flags) else "WARNING"
    return {"is_plausible": False, "flags": flags, "severity": severity}


@mcp.tool()
def check_telemetry_quality(
        mean_val: float,
        std_val: float,
        instrument_min: float,
        instrument_max: float,
) -> dict:
    """Flag sensors with data quality problems using provided design limits."""
    return _check_telemetry_quality_impl(mean_val, std_val, instrument_min, instrument_max)


# ── MCP server entry point ─────────────────────────────────────────────────

if __name__ == "__main__":
    mcp.run(transport="stdio")