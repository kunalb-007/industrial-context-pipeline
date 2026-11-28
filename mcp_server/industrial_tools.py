"""
Three deterministic PI tag validation tools for the Industrial Context Pipeline.

Dual-mode design:
  - Local demo:  python mcp_server/industrial_tools.py  (FastMCP stdio server)
  - Cloud/prod:  import _parse_tag_metadata_impl etc. directly (no subprocess)
"""

import re
from fastmcp import FastMCP

mcp = FastMCP("industrial-tools")


# ─────────────────────────────────────────────────────────────────────────────
# Lookup tables  (module-level constants — never mutated)
# ─────────────────────────────────────────────────────────────────────────────

# Instrument type code → measured variable name
VARIABLE_MAP: dict[str, str] = {
    "TI":  "temperature",
    "TE":  "temperature",
    "PI":  "pressure",
    "PT":  "pressure",
    "FI":  "flow",
    "FT":  "flow",
    "FIC": "flow",
    "LI":  "level",
    "LT":  "level",
    "LIC": "level",
    "AMP": "current",
    "POS": "position",
}

# Measured variable → set of physically valid units
COMPATIBLE_UNITS: dict[str, set[str]] = {
    "temperature": {"degC", "degF", "K"},
    "pressure":    {"barg", "bara", "psi", "psig", "kPa", "MPa"},
    "flow":        {"m3/h", "kg/h", "t/h", "l/min", "USGPM"},
    "level":       {"%", "mm", "m"},
    "current":     {"A", "mA"},
    "position":    {"%"},
    "state":       {"bool", "0/1"},
}

# Tag suffixes that indicate a setpoint or feedback (not a live process value)
# These are structurally ambiguous — route to SME regardless of everything else
_REVIEW_SUFFIXES: set[str] = {"SP", "FB", "DO", "AO"}

# Two regex patterns tried in order:
# Pattern 1 — ISA-5.1 style:   "101_TI_401A.PV"
#   Group 1: unit prefix  (101)
#   Group 2: type code    (TI)
#   Group 3: loop number  (401)
#   Group 4: train suffix (A | B | "")
#   Group 5: tag suffix   (PV | SP | FB | DI | ...)
_ISA = re.compile(
    r"^(\d+)_([A-Z]+)_(\d+)([AB]?)\.(PV|SP|FB|DI|DO|AO|AI)$"
)

# Pattern 2 — Site convention:  "P201A_AMP.PV", "FCV301_POS_FB.PV"
#   Group 1: equipment fragment  (P201A | FCV301)
#   Group 2: type fragment       (AMP | POS_FB)
#   Group 3: tag suffix          (PV | SP | FB | ...)
_SITE = re.compile(
    r"^([A-Z]+-?\d+[AB]?)_([A-Z][A-Z0-9_]*)\.(PV|SP|FB|DI|DO|AO|AI)$"
)

# Regex to pull a trailing A/B train letter from an equipment fragment
_TRAIN = re.compile(r"([AB])$")


# ─────────────────────────────────────────────────────────────────────────────
# Task 7 — parse_tag_metadata
# ─────────────────────────────────────────────────────────────────────────────

def _parse_tag_metadata_impl(tag_name: str) -> dict:
    """
    Extract structured metadata from a raw PI tag name.

    Tries ISA-5.1 pattern first, then site convention pattern.
    Returns AMBIGUOUS when:
      - Train suffix absent from an ISA tag (could be A or B train)
      - Tag suffix indicates setpoint / feedback (SP, FB, DO, AO)
      - Type code is not in VARIABLE_MAP (instrument class unclear)
    Returns UNKNOWN when neither pattern matches at all.
    Never calls an LLM. Never guesses equipment names.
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

    # ── Try ISA-5.1 pattern ──────────────────────────────────────────────
    m = _ISA.match(tag_name)
    if m:
        _, type_code, loop_num, train, suffix = m.groups()

        result["instrument_type_code"] = type_code
        result["loop_number"]          = loop_num
        result["train_suffix"]         = train or None
        result["tag_suffix"]           = suffix
        result["detected_variable"]    = VARIABLE_MAP.get(type_code)

        # Setpoint / feedback suffix → ambiguous instrument class
        if suffix in _REVIEW_SUFFIXES and suffix != "FB":
            result["parser_status"]     = "AMBIGUOUS"
            result["parser_confidence"] = 0.60
            result["requires_review"]   = True
            return result

        # Unknown instrument type code
        if result["detected_variable"] is None:
            result["parser_status"]     = "AMBIGUOUS"
            result["parser_confidence"] = 0.50
            result["requires_review"]   = True
            return result

        # ISA tag but no A/B train suffix — could map to either train
        if not train:
            result["parser_status"]     = "AMBIGUOUS"
            result["parser_confidence"] = 0.65
            result["requires_review"]   = True
            return result

        # Clean ISA parse — high confidence
        result["parser_status"]     = "PARSED"
        result["parser_confidence"] = 0.95
        result["requires_review"]   = False
        return result

    # ── Try site convention pattern ──────────────────────────────────────
    m = _SITE.match(tag_name)
    if m:
        equip_part, type_part, suffix = m.groups()

        # Type code is the first segment before any underscore in the type fragment
        type_code = type_part.split("_")[0]
        variable  = VARIABLE_MAP.get(type_code)
        train_m   = _TRAIN.search(equip_part.replace("-", ""))
        train     = train_m.group(1) if train_m else None

        result["instrument_type_code"] = type_code
        result["tag_suffix"]           = suffix
        result["detected_variable"]    = variable
        result["train_suffix"]         = train

        if suffix in _REVIEW_SUFFIXES and suffix != "FB":
            result["parser_status"]     = "AMBIGUOUS"
            result["parser_confidence"] = 0.60
            result["requires_review"]   = True
            return result

        if variable is None:
            result["parser_status"]     = "AMBIGUOUS"
            result["parser_confidence"] = 0.50
            result["requires_review"]   = True
            return result

        # Site convention parse — slightly lower confidence than ISA
        result["parser_status"]     = "PARSED"
        result["parser_confidence"] = 0.80
        result["requires_review"]   = False
        return result

    # ── Neither pattern matched ──────────────────────────────────────────
    # result already holds UNKNOWN / requires_review=True defaults
    return result


@mcp.tool()
def parse_tag_metadata(tag_name: str) -> dict:
    """Extract structured metadata from a raw PI tag name. Rule-based, no LLM."""
    return _parse_tag_metadata_impl(tag_name)


# ─────────────────────────────────────────────────────────────────────────────
# Task 8 — validate_measurement_compatibility
# ─────────────────────────────────────────────────────────────────────────────

def _validate_measurement_compatibility_impl(
        tag_unit: str,
        measured_variable: str,
        instrument_type: str,
) -> dict:
    """
    Confirm the tag's declared unit is physically compatible with its variable.

    Compatibility matrix is hardcoded — not retrieved, not generated by LLM.
    Returns BLOCKER severity on any mismatch; never returns a false positive
    on a correctly-spec'd tag.

    Args:
        tag_unit:           Unit string from pi_tags.csv (e.g. "degC", "m3/h")
        measured_variable:  Variable name from parse result (e.g. "temperature")
        instrument_type:    Instrument type code (e.g. "TI") — used for context
                            in violation messages; not used for routing logic.
    """
    # Unknown variable — cannot validate, treat as warning not blocker
    valid_units = COMPATIBLE_UNITS.get(measured_variable)
    if valid_units is None:
        return {
            "is_compatible": False,
            "violation": (
                f"UNKNOWN_VARIABLE: '{measured_variable}' has no compatibility "
                f"rules defined — manual review required"
            ),
            "severity": "WARNING",
        }

    if tag_unit in valid_units:
        return {"is_compatible": True, "violation": None, "severity": "OK"}

    return {
        "is_compatible": False,
        "violation": (
            f"UNIT_MISMATCH: unit '{tag_unit}' is not valid for a "
            f"{measured_variable} instrument (type: {instrument_type}). "
            f"Valid units: {', '.join(sorted(valid_units))}"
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
    return _validate_measurement_compatibility_impl(
        tag_unit, measured_variable, instrument_type
    )


# ─────────────────────────────────────────────────────────────────────────────
# Task 9 — check_telemetry_quality
# ─────────────────────────────────────────────────────────────────────────────

def _check_telemetry_quality_impl(
        mean_val: float,
        std_val: float,
        instrument_min: float,
        instrument_max: float,
) -> dict:
    """
    Flag sensors with data quality problems that would corrupt the knowledge graph.

    Rules (applied in this order — order matters for double-flag prevention):
      1. mean=0 AND std=0  → DEAD_SENSOR (no signal at all)
      2. std=0 AND mean≠0  → FLATLINED   (sensor stuck at a value)
      3. mean outside [min - 5%, max + 5%]  → OUT_OF_INSTRUMENT_RANGE
         (rule 3 is skipped if DEAD_SENSOR already flagged, since mean=0
          would trivially trigger range check on any instrument with min > 0)

    Design limits MUST be passed in by the caller (from instrument_index.csv).
    This function never looks up limits itself — that is intentional.
    """
    flags: list[str] = []

    # Rule 1 — dead sensor (checked before flatline to prevent double-flag)
    if mean_val == 0.0 and std_val == 0.0:
        flags.append("DEAD_SENSOR")

    # Rule 2 — flatlined (non-zero mean, zero std)
    elif std_val == 0.0:
        flags.append("FLATLINED")

    # Rule 3 — out of instrument range (skip for dead sensors)
    if "DEAD_SENSOR" not in flags:
        upper = instrument_max * 1.05
        # For instruments with min=0, lower bound is just -0.05 (5% below zero)
        lower = instrument_min - (0.05 * abs(instrument_min)) if instrument_min != 0 else -0.05
        if mean_val > upper or mean_val < lower:
            flags.append("OUT_OF_INSTRUMENT_RANGE")

    if not flags:
        return {"is_plausible": True, "flags": [], "severity": "OK"}

    # BLOCKER if any flag is a data-integrity stopper
    _blockers = {"DEAD_SENSOR", "OUT_OF_INSTRUMENT_RANGE"}
    severity = "BLOCKER" if any(f in _blockers for f in flags) else "WARNING"
    return {"is_plausible": False, "flags": flags, "severity": severity}


@mcp.tool()
def check_telemetry_quality(
        mean_val: float,
        std_val: float,
        instrument_min: float,
        instrument_max: float,
) -> dict:
    """Flag sensors with data quality problems using caller-supplied design limits."""
    return _check_telemetry_quality_impl(mean_val, std_val, instrument_min, instrument_max)


# ─────────────────────────────────────────────────────────────────────────────
# Task 10 — MCP server entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Only active when run as a standalone process (local demo with USE_MCP_TRANSPORT=true).
    # On Streamlit Community Cloud the _impl functions are imported directly
    mcp.run(transport="stdio")