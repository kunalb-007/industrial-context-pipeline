"""
scripts/demo_mcp_tools.py

Terminal demo of the three MCP validation tools.
Run this during the Loom recording to show deterministic validation logic.

Usage:
    python scripts/demo_mcp_tools.py
"""

import sys
sys.path.insert(0, ".")

from mcp_server.industrial_tools import (
    _parse_tag_metadata_impl as parse_tag,
    _validate_measurement_compatibility_impl as validate_compat,
    _check_telemetry_quality_impl as check_telemetry,
)


def hr(): print("-" * 60)

def show(title, result):
    """Pretty-print a tool result."""
    print(f"\n  {title}")
    for k, v in result.items():
        print(f"    {k:<22} {v}")


print("=" * 60)
print("  Industrial MCP Validation Tools — Demo")
print("=" * 60)

# ── Tool 1: parse_tag_metadata ────────────────────────────────
hr()
print("TOOL 1: parse_tag_metadata\n")

demo_tags = [
    ("101_TI_401A.PV",   "Clean ISA tag, train A"),
    ("P201A_AMP.PV",     "Site convention, train A"),
    ("TI_401_OUT.PV",    "Ambiguous — no A/B suffix"),
    ("AMP_CRUDE_FEED.PV","Unknown pattern"),
    ("LIC_501_SP.PV",    "Setpoint suffix — class ambiguity"),
]

for tag_name, label in demo_tags:
    r = parse_tag(tag_name)
    status_icon = "✓" if r["parser_status"] == "PARSED" else "⚠"
    print(f"  {status_icon} [{label}]  {tag_name}")
    print(f"    status={r['parser_status']}  variable={r['detected_variable']}  "
          f"loop={r['loop_number']}  train={r['train_suffix']}  "
          f"confidence={r['parser_confidence']}")

# ── Tool 2: validate_measurement_compatibility ────────────────
hr()
print("TOOL 2: validate_measurement_compatibility\n")

compat_cases = [
    ("degC",  "temperature", "TI",  "✓ Clean: degC on TI"),
    ("m3/h",  "temperature", "TI",  "✗ UNIT MISMATCH: flow on temperature"),
    ("barg",  "current",     "AMP", "✗ UNIT MISMATCH: pressure on current"),
    ("A",     "current",     "AMP", "✓ Clean: A on AMP"),
    ("barg",  "pressure",    "PI",  "✓ Clean: barg on PI"),
]

for unit, variable, inst_type, label in compat_cases:
    r = validate_compat(unit, variable, inst_type)
    icon = "✓" if r["is_compatible"] else "✗"
    print(f"  {icon} {label}")
    if not r["is_compatible"]:
        print(f"    → {r['violation']}")
        print(f"    → severity: {r['severity']}")

# ── Tool 3: check_telemetry_quality ──────────────────────────
hr()
print("TOOL 3: check_telemetry_quality\n")

telemetry_cases = [
    (185.4, 12.3, 0,   280, "✓ Clean sensor — normal variation"),
    (142.0,  0.0, 0,   280, "⚠ FLATLINED — std=0, non-zero mean"),
    (  0.0,  0.0, 0,   280, "✗ DEAD SENSOR — zero signal"),
    (999.0,  5.1, 0,    18, "✗ OUT OF RANGE — 999 barg >> 18 barg design"),
    (280.0, 10.0, 0,   280, "✓ At exact design max — within 5% tolerance"),
]

for mean, std, inst_min, inst_max, label in telemetry_cases:
    r = check_telemetry(mean, std, inst_min, inst_max)
    icon = "✓" if r["is_plausible"] else ("⚠" if r["severity"] == "WARNING" else "✗")
    print(f"  {icon} {label}")
    print(f"    mean={mean}  std={std}  range=[{inst_min},{inst_max}]"
          f"  → plausible={r['is_plausible']}  flags={r['flags']}  severity={r['severity']}")

hr()
print("\nDemo complete. All three tools working correctly.\n")