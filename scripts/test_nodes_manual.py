"""
Manual node test — Phase 3A exit gate (Task 4).

Calls retrieve_candidates → verify_engineering directly on 3 tags:
  1. 101_TI_401A.PV  — clean, should auto-route  (conf >= 0.85, no flags)
  2. TI_401_OUT.PV   — ambiguous, should SME-route (AMBIGUOUS_TAG_NAME)
  3. 101_TI_999.PV   — invalid, should SME-route  (UNIT_MISMATCH)

Expected results are checked with assert statements.
Any assertion failure means fix the node before Phase 3B.

Run:
    python scripts/test_nodes_manual.py
"""

import asyncio
import sys
sys.path.insert(0, ".")

import pandas as pd

from graph.state import PipelineState
from graph.nodes import retrieve_candidates, verify_engineering, route_decision
from ingestion.sap_loader import load_sap_index
from ingestion.tag_loader import load_tags
from ingestion.datasheet_parser import parse_datasheet
from rag.hybrid_retriever import HybridRetriever
from mcp_server import get_tools


# ── Test cases ────────────────────────────────────────────────────────────────

TEST_CASES = [
    {
        "label":               "CLEAN — 101_TI_401A.PV",
        "tag_name":            "101_TI_401A.PV",
        "expect_route":        "auto_commit",
        "expect_min_conf":     0.85,
        "expect_flags":        [],
        "expect_equipment":    "E-101A",
    },
    {
        "label":               "AMBIGUOUS — TI_401_OUT.PV",
        "tag_name":            "TI_401_OUT.PV",
        "expect_route":        "sme_queue",
        "expect_max_conf":     0.84,
        "expect_flags_any":    ["AMBIGUOUS_TAG_NAME", "UNKNOWN_TAG_PATTERN"],
        "expect_equipment":    None,   # don't assert equipment for ambiguous
    },
    {
        "label":               "INVALID — 101_TI_999.PV (unit mismatch)",
        "tag_name":            "101_TI_999.PV",
        "expect_route":        "sme_queue",
        "expect_max_conf":     0.84,
        "expect_flags_any":    ["UNIT_MISMATCH"],
        "expect_equipment":    None,
    },
]


def _build_state(tag_name: str, tags_by_name: dict) -> PipelineState:
    """Build a PipelineState from the loaded tag dict."""
    t = tags_by_name[tag_name]
    return PipelineState(
        tag_name=t["tag_name"],
        tag_unit=t["unit"],
        equipment_hint=t["equipment_hint"] if t["equipment_hint"] != "UNKNOWN" else "",
        telemetry_mean=t["mean"],
        telemetry_std=t["std"],
        telemetry_min=t["min"],
        telemetry_max=t["max"],
    )


def _check(label: str, cond: bool, msg: str) -> bool:
    icon = "✓" if cond else "✗"
    print(f"    {icon} {msg}")
    return cond


async def run_tests() -> None:
    # ── One-time setup ────────────────────────────────────────────────────
    print("Setting up shared resources...")

    tools          = await get_tools()
    sap_index      = load_sap_index("data/sap_assets.json")
    instrument_index = pd.read_csv("data/instrument_index.csv", skipinitialspace=True)
    tags_list      = load_tags("data/pi_tags.csv", "data/historian_samples.csv")
    tags_by_name   = {t["tag_name"]: t for t in tags_list}

    print("Building retriever (one OpenRouter API call)...")
    chunks    = parse_datasheet("data/equipment_datasheets.pdf")
    retriever = HybridRetriever(chunks)

    # Config dict — same structure as the compiled LangGraph graph will use
    config = {
        "configurable": {
            "mcp_tools":        tools,
            "sap_index":        sap_index,
            "retriever":        retriever,
            "instrument_index": instrument_index,
        }
    }

    # print(f"\n{'='*65}")
    # print("Phase 3A — Manual Node Tests (3 tags)")
    # print(f"{'='*65}\n")

    all_passed = True

    for tc in TEST_CASES:
        tag_name = tc["tag_name"]
        print(f"Tag: {tc['label']}")

        # Build initial state
        state = _build_state(tag_name, tags_by_name)

        # ── Run Node 1 ────────────────────────────────────────────────
        state = await retrieve_candidates(state, config)
        print(f"  Node 1 — retrieve_candidates")
        print(f"    parse_status : {state.parse_result.get('parser_status')}")
        print(f"    candidates   : {[(c.equipment_id, c.match_source) for c in state.top_candidates]}")

        # ── Run Node 2 ────────────────────────────────────────────────
        state = await verify_engineering(state, config)
        print(f"  Node 2 — verify_engineering")
        print(f"    confidence   : {state.confidence:.3f}")
        print(f"    flags        : {state.violation_flags}")
        print(f"    notes        : {state.validation_notes}")

        # ── Route decision ────────────────────────────────────────────
        route = route_decision(state)
        print(f"  route_decision → {route}")

        # ── Assertions ────────────────────────────────────────────────
        print(f"  Checks:")
        passed = True

        # Route check
        ok = _check(tc["label"], route == tc["expect_route"],
                    f"route == '{tc['expect_route']}' (got '{route}')")
        passed = passed and ok

        # Confidence checks
        if "expect_min_conf" in tc:
            ok = _check(tc["label"],
                        state.confidence >= tc["expect_min_conf"],
                        f"confidence >= {tc['expect_min_conf']} (got {state.confidence:.3f})")
            passed = passed and ok

        if "expect_max_conf" in tc:
            ok = _check(tc["label"],
                        state.confidence <= tc["expect_max_conf"],
                        f"confidence <= {tc['expect_max_conf']} (got {state.confidence:.3f})")
            passed = passed and ok

        # Flag checks
        if "expect_flags" in tc:
            ok = _check(tc["label"],
                        state.violation_flags == tc["expect_flags"],
                        f"violation_flags == {tc['expect_flags']} (got {state.violation_flags})")
            passed = passed and ok

        if "expect_flags_any" in tc:
            has_any = any(f in state.violation_flags for f in tc["expect_flags_any"])
            ok = _check(tc["label"], has_any,
                        f"any of {tc['expect_flags_any']} in flags (got {state.violation_flags})")
            passed = passed and ok

        # Equipment ID check (only for clean tag)
        if tc.get("expect_equipment"):
            top_eq = state.top_candidates[0].equipment_id if state.top_candidates else None
            ok = _check(tc["label"],
                        top_eq == tc["expect_equipment"],
                        f"top candidate == '{tc['expect_equipment']}' (got '{top_eq}')")
            passed = passed and ok

        all_passed = all_passed and passed
        status = "PASS ✅" if passed else "FAIL ✗"
        print(f"  → {status}\n")

    # ── Summary ───────────────────────────────────────────────────────
    # print(f"{'='*65}")
    # if all_passed:
    #     print("ALL 3 NODE TESTS PASSED ✅")
    #     print("Phase 3A exit gate cleared. Proceed to Phase 3B.")
    # else:
    #     print("ONE OR MORE TESTS FAILED ✗")
    #     print("Fix nodes before Phase 3B. Common causes:")
    #     print("  - Confidence penalty keys don't prefix-match flag strings")
    #     print("  - Instrument index loop_id type mismatch (int vs str)")
    #     print("  - OpenRouter embedding call failed — check API key + privacy setting")
    #     print("  - MCP tool ainvoke() not wired through mcp_server/__init__.py")
    # print(f"{'='*65}")

    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(run_tests())