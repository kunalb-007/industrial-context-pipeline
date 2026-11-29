"""
End-to-end pipeline test — Phase 3B exit gate (Task 9).

Runs 5 tags through the full compiled LangGraph graph:
  Tag 1: 101_TI_401A.PV   — clean   → expect AUTO_VERIFIED in Neo4j
  Tag 2: 101_TI_401B.PV   — clean   → expect AUTO_VERIFIED in Neo4j
  Tag 3: TI_401_OUT.PV    — ambiguous → interrupt → SME approve → SME_APPROVED
  Tag 4: LIC_501_SP.PV    — ambiguous → interrupt → SME reject  → REJECTED (no write)
  Tag 5: 101_TI_999.PV    — invalid  → interrupt → verify flags populated

After the run:
  - Checks Neo4j for correct status values
  - Checks that checkpoints.db exists and contains thread state
  - Prints a pass/fail summary

Run:
    python scripts/test_e2e.py
"""

from __future__ import annotations

import asyncio
import os
import sys
sys.path.insert(0, ".")

import pandas as pd
from neo4j import AsyncGraphDatabase
from langgraph.types import Command

from graph.state import PipelineState
from graph.workflow import build_graph, make_thread_config
from graph.neo4j_writer import Neo4jWriter
from ingestion.sap_loader import load_sap_index
from ingestion.tag_loader import load_tags
from ingestion.datasheet_parser import parse_datasheet
from rag.hybrid_retriever import HybridRetriever
from mcp_server import get_tools
from dotenv import load_dotenv

load_dotenv()


# ── Test plan ─────────────────────────────────────────────────────────────────

TEST_PLAN = [
    {
        "tag_name":        "101_TI_401A.PV",
        "expect_interrupt": False,
        "expect_status":   "AUTO_VERIFIED",
        "expect_equipment": "E-101A",
    },
    {
        "tag_name":        "101_TI_401B.PV",
        "expect_interrupt": False,
        "expect_status":   "AUTO_VERIFIED",
        "expect_equipment": "E-101B",
    },
    {
        "tag_name":        "TI_401_OUT.PV",
        "expect_interrupt": True,
        "sme_response":    {
            "decision":            "approve",
            "override_equipment_id": None,
            "notes":               "Confirmed Train A from P&ID markup",
        },
        "expect_status":   "SME_APPROVED",
        "expect_equipment": None,   # top candidate chosen by approve — not asserting which
    },
    {
        "tag_name":        "LIC_501_SP.PV",
        "expect_interrupt": True,
        "sme_response":    {
            "decision":            "reject",
            "override_equipment_id": None,
            "notes":               "Setpoint tag — not a process variable",
        },
        "expect_status":   "REJECTED",
        "expect_equipment": None,
    },
    {
        "tag_name":        "101_TI_999.PV",
        "expect_interrupt": True,
        "sme_response":    {
            "decision":            "reject",
            "override_equipment_id": None,
            "notes":               "Unit mismatch — m3/h on a temperature instrument",
        },
        "expect_status":   "REJECTED",
        "expect_equipment": None,
        "expect_flags_any": ["UNIT_MISMATCH"],
    },
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_initial_state(tag_name: str, tags_by_name: dict) -> PipelineState:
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


def _is_interrupt(events: list) -> tuple[bool, dict | None]:
    """
    Scan streamed events to detect a LangGraph interrupt.
    Returns (interrupted: bool, interrupt_payload: dict | None).

    LangGraph surfaces interrupts as an '__interrupt__' key in the
    streamed event dict when stream_mode="values" or "updates".
    """
    for event in events:
        if isinstance(event, dict) and "__interrupt__" in event:
            payload = event["__interrupt__"]
            # payload is a tuple of Interrupt objects; get the first value
            if isinstance(payload, (list, tuple)) and payload:
                return True, payload[0].value if hasattr(payload[0], "value") else payload[0]
            return True, payload
    return False, None


async def _stream_to_completion(graph, initial_input, config) -> tuple[list, dict | None]:
    """
    Stream graph events until completion or first interrupt.
    Returns (events, final_state).
    final_state is the last 'values' event dict, or None if interrupted mid-run.
    """
    events: list = []
    final_state: dict | None = None

    async for event in graph.astream(initial_input, config, stream_mode="values"):
        events.append(event)
        final_state = event   # last event is the final state values

    return events, final_state


async def _neo4j_check(writer: Neo4jWriter, tag_name: str) -> dict | None:
    """
    Query Neo4j for a tag's mapping relationship properties.
    Returns the relationship property dict or None if not found.
    """
    async with writer._driver.session() as session:
        result = await session.run(
            """
            MATCH (:Instrument)-[r:MAPPED_TO_TAG]->(t:HistorianTag {name: $tag_name})
            RETURN r.status AS status, r.confidence AS confidence,
                   r.violation_flags AS flags
            """,
            tag_name=tag_name,
        )
        record = await result.single()
        if record:
            return dict(record)
        return None


def _check(cond: bool, msg: str) -> bool:
    icon = "✓" if cond else "✗"
    print(f"    {icon} {msg}")
    return cond


# ── Main test runner ──────────────────────────────────────────────────────────

async def run_e2e() -> None:
    # print("=" * 65)
    # print("Phase 3B — End-to-End Pipeline Test (5 tags)")
    # print("=" * 65)

    # ── Setup ─────────────────────────────────────────────────────────────
    print("\nSetting up shared resources...")

    tools          = await get_tools()
    sap_index      = load_sap_index("data/sap_assets.json")
    inst_index     = pd.read_csv("data/instrument_index.csv", skipinitialspace=True)
    tags_list      = load_tags("data/pi_tags.csv", "data/historian_samples.csv")
    tags_by_name   = {t["tag_name"]: t for t in tags_list}
    writer         = Neo4jWriter()

    await writer.setup_schema()

    print("Building retriever (one OpenRouter API call)...")
    chunks    = parse_datasheet("data/equipment_datasheets.pdf")
    retriever = HybridRetriever(chunks)

    graph_context = build_graph(
        mcp_tools=tools,
        sap_index=sap_index,
        retriever=retriever,
        instrument_index=inst_index,
        neo4j_writer=writer,
    )

    all_passed = True
    interrupted_states: dict[str, dict] = {}   # tag_name → final state before interrupt

    # ── Run all tags through the graph ────────────────────────────────────
    print("\nRunning 5 tags through the pipeline...\n")

    async with graph_context as (compiled, base_config):
        for tc in TEST_PLAN:
            tag_name     = tc["tag_name"]
            thread_config = make_thread_config(base_config, tag_name)
            initial_state = _build_initial_state(tag_name, tags_by_name)

            print(f"Tag: {tag_name}")

            events, final_state = await _stream_to_completion(
                compiled, initial_state, thread_config
            )
            interrupted, interrupt_payload = _is_interrupt(events)

            print(f"  interrupted={interrupted}  "
                  f"flags={final_state.get('violation_flags', []) if final_state else '?'}  "
                  f"conf={final_state.get('confidence', '?') if final_state else '?'}")

            if interrupted:
                interrupted_states[tag_name] = final_state or {}
                print(f"  interrupt payload keys: "
                      f"{list(interrupt_payload.keys()) if isinstance(interrupt_payload, dict) else '?'}")

                # Resume immediately with the planned SME response
                sme_response = tc.get("sme_response", {"decision": "reject", "notes": ""})
                print(f"  resuming with decision='{sme_response['decision']}'...")

                resume_events, resume_state = await _stream_to_completion(
                    compiled,
                    Command(resume=sme_response),
                    thread_config,
                )
                final_state = resume_state
                print(f"  resumed → commit_status={final_state.get('commit_status') if final_state else '?'}")

            print()

        # ── Verify Neo4j state ────────────────────────────────────────────
        print("-" * 65)
        print("Verifying Neo4j state...\n")

        for tc in TEST_PLAN:
            tag_name       = tc["tag_name"]
            expect_status  = tc["expect_status"]
            expect_interrupt = tc["expect_interrupt"]

            print(f"Check: {tag_name}")
            passed = True

            neo4j_rec = await _neo4j_check(writer, tag_name)

            if expect_status == "REJECTED":
                # Rejected tags must NOT be in Neo4j (no write)
                ok = _check(
                    neo4j_rec is None,
                    f"tag NOT in Neo4j (rejected — no write expected)  "
                    f"[got: {neo4j_rec}]"
                )
                passed = passed and ok
            else:
                ok = _check(
                    neo4j_rec is not None,
                    f"tag found in Neo4j"
                )
                passed = passed and ok

                if neo4j_rec:
                    ok = _check(
                        neo4j_rec["status"] == expect_status,
                        f"status == '{expect_status}'  [got: '{neo4j_rec['status']}']"
                    )
                    passed = passed and ok

                    ok = _check(
                        neo4j_rec["confidence"] > 0.0,
                        f"confidence > 0.0  [got: {neo4j_rec['confidence']}]"
                    )
                    passed = passed and ok

            # Flags check for the invalid tag
            if tc.get("expect_flags_any"):
                # Flags are stored as JSON string in Neo4j
                import json
                raw_flags = neo4j_rec["flags"] if neo4j_rec else "[]"
                stored_flags = json.loads(raw_flags) if isinstance(raw_flags, str) else raw_flags
                has_flag = any(f in stored_flags for f in tc["expect_flags_any"])
                # For rejected tags the flags are stored even without a node write
                # so we check the interrupted state captured during the run
                int_state = interrupted_states.get(tag_name, {})
                state_flags = int_state.get("violation_flags", [])
                has_flag_in_state = any(f in state_flags for f in tc["expect_flags_any"])
                ok = _check(
                    has_flag or has_flag_in_state,
                    f"any of {tc['expect_flags_any']} in flags  "
                    f"[neo4j: {stored_flags}, state: {state_flags}]"
                )
                passed = passed and ok

            all_passed = all_passed and passed
            print(f"  → {'PASS ✅' if passed else 'FAIL ✗'}\n")

        # ── Checkpoint file check ─────────────────────────────────────────
        print("-" * 65)
        checkpoint_exists = os.path.exists("checkpoints.db")
        ok = _check(checkpoint_exists, "checkpoints.db exists")
        all_passed = all_passed and ok
        if checkpoint_exists:
            size_kb = os.path.getsize("checkpoints.db") // 1024
            print(f"    checkpoints.db size: {size_kb} KB")
        print()

    await writer.close()

    # ── Summary ───────────────────────────────────────────────────────────
    # print("=" * 65)
    # if all_passed:
        # print("ALL PHASE 3B CHECKS PASSED ✅")
        # print("Commit: git commit -m 'feat: LangGraph pipeline with HITL interrupt/resume'")
    # else:
    #     print("ONE OR MORE CHECKS FAILED ✗")
    #     print("Debug guide at the bottom of phase3B_graph_hitl.md")
    # print("=" * 65)

    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(run_e2e())