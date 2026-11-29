"""
eval/run_evaluation.py

Evaluates the Industrial Context Pipeline against labeled ground truth.
Runs all 25 tags programmatically through the compiled graph (no Streamlit UI).

Metrics (Section 10.2 of architecture document):
  1. Auto-mapping precision     — correct auto-approved / total auto-approved
  2. Exception detection recall — flagged (invalid+ambiguous) / total that should be flagged
  3. Top-2 candidate recall     — tags where correct equipment in top-2 / clean tags
  4. False auto-approval count  — incorrect mappings that bypassed SME review (must be 0)

Run:
    python eval/run_evaluation.py

Exit code 0 if false_auto_approvals == 0, else 1.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, ".")

from graph.neo4j_writer import Neo4jWriter
from graph.state import PipelineState
from graph.workflow import build_graph, make_thread_config
from ingestion.datasheet_parser import parse_datasheet
from ingestion.sap_loader import load_sap_index
from ingestion.tag_loader import load_tags
from mcp_server import get_tools
from rag.hybrid_retriever import HybridRetriever

GROUND_TRUTH_PATH = Path("eval/ground_truth.json")
CHECKPOINT_DB     = "eval_checkpoints.db"   # separate from app checkpoints


# ── Pipeline runner ───────────────────────────────────────────────────────────

async def run_all_tags() -> list[dict]:
    """
    Run all 25 tags through the compiled graph and collect results.
    Returns a list of result dicts, one per tag.
    """
    tools = await get_tools()
    sap_index = load_sap_index("data/sap_assets.json")
    inst_index = pd.read_csv("data/instrument_index.csv", skipinitialspace=True)
    tags = load_tags("data/pi_tags.csv", "data/historian_samples.csv")
    writer = Neo4jWriter()

    print("Building retriever...")
    chunks = parse_datasheet("data/equipment_datasheets.pdf")
    retriever = HybridRetriever(chunks)

    results: list[dict] = []

    try:
        async with build_graph(
                mcp_tools=tools,
                sap_index=sap_index,
                retriever=retriever,
                instrument_index=inst_index,
                neo4j_writer=writer,
                checkpoint_db=CHECKPOINT_DB,
        ) as (compiled, base_config):

            for tag in tags:
                tag_name = tag["tag_name"]
                thread_config = make_thread_config(
                    base_config, f"eval_{tag_name}"
                )

                initial_state = PipelineState(
                    tag_name=tag_name,
                    tag_unit=tag["unit"],
                    equipment_hint=(
                        tag["equipment_hint"]
                        if tag["equipment_hint"] != "UNKNOWN"
                        else ""
                    ),
                    telemetry_mean=tag["mean"],
                    telemetry_std=tag["std"],
                    telemetry_min=tag["min"],
                    telemetry_max=tag["max"],
                )

                events: list = []

                async for event in compiled.astream(
                        initial_state,
                        thread_config,
                        stream_mode="values",
                ):
                    events.append(event)

                # Detect interrupt
                interrupted = False
                interrupt_payload = None
                final_state_dict = None

                for event in events:
                    if isinstance(event, dict) and "__interrupt__" in event:
                        interrupted = True
                        raw = event["__interrupt__"]

                        if isinstance(raw, (list, tuple)) and raw:
                            interrupt_payload = (
                                raw[0].value
                                if hasattr(raw[0], "value")
                                else raw[0]
                            )
                        else:
                            interrupt_payload = raw

                    elif isinstance(event, dict):
                        final_state_dict = event

                # Collect result
                result: dict = {
                    "tag_name": tag_name,
                    "interrupted": interrupted,
                    "route": "sme" if interrupted else "auto",
                    "flags": [],
                    "top_candidates": [],
                    "auto_equipment_id": None,
                    "confidence": 0.0,
                }

                if interrupted and interrupt_payload:
                    result["flags"] = interrupt_payload.get(
                        "violation_flags", []
                    )
                    result["top_candidates"] = interrupt_payload.get(
                        "top_candidates", []
                    )
                    result["confidence"] = interrupt_payload.get(
                        "confidence", 0.0
                    )

                elif final_state_dict:
                    result["flags"] = final_state_dict.get(
                        "violation_flags", []
                    )
                    result["confidence"] = final_state_dict.get(
                        "confidence", 0.0
                    )

                    # Extract auto-committed equipment ID
                    candidates = final_state_dict.get("top_candidates", [])

                    if candidates:
                        first = candidates[0]
                        result["auto_equipment_id"] = (
                            first.get("equipment_id")
                            if isinstance(first, dict)
                            else getattr(first, "equipment_id", None)
                        )

                    result["top_candidates"] = candidates

                results.append(result)

                status = (
                    "INTERRUPTED"
                    if interrupted
                    else f"AUTO conf={result['confidence']:.2f}"
                )

                print(
                    f"  {tag_name:<28} {status}  "
                    f"flags={result['flags']}"
                )

    finally:
        await writer.close()

    return results


# ── Metrics computation ───────────────────────────────────────────────────────

def compute_metrics(results: list[dict], ground_truth: list[dict]) -> dict:
    """Compute the four evaluation metrics against ground truth."""
    gt_by_name = {g["tag_name"]: g for g in ground_truth}

    auto_correct   = 0   # auto-approved AND correct equipment
    auto_total     = 0   # total auto-approved
    false_approvals = 0  # auto-approved AND wrong equipment

    exception_should_flag = 0   # tags that expected_route == "sme"
    exception_flagged     = 0   # of those, actually routed to sme

    top2_eligible = 0   # clean tags (expected_route == "auto")
    top2_hit      = 0   # correct equipment in top-2 candidates

    per_tag: list[dict] = []

    for result in results:
        tag_name = result["tag_name"]
        gt = gt_by_name.get(tag_name)
        if not gt:
            continue

        expected_route   = gt["expected_route"]    # "auto" | "sme"
        expected_equipment = gt.get("expected_equipment")  # str | None

        actual_route   = result["route"]
        actual_eq      = result["auto_equipment_id"]
        candidates     = result["top_candidates"]

        # ── Exception detection recall ────────────────────────────────────
        if expected_route == "sme":
            exception_should_flag += 1
            if actual_route == "sme":
                exception_flagged += 1

        # ── Auto-mapping precision + false approval ───────────────────────
        if actual_route == "auto":
            auto_total += 1
            if expected_equipment and actual_eq == expected_equipment:
                auto_correct += 1
            elif expected_route == "sme":
                # Tag should have gone to SME but was auto-committed → false approval
                false_approvals += 1

        # ── Top-2 candidate recall (clean tags only) ─────────────────────
        if expected_route == "auto" and expected_equipment:
            top2_eligible += 1
            cand_ids = []
            for c in candidates[:2]:
                cid = c.get("equipment_id") if isinstance(c, dict) else getattr(c, "equipment_id", None)
                if cid:
                    cand_ids.append(cid)
            if expected_equipment in cand_ids:
                top2_hit += 1

        # ── Per-tag record ────────────────────────────────────────────────
        route_ok = (actual_route == expected_route)
        eq_ok    = (actual_eq == expected_equipment) if expected_route == "auto" else None
        per_tag.append({
            "tag_name":          tag_name,
            "expected_route":    expected_route,
            "actual_route":      actual_route,
            "route_ok":          route_ok,
            "expected_equipment": expected_equipment,
            "actual_equipment":  actual_eq,
            "eq_ok":             eq_ok,
            "false_approval":    (actual_route == "auto" and expected_route == "sme"),
            "confidence":        result["confidence"],
            "flags":             result["flags"],
        })

    auto_precision      = (auto_correct / auto_total * 100) if auto_total else 0.0
    exception_recall    = (exception_flagged / exception_should_flag * 100) if exception_should_flag else 0.0
    top2_recall         = (top2_hit / top2_eligible * 100) if top2_eligible else 0.0

    return {
        "auto_total":           auto_total,
        "auto_correct":         auto_correct,
        "auto_precision":       auto_precision,
        "exception_should_flag": exception_should_flag,
        "exception_flagged":    exception_flagged,
        "exception_recall":     exception_recall,
        "top2_eligible":        top2_eligible,
        "top2_hit":             top2_hit,
        "top2_recall":          top2_recall,
        "false_approvals":      false_approvals,
        "per_tag":              per_tag,
    }


# ── Report printer ────────────────────────────────────────────────────────────

def print_report(metrics: dict, total_tags: int) -> None:
    """Print the formatted evaluation report to stdout."""
    m = metrics
    sme_total = total_tags - m["auto_total"]

    print()
    print("=" * 60)
    print("  Industrial Context Pipeline — Evaluation Report")
    print("=" * 60)
    print(f"  Total tags processed : {total_tags}")
    print(f"  Auto-verified        : {m['auto_total']} ({m['auto_total']/total_tags*100:.0f}%)")
    print(f"  Routed to SME        : {sme_total} ({sme_total/total_tags*100:.0f}%)")
    print()
    print(f"  Auto-Mapping Precision   : {m['auto_correct']}/{m['auto_total']} "
          f"= {m['auto_precision']:.1f}%")
    print(f"  Exception Detection Recall: {m['exception_flagged']}/{m['exception_should_flag']} "
          f"= {m['exception_recall']:.1f}%")
    print(f"  Top-2 Candidate Recall   : {m['top2_hit']}/{m['top2_eligible']} "
          f"= {m['top2_recall']:.1f}%")
    print(f"  False Auto-Approvals     : {m['false_approvals']}")
    print()

    if m["false_approvals"] == 0:
        print("  PASS: Zero incorrect auto-approvals. ✅")
    else:
        print("  FAIL: Incorrect auto-approvals detected. ✗")
        print("  Debug Phase 1 (MCP tools) or Phase 3 (confidence scoring).")
        print("  Do NOT adjust ground_truth.json to make this pass.")

    print("=" * 60)

    # Per-tag detail for failures only
    failures = [t for t in m["per_tag"] if not t["route_ok"] or t["false_approval"]]
    if failures:
        print()
        print("  Failures:")
        for t in failures:
            print(f"    {t['tag_name']:<28} "
                  f"expected={t['expected_route']} got={t['actual_route']} "
                  f"eq={t['actual_equipment']} conf={t['confidence']:.2f} "
                  f"flags={t['flags']}")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    if not GROUND_TRUTH_PATH.exists():
        print(f"ERROR: {GROUND_TRUTH_PATH} not found.")
        print("Write eval/ground_truth.json (Phase 1A Task 6) before running evaluation.")
        sys.exit(1)

    ground_truth = json.loads(GROUND_TRUTH_PATH.read_text())
    print(f"Loaded {len(ground_truth)} ground truth labels.")
    print("Running all tags through the pipeline...\n")

    results = asyncio.run(run_all_tags())
    metrics = compute_metrics(results, ground_truth)
    print_report(metrics, total_tags=len(results))

    sys.exit(0 if metrics["false_approvals"] == 0 else 1)


if __name__ == "__main__":
    main()