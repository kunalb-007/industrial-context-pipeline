"""
scripts/test_neo4j_idempotency.py

Idempotency test for Neo4jWriter.
Writes 5 test mappings, then writes them again, then checks:
  1. Node count did not increase
  2. Relationship count did not increase
  3. updated_at timestamp changed on the second write (SET clause ran)

Run once:   python scripts/test_neo4j_idempotency.py
Run again:  python scripts/test_neo4j_idempotency.py
Both runs must show the same final counts.

The script is safe to run against a populated AuraDB — it uses unique
test-prefixed tag names that won't collide with real pipeline data.
"""

import asyncio
import sys
sys.path.insert(0, ".")

from graph.neo4j_writer import Neo4jWriter


# 5 test mappings covering all 3 status values
TEST_MAPPINGS = [
    {
        "tag_name":       "TEST_TI_401A.PV",
        "equipment_id":   "E-101A",
        "instrument_id":  "TEST_TE-401A",
        "loop_id":        "401",
        "confidence":     0.91,
        "status":         "AUTO_VERIFIED",
        "violation_flags": [],
        "notes":          "No issues — instrument index match",
        "evidence":       "TE-401A | 401 | E-101A | temperature | 0 | 280 | degC",
        "unit":           "degC",
        "variable":       "temperature",
    },
    {
        "tag_name":       "TEST_TI_401B.PV",
        "equipment_id":   "E-101B",
        "instrument_id":  "TEST_TE-401B",
        "loop_id":        "401",
        "confidence":     0.91,
        "status":         "AUTO_VERIFIED",
        "violation_flags": [],
        "notes":          "No issues — instrument index match",
        "evidence":       "TE-401B | 401 | E-101B | temperature | 0 | 280 | degC",
        "unit":           "degC",
        "variable":       "temperature",
    },
    {
        "tag_name":       "TEST_TI_OUT.PV",
        "equipment_id":   "E-101A",
        "instrument_id":  "TEST_TE-OUT",
        "loop_id":        "401",
        "confidence":     0.70,
        "status":         "SME_APPROVED",
        "violation_flags": ["AMBIGUOUS_TAG_NAME"],
        "notes":          "SME confirmed Train A",
        "evidence":       "Engineer confirmed E-101A based on P&ID markup",
        "unit":           "degC",
        "variable":       "temperature",
    },
    {
        "tag_name":       "TEST_PI_BAD.PV",
        "equipment_id":   "P-201A",
        "instrument_id":  "TEST_PI-BAD",
        "loop_id":        "201",
        "confidence":     0.0,
        "status":         "SME_REJECTED",
        "violation_flags": ["OUT_OF_INSTRUMENT_RANGE"],
        "notes":          "Mean 999 barg >> design 18 barg — bad sensor",
        "evidence":       None,
        "unit":           "barg",
        "variable":       "pressure",
    },
    {
        "tag_name":       "TEST_AMP_FEED.PV",
        "equipment_id":   "P-201B",
        "instrument_id":  "TEST_AMP-FEED",
        "loop_id":        "201",
        "confidence":     0.75,
        "status":         "SME_APPROVED",
        "violation_flags": ["UNKNOWN_TAG_PATTERN"],
        "notes":          "SME identified as P-201B current sensor",
        "evidence":       "AMP-201B | 201 | P-201B | current | 0 | 120 | A",
        "unit":           "A",
        "variable":       "current",
    },
]


async def run_test() -> None:
    writer = Neo4jWriter()
    await writer.setup_schema()

    # ── First write ───────────────────────────────────────────────────────
    print("=" * 60)
    print("WRITE 1 — writing 5 test mappings")
    print("=" * 60)

    before_nodes = await writer.count_nodes()
    before_rels  = await writer.count_relationships()
    print(f"Before write 1 — nodes: {before_nodes}  |  MAPPED_TO_TAG: {before_rels}")

    for m in TEST_MAPPINGS:
        await writer.write_mapping(**m)
        print(f"  wrote: {m['tag_name']:25s} → {m['equipment_id']:8s} [{m['status']}]")

    after1_nodes = await writer.count_nodes()
    after1_rels  = await writer.count_relationships()
    print(f"\nAfter write 1  — nodes: {after1_nodes}  |  MAPPED_TO_TAG: {after1_rels}")

    new_nodes = sum(after1_nodes.values()) - sum(before_nodes.values())
    new_rels  = after1_rels - before_rels
    print(f"  Created {new_nodes} new nodes, {new_rels} new relationships")

    # ── Read updated_at before second write ───────────────────────────────
    async with writer._driver.session() as session:
        result = await session.run(
            "MATCH (:Instrument)-[r:MAPPED_TO_TAG]->(:HistorianTag {name: $n}) "
            "RETURN r.updated_at AS ts",
            n="TEST_TI_401A.PV"
        )
        record = await result.single()
        ts_before = record["ts"] if record else None
    print(f"\n  updated_at before write 2: {ts_before}")

    # ── Second write (idempotency check) ─────────────────────────────────
    print("\n" + "=" * 60)
    print("WRITE 2 — same 5 mappings (idempotency check)")
    print("=" * 60)

    # Small sleep so updated_at timestamp visibly changes
    await asyncio.sleep(1)

    for m in TEST_MAPPINGS:
        await writer.write_mapping(**m)

    after2_nodes = await writer.count_nodes()
    after2_rels  = await writer.count_relationships()
    print(f"After write 2  — nodes: {after2_nodes}  |  MAPPED_TO_TAG: {after2_rels}")

    # ── Read updated_at after second write ────────────────────────────────
    async with writer._driver.session() as session:
        result = await session.run(
            "MATCH (:Instrument)-[r:MAPPED_TO_TAG]->(:HistorianTag {name: $n}) "
            "RETURN r.updated_at AS ts",
            n="TEST_TI_401A.PV"
        )
        record = await result.single()
        ts_after = record["ts"] if record else None
    print(f"  updated_at after write 2:  {ts_after}")

    # ── Gate checks ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("GATE CHECKS")
    print("=" * 60)

    total_after1 = sum(after1_nodes.values())
    total_after2 = sum(after2_nodes.values())

    check1 = total_after2 == total_after1
    check2 = after2_rels  == after1_rels
    check3 = ts_after != ts_before if (ts_before and ts_after) else False

    print(f"  CHECK 1 — Node count unchanged:         {'✓ PASS' if check1 else '✗ FAIL'}")
    print(f"    After write 1: {total_after1}  |  After write 2: {total_after2}")

    print(f"  CHECK 2 — Relationship count unchanged: {'✓ PASS' if check2 else '✗ FAIL'}")
    print(f"    After write 1: {after1_rels}  |  After write 2: {after2_rels}")

    print(f"  CHECK 3 — updated_at timestamp changed: {'✓ PASS' if check3 else '✗ FAIL'}")
    print(f"    Before: {ts_before}")
    print(f"    After:  {ts_after}")

    all_pass = check1 and check2 and check3
    print("\n" + "=" * 60)
    if all_pass:
        print("ALL CHECKS PASSED — Neo4j writer is idempotent. ✅")
        print("Proceed to Phase 3.")
    else:
        print("ONE OR MORE CHECKS FAILED ✗")
        print("Debug: check that _MERGE_MAPPING uses MERGE (not CREATE) on all nodes.")
    print("=" * 60)

    await writer.close()


if __name__ == "__main__":
    asyncio.run(run_test())