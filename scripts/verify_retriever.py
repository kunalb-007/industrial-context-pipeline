"""
scripts/verify_retriever.py

10 manual retrieval tests against equipment_datasheets.pdf.
Gate: at least 8/10 must return the correct chunk as top-1.

Run:
    python scripts/verify_retriever.py

Each test defines:
  - query:    the retrieval query string
  - must_contain: substring(s) that the top-1 chunk text must include
  - top_n_check:  if set, check top-N instead of just top-1 (for ambiguous cases)
  - description:  what this test is verifying
"""

import sys
sys.path.insert(0, ".")   # run from project root

from ingestion.datasheet_parser import parse_datasheet
from rag.hybrid_retriever import HybridRetriever


# ── Test definitions ──────────────────────────────────────────────────────────
# must_contain: ALL strings must appear in the top-1 (or top-N) result text
# top_n_check:  if > 1, checks whether correct result appears anywhere in top-N

TESTS = [
    {
        "id": 1,
        "description": "Exact equipment ID: E-101A temperature loop 401",
        "query":        "E-101A 401 temperature instrument loop",
        "must_contain": ["E-101A"],
        "top_n_check":  1,
    },
    {
        "id": 2,
        "description": "Exact equipment ID: E-101B temperature loop 401",
        "query":        "E-101B 401 temperature instrument loop",
        "must_contain": ["E-101B"],
        "top_n_check":  1,
    },
    {
        "id": 3,
        "description": "Pressure instrument on P-201A",
        "query":        "P-201A 201 pressure instrument loop barg",
        "must_contain": ["P-201A", "pressure"],
        "top_n_check":  1,
    },
    {
        "id": 4,
        "description": "Level instrument on V-401",
        "query":        "V-401 501 level instrument loop",
        "must_contain": ["V-401"],
        "top_n_check":  1,
    },
    {
        "id": 5,
        "description": "Flow instrument FI-301 on FCV-301",
        "query":        "FCV-301 301 flow instrument loop m3/h",
        "must_contain": ["FCV-301"],
        "top_n_check":  1,
    },
    {
        "id": 6,
        "description": "Current (AMP) instrument on P-201A train A",
        "query":        "P-201A AMP-201A 201 current instrument ampere",
        "must_contain": ["P-201A", "current"],
        "top_n_check":  1,
    },
    {
        "id": 7,
        "description": "Safety valve PSV-401 on V-401",
        "query":        "PSV-401 pressure safety valve surge drum",
        "must_contain": ["PSV-401"],
        "top_n_check":  1,
    },
    {
        "id": 8,
        "description": "Level control valve LV-501",
        "query":        "LV-501 level control valve surge drum outlet",
        "must_contain": ["LV-501"],
        "top_n_check":  1,
    },
    {
        "id": 9,
        "description": "Ambiguous: loop 401 temperature no A/B — both trains in top-3",
        "query":        "401 temperature instrument loop",
        "must_contain": ["E-101"],   # either E-101A or E-101B acceptable in top-1
        "top_n_check":  3,           # check that BOTH appear in top-3
        "both_trains":  True,        # special flag: verify A and B both appear
    },
    {
        "id": 10,
        "description": "P-201B current instrument train B",
        "query":        "P-201B AMP-201B 201 current train B",
        "must_contain": ["P-201B"],
        "top_n_check":  1,
    },
]


def run_tests(retriever: HybridRetriever) -> int:
    """Run all tests, print results, return pass count."""
    passed = 0

    print(f"\n{'='*70}")
    print("Retriever Verification — 10 Manual Tests")
    print(f"{'='*70}\n")

    for t in TESTS:
        n      = t["top_n_check"]
        query  = t["query"]
        results = retriever.retrieve(query, k=max(n, 3))

        top_texts = [r["chunk"]["text"] for r in results[:n]]
        combined  = " ".join(top_texts)

        # Basic must_contain check
        contains_all = all(s in combined for s in t["must_contain"])

        # Special check: both E-101A and E-101B in top-3 for ambiguous query
        if t.get("both_trains"):
            top3_text = " ".join(r["chunk"]["text"] for r in results[:3])
            ok = "E-101A" in top3_text and "E-101B" in top3_text
        else:
            ok = contains_all

        status = "✓ PASS" if ok else "✗ FAIL"
        if ok:
            passed += 1

        print(f"Test {t['id']:02d}: {status}")
        print(f"  Desc:  {t['description']}")
        print(f"  Query: {query}")
        if results:
            top = results[0]
            print(f"  Top-1: [{top['rrf_score']:.5f}] {top['chunk']['text'][:80]}")
        if not ok:
            print(f"  NEED:  {t['must_contain']} in top-{n}")
            print(f"  GOT:   {[r['chunk']['text'][:60] for r in results[:n]]}")
        print()

    print(f"{'='*70}")
    print(f"Result: {passed}/10 passed  (gate: 8/10)")
    print(f"{'='*70}\n")
    return passed


if __name__ == "__main__":
    print("Parsing PDF...")
    chunks = parse_datasheet("data/equipment_datasheets.pdf")
    print(f"Parsed {len(chunks)} chunks\n")

    print("Building retriever (one OpenRouter API call)...")
    retriever = HybridRetriever(chunks)

    passed = run_tests(retriever)

    if passed < 8:
        print("GATE FAILED — do not proceed to Phase 2B.")
        print("Debug checklist:")
        print("  1. Inspect chunks: python ingestion/datasheet_parser.py")
        print("     → Are all 8 equipment IDs present as individual chunks?")
        print("     → Are pages 1, 2, and 3 all represented?")
        print("  2. If chunks look wrong, the PDF table format isn't producing")
        print("     pipe rows. See the Fallback Parser section in phase2A_rag_retriever.md")
        print("  3. If chunks look right but retrieval fails, check that")
        print("     equipment IDs appear verbatim in chunk text (not inside words).")
        sys.exit(1)
    else:
        print("Gate passed. Proceed to Phase 2B.")