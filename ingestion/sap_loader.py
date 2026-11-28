"""
ingestion/sap_loader.py

Loads sap_assets.json into a dict keyed by equipment_id for O(1) lookup.
Also provides a fuzzy description matcher (difflib, no LLM) used as a
fallback in Node 1 when neither the instrument index nor RAG produces
a confident candidate.

Usage:
    from ingestion.sap_loader import load_sap_index, fuzzy_match_equipment

    sap_index = load_sap_index("data/sap_assets.json")
    # sap_index["E-101A"] → {floc, description, equipment_class, ...}

    candidates = fuzzy_match_equipment(sap_index, "crude preheat train A", n=2)
    # → [("E-101A", 0.72), ("E-101B", 0.65)]
"""

import json
import difflib
from pathlib import Path


def load_sap_index(json_path: str = "data/sap_assets.json") -> dict[str, dict]:
    """
    Load SAP assets JSON and return a dict keyed by equipment_id.

    Returns:
        {
            "E-101A": {
                "floc": "CDU-1-PH-001",
                "equipment_id": "E-101A",
                "description": "Shell & Tube Heat Exch - Crude Preheat Train A",
                "equipment_class": "HEAT_EXCHANGER",
                "criticality": "A",
                "design_temp_c": 280,
                "design_pressure_barg": 25.0,
                "operating_fluid": "crude_oil"
            },
            ...
        }

    Raises:
        FileNotFoundError: if json_path does not exist
        KeyError: if any record is missing the equipment_id field
    """
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"SAP assets file not found: {json_path}")

    with open(path, "r") as f:
        records: list[dict] = json.load(f)

    index: dict[str, dict] = {}
    for rec in records:
        eq_id = rec["equipment_id"]   # raises KeyError if missing — intentional
        index[eq_id] = rec

    return index


def fuzzy_match_equipment(
        sap_index: dict[str, dict],
        query: str,
        n: int = 2,
        cutoff: float = 0.3,
) -> list[tuple[str, float]]:
    """
    Find equipment IDs whose description best matches the query string.
    Uses difflib.SequenceMatcher — no LLM, no network.

    Args:
        sap_index: Output of load_sap_index().
        query:     Partial description to match against (e.g. "crude preheat A").
        n:         Maximum number of candidates to return.
        cutoff:    Minimum similarity ratio to include a candidate (0.0–1.0).
                   0.3 is intentionally low — this is a last-resort fallback.

    Returns:
        List of (equipment_id, similarity_ratio) tuples, sorted by ratio desc.
        Empty list if nothing meets the cutoff.
    """
    query_lower = query.lower()
    scored: list[tuple[str, float]] = []

    for eq_id, rec in sap_index.items():
        description = rec.get("description", "").lower()
        # Also match against equipment_id itself (e.g. query "E-101" matches "E-101A")
        id_match = difflib.SequenceMatcher(None, query_lower, eq_id.lower()).ratio()
        desc_match = difflib.SequenceMatcher(None, query_lower, description).ratio()
        ratio = max(id_match, desc_match)
        if ratio >= cutoff:
            scored.append((eq_id, round(ratio, 4)))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:n]


def get_all_equipment_ids(sap_index: dict[str, dict]) -> list[str]:
    """Return sorted list of all equipment IDs — used by the SME reassign dropdown."""
    return sorted(sap_index.keys())


if __name__ == "__main__":
    idx = load_sap_index()
    print(f"Loaded {len(idx)} SAP equipment records:")
    for eq_id, rec in idx.items():
        crit = rec.get("criticality") or "N/A"
        print(f"  {eq_id:10s}  {rec['equipment_class']:20s}  criticality={crit}  "
              f"desc='{rec['description'][:45]}'")

    print("\nFuzzy match test: 'crude preheat train A'")
    for eq_id, score in fuzzy_match_equipment(idx, "crude preheat train A"):
        print(f"  {eq_id}  score={score}")

    print("\nFuzzy match test: 'centrifugal pump standby'")
    for eq_id, score in fuzzy_match_equipment(idx, "centrifugal pump standby"):
        print(f"  {eq_id}  score={score}")