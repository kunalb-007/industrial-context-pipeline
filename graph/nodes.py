"""
The four LangGraph node functions for the Industrial Context Pipeline.

Phase 3A contains:
  - retrieve_candidates  (Node 1)
  - verify_engineering   (Node 2)

Phase 3B will add:
  - sme_review_queue     (Node 3b)
  - commit_to_neo4j      (Nodes 3a + 4, same function)

Design rules:
  - Nodes receive (state: PipelineState, config: RunnableConfig) and return PipelineState.
  - All expensive objects (tools, retriever, sap_index, instrument_index,
    neo4j_writer) arrive via config["configurable"] — never as globals.
    This keeps nodes independently testable by injecting mock objects.
  - No node writes to Neo4j except commit_to_neo4j.
  - No node calls an LLM for validation logic. All decisions are deterministic
    or score-based from MCP tool outputs.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from langchain_core.runnables import RunnableConfig

from graph.state import PipelineState, Candidate


# ── Helpers ───────────────────────────────────────────────────────────────────

# Regex to extract equipment IDs from RAG chunk text.
# Matches patterns like E-101A, P-201B, FCV-301, V-401, PSV-401, LV-501.
_EQ_ID_RE = re.compile(r"\b([A-Z]+-?\d+[AB]?)\b")

_BLOCKER_FLAG_PREFIXES = {"UNIT_MISMATCH", "DEAD_SENSOR", "OUT_OF_INSTRUMENT_RANGE"}

# Confidence base scores by match source
_BASE_CONFIDENCE = {
    "instrument_index": 0.90,
    "rag":              0.70,
    "sap_fuzzy":        0.50,
}

# Confidence penalties per flag type
_FLAG_PENALTIES = {
    "UNIT_MISMATCH":           0.50,   # blocker
    "DEAD_SENSOR":             0.50,   # blocker
    "OUT_OF_INSTRUMENT_RANGE": 0.30,   # hard warning
    "FLATLINED":               0.20,   # soft warning
    "AMBIGUOUS_TAG_NAME":      0.20,   # soft warning
    "UNKNOWN_TAG_PATTERN":     0.20,   # soft warning
}


def _extract_equipment_ids(text: str, sap_index: dict) -> list[str]:
    """
    Pull equipment IDs from a RAG chunk text that also exist in the SAP index.
    Returns deduplicated list preserving first-occurrence order.
    """
    found = []
    seen  = set()
    for m in _EQ_ID_RE.finditer(text):
        eq_id = m.group(1)
        if eq_id in sap_index and eq_id not in seen:
            found.append(eq_id)
            seen.add(eq_id)
    return found


def _lookup_instrument_index(
        instrument_index: pd.DataFrame,
        loop_number: str | None,
        train_suffix: str | None,
        variable: str | None = None,
) -> pd.DataFrame:
    """
    Filter the instrument index by loop_id, optionally by train suffix,
    and optionally by variable.

    Priority:
      1. loop + train + variable  (most specific)
      2. loop + train             (fallback when variable yields no rows)
      3. loop only                (fallback when no train suffix)

    Variable filtering prevents wrong-variable instruments on shared loops
    from crowding out the correct instrument before the candidate cap.
    Example: loop 401 has TE-401A/B (temperature) AND STATE-401 (state).
    Without variable filtering, a state tag would get temperature candidates.
    """
    if not loop_number:
        return pd.DataFrame()

    mask_loop = instrument_index["loop_id"].astype(str) == str(loop_number)
    matches = instrument_index[mask_loop]

    if train_suffix and not matches.empty:
        train_filtered = matches[matches["equipment_id"].str.endswith(train_suffix)]
        # Only apply train filter if it produces results
        if not train_filtered.empty:
            matches = train_filtered

    if variable and not matches.empty:
        var_filtered = matches[matches["variable"] == variable]
        # Only apply variable filter if it produces results (fallback preserves
        # position/state tags whose loop has no matching variable row)
        if not var_filtered.empty:
            matches = var_filtered

    return matches


def _get_instrument_limits(
        instrument_index: pd.DataFrame,
        loop_number: str | None,
        equipment_id: str | None,
        variable: str | None = None,
) -> tuple[float, float]:
    if not loop_number or not equipment_id:
        return 0.0, 999.0

    mask = (
            (instrument_index["loop_id"].astype(str) == str(loop_number)) &
            (instrument_index["equipment_id"] == equipment_id)
    )
    # Narrow by variable first; fall back to loop+equipment match if no row found
    if variable:
        row = instrument_index[mask & (instrument_index["variable"] == variable)]
        if row.empty:
            row = instrument_index[mask]   # fallback
    else:
        row = instrument_index[mask]

    if row.empty:
        return 0.0, 999.0

    return float(row.iloc[0]["design_min"]), float(row.iloc[0]["design_max"])

# ── Node 1: retrieve_candidates ───────────────────────────────────────────────

async def retrieve_candidates(state: PipelineState, config: RunnableConfig) -> PipelineState:
    """
    Node 1 — Produce top-2 equipment mapping candidates for a PI tag.

    Three retrieval steps, in priority order:

    Step 1 — MCP parse_tag_metadata
      Parses the raw tag name into structured fields (loop number, train suffix,
      instrument type code, variable). This output drives steps 2 and 3.

    Step 2 — Instrument index exact lookup (highest priority)
      Matches on loop_id + optional train suffix. When found, this is a
      near-certain match (base_confidence = 0.90). Preferred over RAG.

    Step 3 — Hybrid RAG over datasheet PDF (supplement)
      Builds a query from parse result and retrieves top-3 chunks.
      Extracts equipment IDs from chunk text. Used when instrument index
      has no match, or to corroborate it with a second candidate.

    Candidates are deduplicated by equipment_id.
    instrument_index source always wins if both sources return the same ID.
    Result is capped at 2 candidates.

    Does NOT call an LLM. Does NOT write to any database.
    """
    cfg             = config["configurable"]
    tools           = cfg["mcp_tools"]
    sap_index: dict = cfg["sap_index"]
    retriever       = cfg["retriever"]
    instrument_index: pd.DataFrame = cfg["instrument_index"]

    # ── Step 1: Parse tag metadata via MCP tool ──────────────────────────
    parse_result: dict = await tools["parse_tag_metadata"].ainvoke(
        {"tag_name": state.tag_name}
    )
    state = state.model_copy(update={
        "parse_result":  parse_result,
        "tag_variable":  parse_result.get("detected_variable") or state.tag_variable,
    })

    loop_number  = parse_result.get("loop_number")
    train_suffix = parse_result.get("train_suffix")
    variable     = state.tag_variable or ""

    candidates: list[Candidate] = []
    seen_ids:   dict[str, str]  = {}   # equipment_id → match_source

    # ── Step 2: Instrument index lookup (HIGHEST PRIORITY — run first) ──
    index_rows = _lookup_instrument_index(
        instrument_index, loop_number, train_suffix, variable=variable or None
    )

    for _, row in index_rows.iterrows():
        eq_id = row["equipment_id"]
        if eq_id not in sap_index:
            continue

        sap_rec = sap_index[eq_id]
        candidates.append(Candidate(
            equipment_id=eq_id,
            equipment_description=sap_rec.get("description", ""),
            instrument_id=str(row["instrument_id"]),
            loop_id=str(row["loop_id"]),
            match_source="instrument_index",
            evidence_text=(
                f"{row['instrument_id']} | {row['loop_id']} | {eq_id} | "
                f"{row['variable']} | {row['design_min']} | {row['design_max']} | {row['unit']}"
            ),
        ))
        seen_ids[eq_id] = "instrument_index"

    # ── Step 3: Hybrid RAG over datasheet PDF ───────────────────────────
    equipment_hint = state.equipment_hint or ""
    query_parts = [p for p in [equipment_hint, loop_number, variable, "instrument loop"] if p]
    query = " ".join(query_parts)

    if query.strip():
        rag_results = retriever.retrieve(query, k=3)
        for r in rag_results:
            chunk_text = r["chunk"]["text"]
            for eq_id in _extract_equipment_ids(chunk_text, sap_index):
                if eq_id in seen_ids:
                    continue
                sap_rec = sap_index[eq_id]
                candidates.append(Candidate(
                    equipment_id=eq_id,
                    equipment_description=sap_rec.get("description", ""),
                    instrument_id=None,
                    loop_id=None,
                    match_source="rag",
                    evidence_text=chunk_text[:300],
                ))
                seen_ids[eq_id] = "rag"

    # ── Step 0: Equipment hint fallback (LOWEST PRIORITY — only if no match yet) ──
    # sap_fuzzy is a last-resort supplement, never displacing instrument_index or rag.
    if state.equipment_hint and state.equipment_hint in sap_index:
        if state.equipment_hint not in seen_ids:   # only add if not already found
            sap_rec = sap_index[state.equipment_hint]
            candidates.append(Candidate(
                equipment_id=state.equipment_hint,
                equipment_description=sap_rec.get("description", ""),
                instrument_id=None,
                loop_id=None,
                match_source="sap_fuzzy",
                evidence_text=f"Equipment hint from tag CSV: {state.equipment_hint}",
            ))
            seen_ids[state.equipment_hint] = "sap_fuzzy"

    # Deduplicate by equipment_id before capping.
    # instrument_index rows for the same equipment (e.g. PI-201B and AMP-201B
    # both → P-201B) are already collapsed by seen_ids above.
    deduped_candidates: list[Candidate] = []
    deduped_seen: set[str] = set()
    for c in candidates:
        if c.equipment_id not in deduped_seen:
            deduped_candidates.append(c)
            deduped_seen.add(c.equipment_id)
    top_candidates = deduped_candidates[:2]

    return state.model_copy(update={"top_candidates": top_candidates})


# ── Node 2: verify_engineering ────────────────────────────────────────────────

async def verify_engineering(state, config: RunnableConfig):
    """
    Node 2 — Validate top candidate against deterministic engineering rules.

    Calls MCP tools 2 and 3 (tool 1 result is already in state from Node 1).
    Computes confidence score with penalties per violation flag.
    Populates violation_flags, confidence, validation_notes, validation_results.
    """
    import pandas as pd

    cfg              = config["configurable"]
    tools            = cfg["mcp_tools"]
    instrument_index: pd.DataFrame = cfg["instrument_index"]

    parse_result = state.parse_result or {}
    variable     = state.tag_variable or ""
    top_cand     = state.top_candidates[0] if state.top_candidates else None

    flags: list[str] = []
    notes_parts: list[str] = []

    # ── Tool 2: validate_measurement_compatibility ───────────────────────
    # GUARD: skip if variable is unknown — a None variable would cause
    # validate_measurement_compatibility to return UNKNOWN_VARIABLE with
    # is_compatible=False, adding a false UNIT_MISMATCH flag.
    unit_result: dict | None = None
    if variable:
        unit_result = await tools["validate_measurement_compatibility"].ainvoke({
            "tag_unit":          state.tag_unit,
            "measured_variable": variable,
            "instrument_type":   parse_result.get("instrument_type_code", ""),
        })
        if not unit_result["is_compatible"]:
            flags.append("UNIT_MISMATCH")
            if unit_result.get("violation"):
                notes_parts.append(unit_result["violation"])
    else:
        unit_result = {"is_compatible": None, "violation": None, "severity": "SKIPPED"}

    # ── Tool 3: check_telemetry_quality ──────────────────────────────────
    telemetry_result: dict | None = None
    tag_suffix = (state.parse_result or {}).get("tag_suffix", "")
    is_digital = tag_suffix in {"DI", "DO", "AI", "AO"}   # discrete/digital signals
    if (state.telemetry_mean is not None
            and state.telemetry_std is not None
            and not is_digital):
        inst_min, inst_max = _get_instrument_limits(
            instrument_index,
            parse_result.get("loop_number"),
            top_cand.equipment_id if top_cand else None,
            variable=variable or None,
        )
        telemetry_result = await tools["check_telemetry_quality"].ainvoke({
            "mean_val":       state.telemetry_mean,
            "std_val":        state.telemetry_std,
            "instrument_min": inst_min,
            "instrument_max": inst_max,
        })
        if not telemetry_result["is_plausible"]:
            flags.extend(telemetry_result["flags"])
            notes_parts.append(f"Telemetry flags: {', '.join(telemetry_result['flags'])}")

    # ── Parser status flags ───────────────────────────────────────────────
    # GUARD: only add AMBIGUOUS/UNKNOWN parser flags if no blocker-class flag
    # is already present. When UNIT_MISMATCH or DEAD_SENSOR already fires,
    # the tag is going to SME regardless — adding AMBIGUOUS stacks penalties
    # and obscures the primary reason for the flag.
    has_blocker = any(
        f.startswith(prefix) for f in flags for prefix in _BLOCKER_FLAG_PREFIXES
    )
    if not has_blocker:
        parser_status = parse_result.get("parser_status", "UNKNOWN")
        if parser_status == "AMBIGUOUS":
            flags.append("AMBIGUOUS_TAG_NAME")
            notes_parts.append(f"Parser status: AMBIGUOUS")
        elif parser_status == "UNKNOWN":
            flags.append("UNKNOWN_TAG_PATTERN")
            notes_parts.append(f"Parser status: UNKNOWN")

    # ── Deduplicate flags preserving order ────────────────────────────────
    seen: set[str] = set()
    deduped: list[str] = []
    for f in flags:
        if f not in seen:
            deduped.append(f)
            seen.add(f)
    flags = deduped

    # ── Confidence scoring ────────────────────────────────────────────────
    if not state.top_candidates:
        base = 0.0
    else:
        base = _BASE_CONFIDENCE.get(state.top_candidates[0].match_source, 0.50)

    confidence = base
    for flag in flags:
        for key, penalty in _FLAG_PENALTIES.items():
            if flag.startswith(key):
                confidence -= penalty
                break
    confidence = max(0.0, min(1.0, confidence))

    validation_notes = "; ".join(notes_parts) if notes_parts else "No issues"

    return state.model_copy(update={
        "validation_results": {
            "unit":      unit_result,
            "telemetry": telemetry_result,
            "parse":     parse_result,
        },
        "confidence":       confidence,
        "violation_flags":  flags,
        "validation_notes": validation_notes,
    })


# ── Conditional edge: route_decision ─────────────────────────────────────────

def route_decision(state: PipelineState) -> str:
    """
    Conditional edge function — called by LangGraph after verify_engineering.

    Returns "auto_commit" if confidence is high and no flags are set.
    Returns "sme_queue" for everything else.

    This is a plain (synchronous) function — LangGraph conditional edges
    must be synchronous. No I/O, no side effects.
    """
    if state.confidence >= 0.85 and len(state.violation_flags) == 0:
        return "auto_commit"
    return "sme_queue"


# ── Node 3b: sme_review_queue ─────────────────────────────────────────────────
async def sme_review_queue(state, config: RunnableConfig):
    """
    Node 3b — Pause execution and surface ambiguous tag to SME UI.

    interrupt() serialises state to the LangGraph checkpoint and suspends
    this thread. Execution resumes when the UI calls:
        graph.astream(Command(resume={decision, override_equipment_id, notes}), config)

    Decision handling:
        "approve"   → use top_candidates[0].equipment_id
                      (guard: if empty, treat as "needs_reassign" — no write)
        "reassign"  → use override_equipment_id from SME
        "reject"    → final_equipment_id stays None — no Neo4j write
    """
    from langgraph.types import interrupt

    sme_input: dict = interrupt({
        "tag_name":           state.tag_name,
        "top_candidates":     [c.model_dump() for c in state.top_candidates],
        "confidence":         state.confidence,
        "violation_flags":    state.violation_flags,
        "parse_result":       state.parse_result,
        "validation_results": state.validation_results,
        "message":            "SME review required. Approve, reassign, or reject.",
    })

    decision              = sme_input.get("decision", "reject")
    override_equipment_id = sme_input.get("override_equipment_id")
    notes                 = sme_input.get("notes", "")

    if decision == "approve":
        if state.top_candidates:
            final_equipment_id = state.top_candidates[0].equipment_id
        else:
            # No candidates surfaced — SME must use "reassign" to pick one.
            # Treat as a soft reject so no bad data reaches the graph.
            final_equipment_id = None
            notes = (notes + " [approve with no candidates — no write]").strip()
    elif decision == "reassign":
        final_equipment_id = override_equipment_id
    else:
        final_equipment_id = None

    return state.model_copy(update={
        "sme_decision":              decision,
        "sme_override_equipment_id": override_equipment_id,
        "sme_notes":                 notes,
        "final_equipment_id":        final_equipment_id,
    })


# ── Node 3a / Node 4: commit_to_neo4j ────────────────────────────────────────

async def commit_to_neo4j(state: PipelineState, config: RunnableConfig) -> PipelineState:
    """
    Shared commit node — registered twice in the graph under different names:
      "commit_auto"    (Node 3a) — reached when confidence >= 0.85, no flags
      "commit_audited" (Node 4)  — reached after SME approve / reassign / reject

    Path detection:
      state.sme_decision is None  → auto path  (Node 3a was called)
      state.sme_decision is set   → audited path (Node 4 was called)

    Auto path:
      equipment_id = top_candidates[0].equipment_id
      status       = "AUTO_VERIFIED"
      notes        = validation_notes from Node 2

    Audited path:
      equipment_id = state.final_equipment_id  (set by sme_review_queue)
      status       = "SME_APPROVED" | "SME_REJECTED"
      notes        = state.sme_notes

    Rejected tags (final_equipment_id is None):
      No write to Neo4j. commit_status = "REJECTED".
      This is correct — a rejected tag must not pollute the knowledge graph.

    Database writes happen ONLY in this node.
    """
    writer = config["configurable"]["neo4j_writer"]

    is_auto = state.sme_decision is None

    if is_auto:
        equipment_id = (
            state.top_candidates[0].equipment_id if state.top_candidates else None
        )
        status = "AUTO_VERIFIED"
        notes  = state.validation_notes
        # Carry instrument_id and loop_id from the best candidate for richer graph
        best   = state.top_candidates[0] if state.top_candidates else None
        instrument_id = best.instrument_id if best else None
        loop_id       = best.loop_id       if best else None
        evidence      = best.evidence_text  if best else None
    else:
        equipment_id  = state.final_equipment_id
        status = {
            "approve": "SME_APPROVED",
            "reject": "SME_REJECTED",
            "reassign": "SME_REASSIGNED",
        }.get(state.sme_decision, f"SME_{state.sme_decision.upper()}")
        notes         = state.sme_notes or ""
        instrument_id = None
        loop_id       = None
        evidence      = None

    if not equipment_id:
        # Rejected — log but do not write
        return state.model_copy(update={"commit_status": "REJECTED"})

    await writer.write_mapping(
        tag_name=state.tag_name,
        equipment_id=equipment_id,
        confidence=state.confidence,
        status=status,
        violation_flags=state.violation_flags,
        notes=notes,
        evidence=evidence,
        instrument_id=instrument_id,
        loop_id=loop_id,
        unit=state.tag_unit,
        variable=state.tag_variable or "",
    )

    return state.model_copy(update={"commit_status": status})