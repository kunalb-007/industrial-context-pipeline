"""
graph/state.py

Pydantic state schema for the Industrial Context Pipeline.

PipelineState flows through every LangGraph node unchanged except for
the fields that node explicitly populates. Defaults ensure the state
is always valid even before a node has run.

Two models:
  Candidate   — one equipment mapping candidate with its evidence
  PipelineState — the full state passed between nodes
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class Candidate(BaseModel):
    """One equipment mapping candidate produced by Node 1."""

    equipment_id: str
    equipment_description: str
    instrument_id: Optional[str] = None
    loop_id: Optional[str] = None
    match_source: str                   # "instrument_index" | "rag" | "sap_fuzzy"
    evidence_text: Optional[str] = None # Datasheet row or index row supporting this


class PipelineState(BaseModel):
    """
    Full pipeline state. Every field has a default so the state is valid
    at construction time (before any node runs).

    Field groups:
      Input          — set once at pipeline entry from tag_loader output
      Node 1 outputs — populated by retrieve_candidates
      Node 2 outputs — populated by verify_engineering
      Routing        — set by route_decision conditional edge
      SME inputs     — populated after interrupt/resume in Node 3b (Phase 3B)
      Final output   — set by commit_to_neo4j (Phase 3B)
    """

    # ── Input ──────────────────────────────────────────────────────────
    tag_name:        str
    tag_unit:        str
    tag_variable:    Optional[str]   = None   # detected by MCP, overrides CSV hint
    equipment_hint:  str             = ""     # from pi_tags.csv; used in RAG query
    telemetry_mean:  Optional[float] = None
    telemetry_std:   Optional[float] = None
    telemetry_min:   Optional[float] = None
    telemetry_max:   Optional[float] = None

    # ── Node 1 outputs ──────────────────────────────────────────────────
    top_candidates: list[Candidate] = Field(default_factory=list)
    parse_result:   Optional[dict]  = None    # raw output of parse_tag_metadata

    # ── Node 2 outputs ──────────────────────────────────────────────────
    validation_results: dict       = Field(default_factory=dict)  # tool_name → result
    confidence:         float      = 0.0
    violation_flags:    list[str]  = Field(default_factory=list)
    validation_notes:   str        = ""

    # ── Routing ─────────────────────────────────────────────────────────
    route: Optional[str] = None               # "auto_commit" | "sme_queue"

    # ── SME inputs (populated after interrupt/resume — Phase 3B) ────────
    sme_decision:              Optional[str] = None   # "approve"|"reassign"|"reject"
    sme_override_equipment_id: Optional[str] = None
    sme_notes:                 Optional[str] = None

    # ── Final output ─────────────────────────────────────────────────────
    final_equipment_id: Optional[str] = None
    commit_status:      Optional[str] = None  # "AUTO_VERIFIED"|"SME_APPROVED"|"SME_REJECTED"