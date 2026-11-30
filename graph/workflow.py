"""
Assembles the LangGraph StateGraph for the Industrial Context Pipeline.

Graph topology:
    retrieve_candidates
         ↓
    verify_engineering
         ↓
    route_decision (conditional edge)
     ├── "auto_commit" → commit_auto → END
     └── "sme_queue"  → sme_review_queue → commit_audited → END


Checkpointer:
    SqliteSaver — persistent SQLite checkpoints for HITL interrupt/resume.
"""

from __future__ import annotations

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver

from graph.state import PipelineState
from graph.nodes import (
    retrieve_candidates,
    verify_engineering,
    sme_review_queue,
    commit_to_neo4j,
    route_decision,
)

def build_graph(
        mcp_tools: dict,
        sap_index: dict,
        retriever,
        instrument_index,
        neo4j_writer,
) -> tuple:
    """
    Build and compile the LangGraph StateGraph.

    Args:
        mcp_tools:        Dict of tool name → ainvoke-able object.
                          From mcp_server.get_tools() — works in both
                          direct-import and stdio-MCP modes.
        sap_index:        Dict from ingestion.sap_loader.load_sap_index().
        retriever:        HybridRetriever instance from rag.hybrid_retriever.
        instrument_index: pandas DataFrame from instrument_index.csv.
        neo4j_writer:     Neo4jWriter instance from graph.neo4j_writer.

    Returns:
        (compiled_graph, base_config, checkpointer)
    """
    # ── Graph definition ──────────────────────────────────────────────────
    graph = StateGraph(PipelineState)

    graph.add_node("retrieve_candidates", retrieve_candidates)
    graph.add_node("verify_engineering",  verify_engineering)
    graph.add_node("sme_review_queue",    sme_review_queue)

    graph.add_node("commit_auto",         commit_to_neo4j)    # Node 3a
    graph.add_node("commit_audited",      commit_to_neo4j)    # Node 4

    # ── Edges ─────────────────────────────────────────────────────────────
    graph.set_entry_point("retrieve_candidates")
    graph.add_edge("retrieve_candidates", "verify_engineering")

    graph.add_conditional_edges(
        "verify_engineering",
        route_decision,
        {
            "auto_commit": "commit_auto",
            "sme_queue":   "sme_review_queue",
        },
    )

    graph.add_edge("sme_review_queue", "commit_audited")
    graph.add_edge("commit_auto",      END)
    graph.add_edge("commit_audited",   END)

    # ── Base config ──────────────────────────────────────────────
    base_config = {
        "configurable": {
            "mcp_tools": mcp_tools,
            "sap_index": sap_index,
            "retriever": retriever,
            "instrument_index": instrument_index,
            "neo4j_writer": neo4j_writer,
        }
    }

    # Async-compatible in-memory checkpoint storage
    checkpointer = InMemorySaver()

    compiled = graph.compile(checkpointer=checkpointer)

    return compiled, base_config, checkpointer


def make_thread_config(base_config: dict, tag_name: str) -> dict:
    """
    Build a per-tag config dict with a stable thread_id.

    Thread ID convention: "tag_" + sanitised tag name (dots and hyphens → underscores).
    Using a stable ID means re-running the same tag resumes the same checkpoint
    rather than starting a new thread — idempotent by design.

    Args:
        base_config: Output of build_graph() — shared configurable values.
        tag_name:    Raw PI tag name, e.g. "101_TI_401A.PV"

    Returns:
        Config dict with thread_id set in configurable.
    """
    thread_id = "tag_" + tag_name.replace(".", "_").replace("-", "_").lower()
    return {
        **base_config,
        "configurable": {
            **base_config["configurable"],
            "thread_id": thread_id,
        },
    }