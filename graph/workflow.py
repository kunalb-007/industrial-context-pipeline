"""
graph/workflow.py

Assembles the LangGraph StateGraph for the Industrial Context Pipeline.

Graph topology:
    retrieve_candidates
         ↓
    verify_engineering
         ↓
    route_decision (conditional edge)
     ├── "auto_commit" → commit_auto → END
     └── "sme_queue"  → sme_review_queue → commit_audited → END

Nodes:
    retrieve_candidates  Node 1   — RAG + instrument index + MCP parse
    verify_engineering   Node 2   — MCP unit/telemetry validation + confidence
    sme_review_queue     Node 3b  — interrupt() HITL pause
    commit_auto          Node 3a  — idempotent Neo4j write (auto path)
    commit_audited       Node 4   — idempotent Neo4j write (SME path)

commit_auto and commit_audited are the same function (commit_to_neo4j)
registered under two names. LangGraph calls them identically; the function
uses state.sme_decision is None to tell the paths apart.

Checkpointer:
    SqliteSaver — required for interrupt/resume. Persists thread state to
    checkpoints.db so the SME queue survives a Streamlit rerun.

Usage:
    from graph.workflow import build_graph

    compiled, base_config = build_graph(
        mcp_tools=tools,
        sap_index=sap_index,
        retriever=retriever,
        instrument_index=instrument_index,
        neo4j_writer=writer,
    )

    # Run one tag
    thread_config = {**base_config, "configurable": {
        **base_config["configurable"],
        "thread_id": "tag_101_ti_401a_pv",
    }}
    async for event in compiled.astream(initial_state, thread_config):
        ...

    # Resume an interrupted tag
    from langgraph.types import Command
    async for event in compiled.astream(
        Command(resume={"decision": "approve", "notes": "confirmed"}),
        thread_config,
    ):
        ...
"""

from __future__ import annotations

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from graph.state import PipelineState
from graph.nodes import (
    retrieve_candidates,
    verify_engineering,
    sme_review_queue,
    commit_to_neo4j,
    route_decision,
)

from contextlib import asynccontextmanager


@asynccontextmanager
async def build_graph(
        mcp_tools: dict,
        sap_index: dict,
        retriever,
        instrument_index,
        neo4j_writer,
        checkpoint_db: str = "checkpoints.db",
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
        checkpoint_db:    Path to SQLite file for thread persistence.

    Returns:
        (compiled_graph, base_config) tuple.
        base_config holds the configurable dict shared by all threads.
        Each call site adds its own thread_id on top of base_config.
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
    base_config: dict = {
        "configurable": {
            "mcp_tools": mcp_tools,
            "sap_index": sap_index,
            "retriever": retriever,
            "instrument_index": instrument_index,
            "neo4j_writer": neo4j_writer,
        }
    }

    # ── Checkpointer + compile ───────────────────────────────────
    # Enter the SQLite context BEFORE compiling the graph.
    # Keep the connection open while the graph is running.
    async with AsyncSqliteSaver.from_conn_string(checkpoint_db) as checkpointer:

        compiled = graph.compile(checkpointer=checkpointer)

        # Keep the SQLite connection open while the graph is running.
        yield compiled, base_config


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