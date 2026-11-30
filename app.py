"""
app.py

Streamlit UI for the Industrial Context Readiness Pipeline.
Two tabs:
  Tab 1 — Batch Contextualization Run (25 tags, live log, metric cards)
  Tab 2 — SME Exception Review Queue (approve / reassign / reject)

Architecture rules:
  - All expensive objects (graph, retriever, writer, indexes) are initialised
    once via @st.cache_resource and reused across reruns.
  - No business logic lives here. This file calls functions from graph/ and rag/.
  - Sequential tag processing only — no parallelism (SQLite checkpointer is
    not concurrency-safe in a single-process demo).
  - st.session_state is the only mutable cross-rerun store.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import asyncio
import threading
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from langgraph.types import Command

from graph.neo4j_writer import Neo4jWriter
from graph.state import PipelineState
from graph.workflow import build_graph, make_thread_config
from ingestion.datasheet_parser import parse_datasheet
from ingestion.sap_loader import get_all_equipment_ids, load_sap_index
from ingestion.tag_loader import load_tags
from mcp_server import get_tools
from rag.hybrid_retriever import HybridRetriever

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Industrial Context Pipeline",
    page_icon="🏭",
    layout="wide",
)

# ── Constants ─────────────────────────────────────────────────────────────────

DATA_DIR          = Path("data")
TAGS_CSV          = DATA_DIR / "pi_tags.csv"
TELEMETRY_CSV     = DATA_DIR / "historian_samples.csv"
SAP_JSON          = DATA_DIR / "sap_assets.json"
INST_INDEX_CSV    = DATA_DIR / "instrument_index.csv"
DATASHEET_PDF     = DATA_DIR / "equipment_datasheets.pdf"
CHECKPOINT_DB     = "checkpoints.db"

CONFIDENCE_THRESHOLD = 0.85

class AsyncRuntime:
    """
    Maintains one asyncio event loop for the lifetime
    of the Streamlit application.

    All async resources and graph operations must use
    this same loop.
    """

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self._ready = threading.Event()

        self.thread = threading.Thread(
            target=self._run_loop,
            name="pipeline-async-runtime",
            daemon=True,
        )

        self.thread.start()

        if not self._ready.wait(timeout=10):
            raise RuntimeError(
                "Failed to start persistent asyncio event loop"
            )

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self._ready.set()
        self.loop.run_forever()

    def run(self, coroutine):
        """
        Submit a coroutine to the persistent event loop
        and synchronously return its result.
        """

        future = asyncio.run_coroutine_threadsafe(
            coroutine,
            self.loop,
        )

        return future.result()


@st.cache_resource
def _get_async_runtime():
    return AsyncRuntime()


# ── Cached resource initialisation ───────────────────────────────────────────
# Every object below is expensive (network call, file I/O, model load).
# @st.cache_resource ensures they are created exactly once per process lifetime,
# not once per rerun or once per button click.

@st.cache_resource
def _get_tools_sync():
    return _get_async_runtime().run(get_tools())


@st.cache_resource
def _get_sap_index():
    return load_sap_index(str(SAP_JSON))


@st.cache_resource
def _get_instrument_index():
    return pd.read_csv(str(INST_INDEX_CSV), skipinitialspace=True)


@st.cache_resource
def _get_retriever():
    chunks = parse_datasheet(str(DATASHEET_PDF))
    return HybridRetriever(chunks)


@st.cache_resource
def _get_neo4j_writer():

    async def create_writer():
        writer = Neo4jWriter()

        await writer.setup_schema()

        return writer

    return _get_async_runtime().run(create_writer())


@st.cache_resource
def _get_graph_and_config():
    """
    Build the compiled LangGraph graph and base config.
    Returns (compiled_graph, base_config, checkpointer).
    The checkpointer is returned un-entered; callers must use it inside
    `async with checkpointer:` before streaming.
    """
    tools          = _get_tools_sync()
    sap_index      = _get_sap_index()
    inst_index     = _get_instrument_index()
    retriever      = _get_retriever()
    writer         = _get_neo4j_writer()

    return build_graph(
        mcp_tools=tools,
        sap_index=sap_index,
        retriever=retriever,
        instrument_index=inst_index,
        neo4j_writer=writer,
    )


@st.cache_resource
def _get_tags() -> list[dict]:
    return load_tags(str(TAGS_CSV), str(TELEMETRY_CSV))


# ── Session state initialisation ──────────────────────────────────────────────

def _init_session_state():
    defaults = {
        "run_complete":    False,
        "log_lines":       [],          # list[str] — one line per processed tag
        "pending_sme":     {},          # {tag_name: thread_id}
        "sme_states":      {},          # {tag_name: state_dict} — interrupt payload
        "auto_count":      0,
        "sme_count":       0,
        "rejected_count":  0,
        "reassign_active": False,       # controls reassign dropdown visibility
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ── Pipeline helpers ──────────────────────────────────────────────────────────

def _build_initial_state(tag: dict) -> PipelineState:
    return PipelineState(
        tag_name=tag["tag_name"],
        tag_unit=tag["unit"],
        equipment_hint=tag["equipment_hint"] if tag["equipment_hint"] != "UNKNOWN" else "",
        telemetry_mean=tag["mean"],
        telemetry_std=tag["std"],
        telemetry_min=tag["min"],
        telemetry_max=tag["max"],
    )


def _extract_interrupt_payload(events: list) -> dict | None:
    """Return the interrupt payload dict from streamed events, or None."""
    for event in events:
        if isinstance(event, dict) and "__interrupt__" in event:
            payload = event["__interrupt__"]
            if isinstance(payload, (list, tuple)) and payload:
                raw = payload[0]
                return raw.value if hasattr(raw, "value") else raw
            return payload
    return None


def _get_final_state(events: list) -> dict | None:
    """Return the last state dict from streamed events."""
    last = None
    for event in events:
        if isinstance(event, dict) and "__interrupt__" not in event:
            last = event
    return last



async def _run_tag(tag: dict, compiled, base_config) -> dict:
    """
    Run one tag through the pipeline.
    Uses the checkpointer already attached to compiled graph.
    """

    thread_config = make_thread_config(
        base_config,
        tag["tag_name"],
    )

    initial_state = _build_initial_state(tag)

    events = []

    async for event in compiled.astream(
            initial_state,
            thread_config,
            stream_mode="values",
    ):
        events.append(event)

    interrupt_payload = _extract_interrupt_payload(events)
    final_state = _get_final_state(events)

    return {
        "tag_name": tag["tag_name"],
        "interrupted": interrupt_payload is not None,
        "interrupt_payload": interrupt_payload,
        "final_state": final_state,
        "thread_id": thread_config["configurable"]["thread_id"],
    }


async def _resume_tag(
        tag_name: str,
        decision: str,
        override_equipment_id: str | None,
        notes: str,
        compiled,
        base_config,
) -> dict | None:
    """
    Resume an interrupted tag with the SME decision.
    Returns the final state dict after resumption.
    """
    thread_config = make_thread_config(base_config, tag_name)
    resume_payload = {
        "decision":            decision,
        "override_equipment_id": override_equipment_id,
        "notes":               notes,
    }

    events: list = []

    async for event in compiled.astream(
            Command(resume=resume_payload),
            thread_config,
            stream_mode="values",
    ):
        events.append(event)

    return _get_final_state(events)


# ── Log line formatter ────────────────────────────────────────────────────────

def _format_log_line(result: dict) -> str:
    tag_name = result["tag_name"]

    if not result["interrupted"]:
        # Auto-committed
        fs = result["final_state"] or {}
        eq_id = ""
        candidates = fs.get("top_candidates", [])
        if candidates:
            # top_candidates may be Candidate objects or dicts depending on serde
            first = candidates[0]
            eq_id = first.get("equipment_id", "") if isinstance(first, dict) else getattr(first, "equipment_id", "")
        conf  = fs.get("confidence", 0.0)
        status = fs.get("commit_status", "AUTO_VERIFIED")
        return f"✅ {tag_name} → {eq_id} [{status}, conf={conf:.2f}]"

    # Interrupted → SME queue
    payload = result["interrupt_payload"] or {}
    flags   = payload.get("violation_flags", [])
    flags_str = ", ".join(flags) if flags else "AMBIGUOUS"
    return f"⚠️ {tag_name} → [SME_QUEUE, {flags_str}]"


# ── Tab 1: Batch Run ──────────────────────────────────────────────────────────

def render_tab1():
    st.header("Batch Contextualization Run")

    tags = _get_tags()
    compiled, base_config, checkpointer = _get_graph_and_config()

    # Show tags table on load
    tags_df = pd.DataFrame(tags)[["tag_name", "variable", "unit", "equipment_hint", "train"]]
    st.subheader(f"PI Tags ({len(tags)} total)")
    st.dataframe(tags_df, use_container_width=True, height=300)

    # Run button
    run_clicked = st.button(
        "▶ Run Contextualization",
        type="primary",
        disabled=st.session_state["run_complete"],
    )

    if run_clicked:
        # Reset state for a fresh run
        st.session_state["log_lines"]      = []
        st.session_state["pending_sme"]    = {}
        st.session_state["sme_states"]     = {}
        st.session_state["auto_count"]     = 0
        st.session_state["sme_count"]      = 0
        st.session_state["rejected_count"] = 0

        log_placeholder  = st.empty()
        prog_placeholder = st.empty()

        for i, tag in enumerate(tags):
            # Update progress bar
            prog_placeholder.progress(
                i / len(tags),
                text=f"Processing {i+1}/{len(tags)}: {tag['tag_name']}",
                )

            # Run tag synchronously (no parallelism — SQLite checkpointer)
            result = _get_async_runtime().run(
                _run_tag(tag, compiled, base_config)
            )

            line = _format_log_line(result)
            st.session_state["log_lines"].append(line)

            if result["interrupted"]:
                st.session_state["pending_sme"][tag["tag_name"]] = result["thread_id"]
                st.session_state["sme_states"][tag["tag_name"]]  = result["interrupt_payload"]
                st.session_state["sme_count"] += 1
            else:
                fs     = result["final_state"] or {}
                status = fs.get("commit_status", "AUTO_VERIFIED")
                if "REJECTED" in status:
                    st.session_state["rejected_count"] += 1
                else:
                    st.session_state["auto_count"] += 1

            # Update live log
            log_placeholder.code("\n".join(st.session_state["log_lines"]))

        prog_placeholder.progress(1.0, text="Complete")
        st.session_state["run_complete"] = True

    # Always show log if we have lines
    if st.session_state["log_lines"]:
        st.subheader("Processing Log")
        st.code("\n".join(st.session_state["log_lines"]))

    # Metric cards — only shown after run
    if st.session_state["run_complete"]:
        st.divider()
        st.subheader("Run Summary")
        col1, col2, col3 = st.columns(3)
        col1.metric(
            label="✅ Auto-Verified",
            value=st.session_state["auto_count"],
            help="Committed to Neo4j with status AUTO_VERIFIED",
        )
        col2.metric(
            label="⚠️ Pending SME Review",
            value=st.session_state["sme_count"],
            help="Interrupted — awaiting SME decision in Tab 2",
        )
        col3.metric(
            label="❌ Rejected / Flagged",
            value=st.session_state["rejected_count"],
            help="Invalid tags rejected by MCP validation",
        )

        if st.session_state["pending_sme"]:
            st.info(
                f"{len(st.session_state['pending_sme'])} tag(s) waiting in SME queue. "
                "Switch to the **SME Review Queue** tab to process them."
            )
        else:
            st.success("All tags processed. No SME review required.")

    # Reset button — allows re-running
    if st.session_state["run_complete"]:
        if st.button("↺ Reset and Re-run"):
            for key in ["run_complete", "log_lines", "pending_sme", "sme_states",
                        "auto_count", "sme_count", "rejected_count"]:
                del st.session_state[key]
            st.rerun()


# ── Tab 2: SME Review Queue ───────────────────────────────────────────────────

def render_tab2():
    st.header("SME Exception Review Queue")

    compiled, base_config, checkpointer = _get_graph_and_config()
    sap_index    = _get_sap_index()
    all_eq_ids   = get_all_equipment_ids(sap_index)
    tags         = _get_tags()
    tags_by_name = {t["tag_name"]: t for t in tags}

    pending: dict = st.session_state.get("pending_sme", {})
    sme_states: dict = st.session_state.get("sme_states", {})

    if not pending:
        if st.session_state.get("run_complete"):
            st.success("No tags pending review. All exceptions have been resolved.")
        else:
            st.info("Run the pipeline in **Batch Contextualization Run** first.")
        return

    # Tag selector
    st.subheader(f"Tags pending review: {len(pending)}")
    selected_tag = st.selectbox(
        "Select tag to review",
        options=list(pending.keys()),
        key="sme_selected_tag",
    )

    if not selected_tag:
        return

    payload    = sme_states.get(selected_tag, {})
    tag_data   = tags_by_name.get(selected_tag, {})
    parse_res  = payload.get("parse_result") or {}
    candidates = payload.get("top_candidates") or []
    flags      = payload.get("violation_flags") or []
    confidence = payload.get("confidence", 0.0)

    st.divider()

    # ── Two-column layout ─────────────────────────────────────────────────
    left, right = st.columns(2)

    with left:
        st.subheader("Tag Details")

        st.markdown(f"**Tag name:** `{selected_tag}`")
        st.markdown(f"**Unit:** `{tag_data.get('unit', '—')}`")
        st.markdown(f"**Equipment hint:** `{tag_data.get('equipment_hint', '—')}`")
        st.markdown(f"**Train:** `{tag_data.get('train', '—')}`")

        st.markdown("**Telemetry stats:**")
        st.table({
            "mean":  [tag_data.get("mean", "—")],
            "std":   [tag_data.get("std", "—")],
            "min":   [tag_data.get("min", "—")],
            "max":   [tag_data.get("max", "—")],
        })

        st.markdown("**Parsed metadata:**")
        if parse_res:
            # Show only the most useful fields — full dict is noisy
            display_parse = {
                k: v for k, v in parse_res.items()
                if k in (
                    "parser_status", "detected_variable", "loop_number",
                    "train_suffix", "instrument_type_code", "tag_suffix",
                    "parser_confidence", "requires_review",
                )
            }
            st.json(display_parse)
        else:
            st.caption("No parse result available.")

        st.markdown("**Violation flags:**")
        if flags:
            for f in flags:
                st.error(f"🚩 {f}")
        else:
            st.caption("None")

        st.markdown(f"**Pipeline confidence:** `{confidence:.2f}`")

    with right:
        st.subheader("Mapping Candidates")

        if candidates:
            for idx, cand in enumerate(candidates[:2]):
                # Candidates may be dicts (from interrupt payload serialisation)
                if isinstance(cand, dict):
                    eq_id  = cand.get("equipment_id", "—")
                    eq_desc = cand.get("equipment_description", "—")
                    source  = cand.get("match_source", "—")
                    evidence = cand.get("evidence_text") or ""
                else:
                    eq_id   = cand.equipment_id
                    eq_desc = cand.equipment_description
                    source  = cand.match_source
                    evidence = cand.evidence_text or ""

                label = "🥇 Top candidate" if idx == 0 else "🥈 Alternate candidate"
                with st.expander(f"{label}: **{eq_id}**", expanded=(idx == 0)):
                    st.markdown(f"**Equipment ID:** `{eq_id}`")
                    st.markdown(f"**Description:** {eq_desc}")
                    st.markdown(f"**Match source:** `{source}`")
                    if evidence:
                        st.markdown("**Evidence (datasheet excerpt):**")
                        st.code(evidence[:400], language=None)
        else:
            st.warning(
                "No candidates found. The parser could not identify a matching "
                "equipment ID. Use **Reassign** to manually select the correct equipment."
            )

    # ── SME action buttons ────────────────────────────────────────────────
    st.divider()
    st.subheader("Decision")

    top_candidate_id = None
    if candidates:
        first = candidates[0]
        top_candidate_id = (
            first.get("equipment_id") if isinstance(first, dict)
            else first.equipment_id
        )

    notes_key = f"sme_notes_{selected_tag}"
    notes = st.text_input(
        "Notes (optional)",
        key=notes_key,
        placeholder="e.g. Confirmed from P&ID drawing REV-C",
    )

    btn_col1, btn_col2, btn_col3 = st.columns(3)

    with btn_col1:
        approve_disabled = top_candidate_id is None
        if st.button(
                "✅ Approve",
                key=f"approve_{selected_tag}",
                disabled=approve_disabled,
                help="Map tag to top candidate" if not approve_disabled
                else "No candidate available — use Reassign",
                use_container_width=True,
        ):
            _process_sme_decision(
                tag_name=selected_tag,
                decision="approve",
                override_equipment_id=None,
                notes=notes,
                compiled=compiled,
                base_config=base_config,
                checkpointer=checkpointer,
            )

    with btn_col2:
        if st.button(
                "🔄 Reassign",
                key=f"reassign_toggle_{selected_tag}",
                use_container_width=True,
        ):
            st.session_state["reassign_active"] = not st.session_state.get("reassign_active", False)

    with btn_col3:
        if st.button(
                "❌ Reject",
                key=f"reject_{selected_tag}",
                use_container_width=True,
                help="Mark tag as bad data — no write to Neo4j",
        ):
            _process_sme_decision(
                tag_name=selected_tag,
                decision="reject",
                override_equipment_id=None,
                notes=notes,
                compiled=compiled,
                base_config=base_config,
                checkpointer=checkpointer,
            )

    # Reassign sub-panel
    if st.session_state.get("reassign_active"):
        st.markdown("**Select correct equipment:**")
        reassign_eq = st.selectbox(
            "Equipment ID",
            options=all_eq_ids,
            key=f"reassign_eq_{selected_tag}",
        )
        # Show the selected equipment's description
        if reassign_eq and reassign_eq in sap_index:
            rec = sap_index[reassign_eq]
            st.caption(f"{rec.get('description', '')} | {rec.get('equipment_class', '')}")

        if st.button(
                f"Confirm Reassign → {reassign_eq}",
                key=f"confirm_reassign_{selected_tag}",
                type="primary",
        ):
            st.session_state["reassign_active"] = False
            _process_sme_decision(
                tag_name=selected_tag,
                decision="reassign",
                override_equipment_id=reassign_eq,
                notes=notes,
                compiled=compiled,
                base_config=base_config,
                checkpointer=checkpointer,
            )


def _process_sme_decision(
        tag_name: str,
        decision: str,
        override_equipment_id: str | None,
        notes: str,
        compiled,
        base_config,
        checkpointer,
):
    """
    Resume the LangGraph thread, update session state, trigger rerun.
    Called by all three SME action buttons.
    """
    with st.spinner(f"Processing {decision} for {tag_name}..."):
        final_state = _get_async_runtime().run(
            _resume_tag(
                tag_name=tag_name,
                decision=decision,
                override_equipment_id=override_equipment_id,
                notes=notes,
                compiled=compiled,
                base_config=base_config,
            )
        )

    # Update session state
    del st.session_state["pending_sme"][tag_name]
    if tag_name in st.session_state["sme_states"]:
        del st.session_state["sme_states"][tag_name]

    commit_status = (final_state or {}).get("commit_status", "UNKNOWN")

    # Update counters
    if decision in ("approve", "reassign"):
        st.session_state["auto_count"] = st.session_state.get("auto_count", 0)
        # Don't increment auto_count — this was an SME action
    if decision == "reject":
        st.session_state["rejected_count"] = st.session_state.get("rejected_count", 0) + 1
        st.session_state["sme_count"]      = max(0, st.session_state.get("sme_count", 1) - 1)

    # Update the log line for this tag in Tab 1
    log_lines = st.session_state.get("log_lines", [])
    for i, line in enumerate(log_lines):
        if tag_name in line and "⚠️" in line:
            eq_display = override_equipment_id or "top candidate"
            if decision == "approve":
                eq_display = override_equipment_id or "top candidate"
            icon = "✅" if decision != "reject" else "❌"
            log_lines[i] = (
                f"{icon} {tag_name} → [{commit_status}] "
                f"(SME: {decision})"
            )
            break
    st.session_state["log_lines"] = log_lines

    st.success(f"{tag_name} → {commit_status}")
    st.rerun()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    st.title("🏭 Industrial Context Readiness Pipeline")
    st.caption(
        "PI tag-to-asset contextualization | "
        "LangGraph · MCP · Hybrid RAG · Neo4j AuraDB"
    )

    _init_session_state()

    tab1, tab2 = st.tabs([
        "📊 Batch Contextualization Run",
        "🔍 SME Exception Review Queue",
    ])

    with tab1:
        render_tab1()

    with tab2:
        render_tab2()


if __name__ == "__main__":
    main()