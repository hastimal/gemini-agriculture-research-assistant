"""Session-scoped state management, multi-run history, and JSON/CSV export helpers for Streamlit."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import uuid
from typing import Any

import streamlit as st

from agriculture_research.adk.chat_agent import ChatMessage
from agriculture_research.demo import DEMO_PRESETS
from agriculture_research.models import (
    SOURCE_TYPE_LABELS,
    AgriculturalContext,
    GroundedResearchResponse,
)
from agriculture_research.run_store import SharedRunStore

MAX_SESSION_RUNS = 20


def sync_preset_to_session(preset_index: int) -> None:
    """Populate question and crop context inputs from a curated `DEMO_PRESETS` entry."""
    preset = DEMO_PRESETS[preset_index]
    st.session_state["question_input"] = preset.question
    st.session_state["ctx_crop"] = preset.crop
    st.session_state["ctx_location"] = preset.location
    st.session_state["ctx_soil"] = preset.soil_type
    st.session_state["ctx_stage"] = preset.growth_stage
    st.session_state["ctx_climate"] = preset.climate
    st.session_state["ctx_objective"] = preset.management_objective
    st.session_state["ctx_constraints"] = preset.constraints


def init_ui_session_state() -> None:
    """Initialize all Streamlit session_state keys safely without overwriting existing runs."""
    if "ui_session_id" not in st.session_state:
        st.session_state["ui_session_id"] = f"sess_{uuid.uuid4().hex[:10]}"
    if "question_input" not in st.session_state:
        sync_preset_to_session(0)
    if "runs_history" not in st.session_state:
        st.session_state["runs_history"] = []
    if "selected_run_id" not in st.session_state:
        st.session_state["selected_run_id"] = None
    if "research_response" not in st.session_state:
        st.session_state["research_response"] = None
    if "research_error" not in st.session_state:
        st.session_state["research_error"] = None
    if "chat_messages_by_run" not in st.session_state:
        st.session_state["chat_messages_by_run"] = {}
    if "pending_new_search_by_run" not in st.session_state:
        st.session_state["pending_new_search_by_run"] = {}


def build_context_overrides_from_inputs(
    *,
    crop: str,
    location: str,
    soil_type: str,
    growth_stage: str,
    climate: str,
    management_objective: str,
    constraints_raw: str,
) -> AgriculturalContext | None:
    """Convert editable UI crop-context inputs into an AgriculturalContext override if non-empty."""
    constraints = [c.strip() for c in constraints_raw.split(",") if c.strip()]
    ctx = AgriculturalContext(
        crop=crop,
        location=location,
        soil_type=soil_type,
        growth_stage=growth_stage,
        climate=climate,
        management_objective=management_objective,
        constraints=constraints,
    )
    has_values = any(
        [
            ctx.crop,
            ctx.location,
            ctx.soil_type,
            ctx.growth_stage,
            ctx.climate,
            ctx.management_objective,
            bool(ctx.constraints),
        ]
    )
    return ctx if has_values else None


def register_completed_run(response: GroundedResearchResponse) -> None:
    """Prepend a newly completed run to session history, export shared snapshot, and select it."""
    init_ui_session_state()
    runs: list[GroundedResearchResponse] = list(st.session_state["runs_history"])
    runs = [r for r in runs if r.trace.run_id != response.trace.run_id]
    runs.insert(0, response)
    st.session_state["runs_history"] = runs[:MAX_SESSION_RUNS]
    st.session_state["selected_run_id"] = response.trace.run_id
    st.session_state["research_response"] = response
    st.session_state["research_error"] = None
    with contextlib.suppress(OSError):
        SharedRunStore().export_run(response)


def list_session_runs() -> list[GroundedResearchResponse]:
    """Return completed research runs in reverse chronological order."""
    init_ui_session_state()
    return list(st.session_state.get("runs_history") or [])


def get_selected_run() -> GroundedResearchResponse | None:
    """Return currently selected `GroundedResearchResponse`, or None before the first run."""
    init_ui_session_state()
    runs = list_session_runs()
    selected_id = st.session_state.get("selected_run_id")
    if selected_id:
        for r in runs:
            if r.trace.run_id == selected_id:
                st.session_state["research_response"] = r
                return r
    if runs:
        st.session_state["selected_run_id"] = runs[0].trace.run_id
        st.session_state["research_response"] = runs[0]
        return runs[0]
    direct = st.session_state.get("research_response")
    if isinstance(direct, GroundedResearchResponse):
        register_completed_run(direct)
        return direct
    return None


def select_run_by_id(run_id: str) -> GroundedResearchResponse | None:
    """Switch active run selection across all tabs."""
    for r in list_session_runs():
        if r.trace.run_id == run_id:
            st.session_state["selected_run_id"] = run_id
            st.session_state["research_response"] = r
            return r
    return None


def get_chat_history_for_run(run_id: str) -> list[ChatMessage]:
    """Return chat messages stored for `run_id`."""
    init_ui_session_state()
    mapping: dict[str, list[ChatMessage]] = st.session_state["chat_messages_by_run"]
    return list(mapping.get(run_id) or [])


def append_chat_message(run_id: str, msg: ChatMessage) -> None:
    """Append a user or assistant message to `run_id`'s conversation thread."""
    init_ui_session_state()
    mapping: dict[str, list[ChatMessage]] = st.session_state["chat_messages_by_run"]
    thread = list(mapping.get(run_id) or [])
    thread.append(msg)
    mapping[run_id] = thread


def reset_chat_for_run(run_id: str) -> None:
    """Reset the Research Agent conversation thread for `run_id`."""
    init_ui_session_state()
    st.session_state["chat_messages_by_run"][run_id] = []
    st.session_state["pending_new_search_by_run"].pop(run_id, None)


def clear_all_session_history() -> None:
    """Clear all completed runs, chat threads, and errors in the current browser session."""
    st.session_state["runs_history"] = []
    st.session_state["selected_run_id"] = None
    st.session_state["research_response"] = None
    st.session_state["research_error"] = None
    st.session_state["chat_messages_by_run"] = {}
    st.session_state["pending_new_search_by_run"] = {}


def export_run_json(response: GroundedResearchResponse) -> str:
    """Serialize a `GroundedResearchResponse` as formatted UTF-8 JSON."""
    return json.dumps(response.model_dump(mode="json"), indent=2, ensure_ascii=False)


def rows_to_csv(rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> str:
    """Convert a list of flat dictionaries to UTF-8 CSV text."""
    buf = io.StringIO()
    if not rows:
        cols = fieldnames or ["empty"]
        writer = csv.DictWriter(buf, fieldnames=cols)
        writer.writeheader()
        return buf.getvalue()
    cols = fieldnames or list(rows[0].keys())
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k, "") for k in cols})
    return buf.getvalue()


def build_sources_export_rows(response: GroundedResearchResponse) -> list[dict[str, Any]]:
    """Build exportable rows for normalized sources in `response`."""
    return [
        {
            "source_id": s.source_id,
            "title": s.title,
            "publisher": s.publisher,
            "source_type": s.source_type.value,
            "source_type_label": SOURCE_TYPE_LABELS[s.source_type],
            "authority_tier": s.authority_tier,
            "publication_date": s.publication_date or "Unspecified",
            "retrieval_date": s.retrieval_date,
            "geographic_scope": s.geographic_scope,
            "crop_applicability": "; ".join(s.crop_applicability),
            "duplicate_count": s.duplicate_count,
            "canonical_url": s.canonical_url,
        }
        for s in response.sources
    ]


def build_evidence_export_rows(response: GroundedResearchResponse) -> list[dict[str, Any]]:
    """Build exportable rows for retrieved evidence items in `response`."""
    src_map = {s.source_id: s for s in response.sources}
    rows: list[dict[str, Any]] = []
    for ev in response.evidence_items:
        src = src_map.get(ev.source_id)
        rows.append(
            {
                "evidence_id": ev.evidence_id,
                "source_id": ev.source_id,
                "source_title": src.title if src else "",
                "publisher": src.publisher if src else "",
                "canonical_url": src.canonical_url if src else "",
                "question_ids": ", ".join(ev.question_ids),
                "query_ids": ", ".join(ev.query_ids),
                "stance": ev.stance,
                "extracted_fact": ev.extracted_fact,
                "direct_snippet": ev.direct_snippet or "",
                "model_interpretation": ev.model_interpretation or "",
                "topic_tags": ", ".join(ev.topic_tags),
                "geographic_relevance": ev.geographic_relevance,
                "crop_stage_relevance": ev.crop_stage_relevance,
            }
        )
    return rows


def build_citation_mapping_rows(response: GroundedResearchResponse) -> list[dict[str, Any]]:
    """Build claim-to-citation mapping rows for CSV/JSON export."""
    src_map = {s.source_id: s for s in response.sources}
    rows: list[dict[str, Any]] = []
    for a in response.claim_assessments:
        all_sids = list(dict.fromkeys([*a.supporting_source_ids, *a.conflicting_source_ids]))
        if not all_sids:
            rows.append(
                {
                    "claim_id": a.claim_id,
                    "status": a.status.value,
                    "claim_statement": a.claim_statement,
                    "relation": "none",
                    "source_id": "",
                    "publisher": "",
                    "source_title": "",
                    "canonical_url": "",
                }
            )
            continue
        for sid in a.supporting_source_ids:
            src = src_map.get(sid)
            rows.append(
                {
                    "claim_id": a.claim_id,
                    "status": a.status.value,
                    "claim_statement": a.claim_statement,
                    "relation": "supports",
                    "source_id": sid,
                    "publisher": src.publisher if src else "",
                    "source_title": src.title if src else "",
                    "canonical_url": src.canonical_url if src else "",
                }
            )
        for sid in a.conflicting_source_ids:
            src = src_map.get(sid)
            rows.append(
                {
                    "claim_id": a.claim_id,
                    "status": a.status.value,
                    "claim_statement": a.claim_statement,
                    "relation": "conflicts_or_qualifies",
                    "source_id": sid,
                    "publisher": src.publisher if src else "",
                    "source_title": src.title if src else "",
                    "canonical_url": src.canonical_url if src else "",
                }
            )
    return rows
