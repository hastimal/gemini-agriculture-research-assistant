"""Shared-run state synchronization and 14 typed tools for the ADK Dev UI `crop_research_agent`."""

from __future__ import annotations

from typing import Any

from google.adk.tools import ToolContext

from agriculture_research.adk.chat_tools import RunScopedToolset
from agriculture_research.models import GroundedResearchResponse, compute_run_kpis
from agriculture_research.run_store import SharedRunStore

ADK_STATE_KEYS: tuple[str, ...] = (
    "selected_run_id",
    "selected_trace_id",
    "selected_run_mode",
    "selected_run_timestamp",
    "available_run_count",
    "research_question_count",
    "query_count",
    "source_count",
    "evidence_count",
    "claim_count",
    "supported_claim_count",
    "partially_supported_claim_count",
    "conflicting_claim_count",
    "unknown_claim_count",
    "conversation_turn_count",
)


def build_state_metadata(
    response: GroundedResearchResponse,
    *,
    available_run_count: int,
    conversation_turn_count: int = 0,
) -> dict[str, Any]:
    """Build strictly bounded, secret-free ADK session state metadata for `response`."""
    kpis = compute_run_kpis(response)
    return {
        "selected_run_id": response.trace.run_id,
        "selected_trace_id": response.trace.trace_id or "",
        "selected_run_mode": response.mode_used,
        "selected_run_timestamp": response.trace.started_at,
        "available_run_count": available_run_count,
        "research_question_count": kpis.research_questions,
        "query_count": kpis.search_queries,
        "source_count": kpis.sources_deduplicated,
        "evidence_count": kpis.evidence_items,
        "claim_count": kpis.claims_total,
        "supported_claim_count": kpis.supported_claims,
        "partially_supported_claim_count": kpis.partially_supported_claims,
        "conflicting_claim_count": kpis.conflicting_claims,
        "unknown_claim_count": kpis.unknown_claims,
        "conversation_turn_count": conversation_turn_count,
    }


def sync_state_for_run(
    state: Any,
    *,
    requested_run_id: str | None = None,
    store: SharedRunStore | None = None,
    increment_turn: bool = False,
) -> tuple[GroundedResearchResponse, str]:
    """Load the requested or latest run from `SharedRunStore` and update ADK session state."""
    run_store = store or SharedRunStore()
    current_id = requested_run_id or (
        str(state.get("selected_run_id") or "").strip() if state is not None else ""
    )
    response, origin = run_store.load_run(run_id=current_id or None)
    available_cnt = len(run_store.list_runs())
    prev_turns = int(state.get("conversation_turn_count") or 0) if state is not None else 0
    next_turns = prev_turns + 1 if increment_turn else prev_turns

    if state is not None:
        meta = build_state_metadata(
            response,
            available_run_count=available_cnt,
            conversation_turn_count=next_turns,
        )
        for k, v in meta.items():
            state[k] = v

    return response, origin


def _toolset_from_context(tool_context: ToolContext | None) -> RunScopedToolset:
    state = tool_context.state if tool_context is not None else None
    response, _ = sync_state_for_run(state)
    return RunScopedToolset(response, mode=response.mode_used, surface="api")


def list_available_runs(tool_context: ToolContext | None = None) -> dict[str, Any]:
    """List completed research runs exported by Streamlit and available for inspection."""
    store = SharedRunStore()
    runs = store.list_runs()
    if tool_context is not None:
        tool_context.state["available_run_count"] = len(runs)
    return {
        "count": len(runs),
        "runs": runs,
    }


def select_research_run(
    run_id: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Switch the active research run in ADK session state to `run_id`."""
    store = SharedRunStore()
    snap, origin = store.load_snapshot(run_id=run_id.strip())
    if snap is None:
        return {
            "selected": False,
            "run_id": run_id,
            "reason": origin,
            "message": f"Research run '{run_id}' was not found or is invalid.",
        }
    response = snap.to_response()
    if tool_context is not None:
        prev_turns = int(tool_context.state.get("conversation_turn_count") or 0)
        meta = build_state_metadata(
            response,
            available_run_count=len(store.list_runs()),
            conversation_turn_count=prev_turns,
        )
        for k, v in meta.items():
            tool_context.state[k] = v
    return {
        "selected": True,
        "run_id": response.trace.run_id,
        "trace_id": response.trace.trace_id,
        "mode_used": response.mode_used,
        "question": response.request.question,
    }


def get_selected_run(tool_context: ToolContext | None = None) -> dict[str, Any]:
    """Return metadata and KPI counts for the currently selected research run."""
    state = tool_context.state if tool_context is not None else None
    response, origin = sync_state_for_run(state)
    kpis = compute_run_kpis(response)
    return {
        "run_id": response.trace.run_id,
        "trace_id": response.trace.trace_id,
        "origin": origin,
        "mode_used": response.mode_used,
        "question": response.request.question,
        "kpis": kpis.model_dump(),
    }


def get_run_summary(tool_context: ToolContext | None = None) -> dict[str, Any]:
    """Return run metadata, extracted context, KPIs, executive summary, and findings."""
    return _toolset_from_context(tool_context).get_run_summary()


def list_research_questions(tool_context: ToolContext | None = None) -> dict[str, Any]:
    """List all decomposed research sub-questions and priorities from the selected run."""
    return _toolset_from_context(tool_context).list_research_questions()


def list_search_queries(
    question_id: str = "",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """List generated search queries and their fan-out execution telemetry."""
    return _toolset_from_context(tool_context).list_search_queries(question_id=question_id)


def search_run_sources(
    keyword: str = "",
    source_type: str = "",
    max_authority_tier: int = 8,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Search and rank normalized sources in the selected run by keyword, type, or tier."""
    return _toolset_from_context(tool_context).search_run_sources(
        keyword=keyword,
        source_type=source_type,
        max_authority_tier=max_authority_tier,
    )


def get_source_details(
    source_id: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Return full metadata, snippets, and linked evidence items for a specific source ID."""
    return _toolset_from_context(tool_context).get_source_details(source_id=source_id)


def search_evidence(
    keyword: str = "",
    question_id: str = "",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Search retrieved evidence facts and direct snippets (separated from synthesis)."""
    return _toolset_from_context(tool_context).search_evidence(
        keyword=keyword,
        question_id=question_id,
    )


def list_claims_by_status(
    status: str = "",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """List evaluated claims filtered by verification status or `SUPPRESSED`."""
    return _toolset_from_context(tool_context).list_claims_by_status(status=status)


def explain_claim_assessment(
    claim_id_or_keyword: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Return detailed deterministic verification rationale for a claim ID or keyword."""
    return _toolset_from_context(tool_context).explain_claim_assessment(
        claim_id_or_keyword=claim_id_or_keyword
    )


def list_conflicting_findings(tool_context: ToolContext | None = None) -> dict[str, Any]:
    """List conflicting or trade-off findings and their opposing source citations."""
    return _toolset_from_context(tool_context).list_conflicting_findings()


def list_missing_information(tool_context: ToolContext | None = None) -> dict[str, Any]:
    """List missing local field measurements and professional consultation items."""
    return _toolset_from_context(tool_context).list_missing_information()


def get_citations_for_claim(
    claim_id: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Return full source records and snippets cited for a specific claim ID."""
    return _toolset_from_context(tool_context).get_citations_for_claim(claim_id=claim_id)
