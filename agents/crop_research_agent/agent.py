"""Official Google ADK-discoverable `root_agent` for `crop_research_agent`."""

from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent
from google.adk.tools.function_tool import FunctionTool

from agriculture_research.adk.chat_agent import CHAT_AGENT_SYSTEM_INSTRUCTION
from agriculture_research.config import get_settings
from agriculture_research.telemetry import flush_telemetry, get_metrics_recorder, init_telemetry

from .context import (
    explain_claim_assessment,
    get_citations_for_claim,
    get_run_summary,
    get_selected_run,
    get_source_details,
    list_available_runs,
    list_claims_by_status,
    list_conflicting_findings,
    list_missing_information,
    list_research_questions,
    list_search_queries,
    search_evidence,
    search_run_sources,
    select_research_run,
    sync_state_for_run,
)

ADK_DEV_UI_INSTRUCTION = (
    CHAT_AGENT_SYSTEM_INSTRUCTION + "\n\nShared-Run Selection Rules:\n"
    "- Use `list_available_runs`, `select_research_run`, and `get_selected_run` when the user "
    "asks to inspect or switch between completed Streamlit research runs.\n"
    "- Keep `selected_run_id` synchronized via those tools and never perform silent web searches."
)


def _before_agent_callback(callback_context: Any) -> None:
    """Initialize telemetry, sync shared-run session state, and record ADK chat turn metric."""
    settings = get_settings()
    init_telemetry(settings=settings)
    response, _ = sync_state_for_run(callback_context.state, increment_turn=True)
    get_metrics_recorder().record_agent_chat_turn(
        mode=response.mode_used,
        status="ok",
        duration_seconds=0.0,
        surface="api",
    )


def _after_agent_callback(callback_context: Any) -> None:
    """Flush OpenTelemetry spans and metrics after each ADK Dev UI turn."""
    _ = callback_context
    flush_telemetry()


ADK_TOOLS: list[FunctionTool] = [
    FunctionTool(func=list_available_runs),
    FunctionTool(func=select_research_run),
    FunctionTool(func=get_selected_run),
    FunctionTool(func=get_run_summary),
    FunctionTool(func=list_research_questions),
    FunctionTool(func=list_search_queries),
    FunctionTool(func=search_run_sources),
    FunctionTool(func=get_source_details),
    FunctionTool(func=search_evidence),
    FunctionTool(func=list_claims_by_status),
    FunctionTool(func=explain_claim_assessment),
    FunctionTool(func=list_conflicting_findings),
    FunctionTool(func=list_missing_information),
    FunctionTool(func=get_citations_for_claim),
]

root_agent = LlmAgent(
    name="crop_research_agent",
    model=get_settings().gemini_model,
    description=(
        "Evidence-grounded Crop Research Agent inspecting completed Streamlit research runs, "
        "sources, deterministic claim verifications, conflicts, and missing local measurements."
    ),
    instruction=ADK_DEV_UI_INSTRUCTION,
    tools=list(ADK_TOOLS),
    before_agent_callback=_before_agent_callback,
    after_agent_callback=_after_agent_callback,
)
