"""Tab 5: Research Agent — Grounded Google ADK conversational chat over completed runs."""

from __future__ import annotations

import asyncio
from typing import Literal

import streamlit as st

from agriculture_research.adk import (
    SUGGESTED_FOLLOWUP_QUESTIONS,
    ChatMessage,
    CropResearchAgent,
    ResearchRunChatAgent,
)
from agriculture_research.config import Settings, redact_secrets
from agriculture_research.models import CropResearchRequest, GroundedResearchResponse
from agriculture_research.tempo_client import build_grafana_exact_trace_url
from agriculture_research.ui.layout import render_empty_tab_state
from agriculture_research.ui.state import (
    append_chat_message,
    get_chat_history_for_run,
    register_completed_run,
    reset_chat_for_run,
)


def _submit_chat_question(
    *,
    settings: Settings,
    selected_run: GroundedResearchResponse,
    question: str,
) -> None:
    run_id = selected_run.trace.run_id
    history = get_chat_history_for_run(run_id)
    user_msg = ChatMessage(role="user", content=question, mode_used=selected_run.mode_used)
    append_chat_message(run_id, user_msg)

    chat_agent = ResearchRunChatAgent(settings=settings)
    reply = asyncio.run(
        chat_agent.answer_question(
            selected_run,
            question,
            history=history,
            session_id=str(st.session_state.get("ui_session_id") or "local_ui"),
            prefer_live_model=(
                selected_run.mode_used == "live" and settings.has_live_credentials()
            ),
        )
    )
    append_chat_message(run_id, reply)
    if reply.suggests_new_search and reply.suggested_search_query:
        st.session_state["pending_new_search_by_run"][run_id] = reply.suggested_search_query


def render_chat_tab(
    *,
    settings: Settings,
    selected_run: GroundedResearchResponse | None,
) -> None:
    """Render the Grounded Research Agent conversational interface."""
    if selected_run is None:
        render_empty_tab_state(
            "Research Agent (Google ADK)",
            "Complete a research run first so the Google ADK Research Agent can answer "
            "follow-up questions strictly grounded in that run's verified sources and claims.",
        )
        return

    run_id = selected_run.trace.run_id
    src_map = {s.source_id: s for s in selected_run.sources}
    grafana_base = settings.grafana_url.rstrip("/")
    adk_base = settings.adk_dev_ui_url.rstrip("/")

    top1, top2 = st.columns([8, 2])
    with top1:
        st.markdown(
            f"**Grounded in Run `{run_id}`** · `{len(selected_run.sources)}` normalized sources · "
            f"`{len(selected_run.evidence_items)}` evidence items · "
            f"`{len(selected_run.claim_assessments)}` verified claims · "
            "No silent web searches in normal chat."
        )
    with top2:
        if st.button("↺ Reset Chat", width="stretch", key=f"reset_chat_{run_id}"):
            reset_chat_for_run(run_id)
            st.rerun()

    st.caption(
        f"🤖 **Google ADK Dev UI (`crop_research_agent`):** "
        f"[Open Agent in ADK Dev UI]({adk_base}) · "
        f"[Inspect session state]({adk_base}) *(State tab)* · "
        f"[View agent events]({adk_base}) *(Events tab)* · "
        f"[Open evaluations]({adk_base}) *(Eval tab)*"
    )

    # Suggested Follow-Up Prompts
    st.caption("Suggested follow-up questions (click to ask):")
    sug_cols = st.columns(3)
    triggered_prompt: str | None = None
    for idx, prompt_text in enumerate(SUGGESTED_FOLLOWUP_QUESTIONS):
        with sug_cols[idx % 3]:
            if st.button(
                prompt_text,
                width="stretch",
                key=f"sug_q_{run_id}_{idx}",
            ):
                triggered_prompt = prompt_text

    # Render Message History
    history = get_chat_history_for_run(run_id)
    if not history:
        with st.container(border=True):
            st.caption(
                "Ask a question below or pick a suggested prompt above. Every answer invokes "
                "typed Google ADK run-inspection tools (`search_evidence`, "
                "`list_claims_by_status`, `search_run_sources`, `list_missing_information`, etc.) "
                "and emits an OpenTelemetry `agriculture_research.chat.turn` trace."
            )

    for msg in history:
        with st.chat_message(msg.role):
            st.markdown(msg.content)
            if msg.role == "assistant":
                meta_parts: list[str] = []
                if msg.invoked_tools:
                    tools_fmt = ", ".join(f"`{t}`" for t in dict.fromkeys(msg.invoked_tools))
                    meta_parts.append(f"ADK tools: {tools_fmt}")
                if msg.trace_id:
                    t_link = build_grafana_exact_trace_url(grafana_base, msg.trace_id)
                    meta_parts.append(f"Chat Trace: [`{msg.trace_id[:12]}…`]({t_link})")
                if meta_parts:
                    st.caption(" · ".join(meta_parts))

                if msg.cited_source_ids:
                    with st.expander(
                        f"📚 Cited Sources in Reply ({len(msg.cited_source_ids)})",
                        expanded=False,
                    ):
                        for sid in msg.cited_source_ids:
                            s = src_map.get(sid)
                            if s:
                                st.markdown(
                                    f"- **[{sid}]** [{s.title}]({s.canonical_url}) — "
                                    f"*{s.publisher}* (Tier {s.authority_tier})"
                                )
                elif msg.suggests_new_search and msg.suggested_search_query:
                    st.session_state["pending_new_search_by_run"][run_id] = (
                        msg.suggested_search_query
                    )

    # Explicit Confirmation-Gated "Search for New Evidence" Action
    pending_q = st.session_state.get("pending_new_search_by_run", {}).get(run_id)
    with st.expander(
        "🌐 Need evidence beyond this run? Launch a New Grounded Research Run",
        expanded=bool(pending_q),
    ):
        st.caption(
            "Normal chat never performs hidden web searches. Confirm below only if you want to "
            "execute a brand-new 7-stage grounded research run and select it."
        )
        new_q_val = st.text_input(
            "New Research Question to Retrieve & Verify",
            value=pending_q or "",
            placeholder="Enter a new crop or management question to run through full retrieval…",
            key=f"new_evidence_query_{run_id}",
        )
        confirm_checked = st.checkbox(
            "Confirm starting a new research run (preserves current run in session selector)",
            value=False,
            key=f"confirm_new_search_{run_id}",
        )
        if st.button(
            "🔎 Search for New Evidence (Create New Run)",
            disabled=not (confirm_checked and len(new_q_val.strip()) >= 5),
            key=f"exec_new_search_btn_{run_id}",
        ):
            try:
                req_mode: Literal["demo", "live"] = selected_run.mode_used
                new_req = CropResearchRequest(
                    question=new_q_val.strip(),
                    context_overrides=selected_run.request.context_overrides,
                    mode=req_mode,
                    max_questions=settings.agri_max_research_questions,
                    session_id=str(st.session_state.get("ui_session_id") or ""),
                )
                orchestrator = CropResearchAgent(settings=settings)
                new_result = asyncio.run(orchestrator.research(new_req))
                st.session_state["pending_new_search_by_run"].pop(run_id, None)
                register_completed_run(new_result)
                st.rerun()
            except Exception as exc:
                st.error(f"New evidence run failed safely: {redact_secrets(str(exc))}")

    typed_input = st.chat_input(
        "Ask a grounded question about this run's sources, claims, conflicts, or gaps…",
        key=f"chat_input_{run_id}",
    )
    chosen_question = triggered_prompt or typed_input
    if chosen_question:
        try:
            _submit_chat_question(
                settings=settings,
                selected_run=selected_run,
                question=chosen_question,
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Research Agent turn failed safely: {redact_secrets(str(exc))}")
