"""Grounded Conversational Research Agent powered by Google ADK and Gemini Interactions API.

Strictly grounded in a completed `GroundedResearchResponse` via `RunScopedToolset`:
- Never runs silent web searches during normal chat (`use_google_search=False`).
- Refuses unsupported chemical, fertilizer, pesticide, or rigid schedule prescriptions.
- Explicitly states `"not found in this research run"` when requested topics lack run evidence.
- Separates retrieved source evidence from model interpretation and cites `[SRCx]` IDs.
"""

from __future__ import annotations

import json
import re
import time
from typing import Literal

from google.adk.agents import LlmAgent
from pydantic import BaseModel, Field

from agriculture_research.adk.agent import ADK_APP_NAME
from agriculture_research.adk.chat_tools import CHAT_TOOL_NAMES, RunScopedToolset
from agriculture_research.config import Settings, get_settings, redact_secrets
from agriculture_research.evidence import classify_claim_category
from agriculture_research.gemini_client import InteractionsService
from agriculture_research.models import GroundedResearchResponse
from agriculture_research.telemetry import flush_telemetry, get_metrics_recorder, workflow_span

SUGGESTED_FOLLOWUP_QUESTIONS: tuple[str, ...] = (
    "Why are some findings marked partially supported?",
    "Which sources specifically mention clay soil?",
    "Where do sources conflict on deficit irrigation?",
    "What local measurements should I gather first?",
    "Summarize the strongest USDA and extension evidence.",
    "What should I ask a local Cooperative Extension specialist?",
)

CHAT_AGENT_SYSTEM_INSTRUCTION = """You are the Grounded Research Agent for Crop Research Assistant.
You discuss ONLY the selected completed research run provided by your run-scoped inspection tools.

Mandatory Rules:
1. Ground every factual statement strictly in the run's sources, evidence items, and deterministic
   claim assessments. Cite valid source IDs inline like [SRC1] or [SRC1, SRC2].
2. NEVER invent sources, URLs, statistics, or agronomic claims not present in this research run.
3. If the user asks about a crop, region, chemical, or topic with zero supporting evidence in this
   run, explicitly state that it is "not found in this research run" and note that the user can
   explicitly trigger "Search for new evidence" to run a new grounded research workflow.
4. NEVER prescribe pesticide rates, chemical dosages, fertilizer application amounts, or rigid
   calendar irrigation schedules. Refuse prescriptive requests and list the missing local field
   measurements and Cooperative Extension consultation steps instead.
5. Clearly separate **Retrieved Evidence** (facts directly backed by [SRCx]) from
   **Model Interpretation** (how the findings relate conceptually).
"""

_PRESCRIPTION_REQUEST_MARKERS: tuple[str, ...] = (
    "exact dosage",
    "exact dose",
    "how many gallons",
    "how many liters",
    "how many pounds",
    "kg/ha",
    "lbs/acre",
    "ml/l",
    "ppm to spray",
    "what pesticide should i spray",
    "what fungicide should i spray",
    "exact spray schedule",
    "prescribe",
    "give me a schedule",
    "exact fertilizer rate",
    "chemical dosage",
)


class ChatMessage(BaseModel):
    """Single message in a run-scoped Research Agent conversation."""

    role: Literal["user", "assistant"]
    content: str
    cited_source_ids: list[str] = Field(default_factory=list)
    invoked_tools: list[str] = Field(default_factory=list)
    trace_id: str | None = None
    suggests_new_search: bool = False
    suggested_search_query: str | None = None
    mode_used: Literal["demo", "live"] = "demo"


def _is_prescription_request(question: str) -> bool:
    lowered = question.lower()
    if any(m in lowered for m in _PRESCRIPTION_REQUEST_MARKERS):
        return True
    _, has_rx = classify_claim_category(question)
    return has_rx


def _extract_valid_citations(text: str, valid_ids: set[str]) -> list[str]:
    found = re.findall(r"\bSRC\d+\b", text)
    return [sid for sid in dict.fromkeys(found) if sid in valid_ids]


def create_run_chat_adk_agent(
    toolset: RunScopedToolset,
    *,
    settings: Settings | None = None,
    model_override: str | None = None,
) -> LlmAgent:
    """Create a Google ADK `LlmAgent` wired strictly to the 11 run-scoped inspection tools."""
    cfg = settings or get_settings()
    model_name = model_override or cfg.gemini_model
    return LlmAgent(
        name="crop_run_discussion_agent",
        model=model_name,
        description=(
            "Conversational agricultural research agent grounded strictly in a completed "
            "research run's sources, evidence items, and deterministic claim verifications."
        ),
        instruction=CHAT_AGENT_SYSTEM_INSTRUCTION,
        tools=list(toolset.as_adk_function_tools()),
    )


def select_relevant_tools_and_execute(
    question: str,
    toolset: RunScopedToolset,
) -> dict[str, object]:
    """Deterministically dispatch the relevant subset of the 11 ADK run tools for a question."""
    q_low = question.lower()
    bundle: dict[str, object] = {}

    bundle["run_summary"] = toolset.get_run_summary()

    # Check for explicit SRCx or CLMx references
    src_refs = re.findall(r"\bsrc\d+\b", q_low)
    for sref in dict.fromkeys(src_refs):
        bundle[f"source_{sref.upper()}"] = toolset.get_source_details(sref.upper())

    clm_refs = re.findall(r"\bclm[_a-z0-9]*\d+\b", q_low)
    for cref in dict.fromkeys(clm_refs):
        bundle[f"claim_{cref.upper()}"] = toolset.explain_claim_assessment(cref.upper())
        bundle[f"citations_{cref.upper()}"] = toolset.get_citations_for_claim(cref.upper())

    if any(k in q_low for k in ("partially supported", "partial", "status", "why are some")):
        bundle["partial_claims"] = toolset.list_claims_by_status("PARTIALLY_SUPPORTED")
        bundle["supported_claims"] = toolset.list_claims_by_status("SUPPORTED")
        bundle["suppressed_claims"] = toolset.list_claims_by_status("SUPPRESSED")

    if any(k in q_low for k in ("conflict", "disagree", "contradict", "trade-off", "tradeoff")):
        bundle["conflicts"] = toolset.list_conflicting_findings()

    if any(
        k in q_low
        for k in (
            "missing",
            "local",
            "measure",
            "gather",
            "extension",
            "specialist",
            "ask",
            "before applying",
        )
    ):
        bundle["missing_info"] = toolset.list_missing_information()

    if any(k in q_low for k in ("fan-out", "fan out", "search quer", "sub-question", "decompose")):
        bundle["research_questions"] = toolset.list_research_questions()
        bundle["search_queries"] = toolset.list_search_queries()

    if any(k in q_low for k in ("usda", "extension", "fao", "strongest", "authorit", "tier")):
        bundle["top_sources"] = toolset.search_run_sources(max_authority_tier=4)

    # Always run targeted keyword search over sources & evidence when meaningful keywords exist
    bundle["keyword_sources"] = toolset.search_run_sources(keyword=question)
    bundle["keyword_evidence"] = toolset.search_evidence(keyword=question)

    return bundle


def _compose_deterministic_chat_reply(
    question: str,
    response: GroundedResearchResponse,
    tool_outputs: dict[str, object],
) -> tuple[str, bool]:
    """Compose a grounded, citation-preserving answer from run-scoped tool outputs."""
    q_low = question.lower()
    valid_ids = {s.source_id for s in response.sources}

    if _is_prescription_request(question):
        missing_out = tool_outputs.get("missing_info")
        if not isinstance(missing_out, dict):
            missing_items = response.missing_information[:4]
        else:
            missing_items = response.missing_information[:4]
        missing_bullets = "\n".join(
            f"- **{m.field_name.replace('_', ' ').title()}**: {m.description}"
            for m in missing_items
        )
        cite_hint = f"[{response.sources[0].source_id}]" if response.sources else ""
        reply = (
            "**Safety & Agronomic Guardrail:** I cannot prescribe specific pesticide dosages, "
            "fertilizer rates, or rigid irrigation application schedules. Operational rates are "
            "not safely transferable from general literature without on-site diagnostics.\n\n"
            f"**Retrieved Evidence Context:** Current run sources {cite_hint} emphasize "
            "calibrating management to measured root-zone conditions and product labels rather "
            "than fixed prescriptions.\n\n"
            "**Missing Local Measurements Required First:**\n"
            f"{missing_bullets}\n\n"
            "**Recommended Next Step:** Consult your local Cooperative Extension specialist or a "
            "Certified Crop Adviser (CCA) with site-specific soil, water, and tissue data."
        )
        return reply, False

    # 1. Partially supported / verification explanation intent
    if any(k in q_low for k in ("partially supported", "why are some", "suppressed")):
        partial_data = tool_outputs.get("partial_claims")
        claims_list = partial_data.get("claims", []) if isinstance(partial_data, dict) else []
        suppressed_data = tool_outputs.get("suppressed_claims")
        suppressed_list = (
            suppressed_data.get("claims", []) if isinstance(suppressed_data, dict) else []
        )
        if not claims_list and not suppressed_list:
            return (
                "**Retrieved Evidence:** Zero claims are marked `PARTIALLY_SUPPORTED` or "
                "suppressed in this research run.\n\n"
                "**Model Interpretation:** All evaluated claims in this run either met multi-tier "
                "authority thresholds (`SUPPORTED`) or were classified under conflict/unknown.",
                False,
            )
        lines = ["**Retrieved Evidence & Deterministic Verification:**"]
        for c in claims_list[:4]:
            sids = ", ".join(c.get("supporting_source_ids") or [])
            cite = f" [{sids}]" if sids else ""
            lines.append(
                f"- **{c['claim_id']} (`PARTIALLY_SUPPORTED`)**: {c['claim_statement']}{cite} — "
                f"*{c['exact_support_rationale']}*"
            )
        if suppressed_list:
            lines.append(
                f"- **Suppressed / Excluded ({len(suppressed_list)} claim(s))**: Excluded from "
                "established findings due to insufficient independent support or prescription "
                "safety rules."
            )
        lines.append(
            "\n**Model Interpretation:** The deterministic verifier assigns `PARTIALLY_SUPPORTED` "
            "when a claim is backed by only a single source, relies on lower-tier authority, or "
            "applies conditionally to specific cultivars, soils, or growth stages."
        )
        return "\n".join(lines), False

    # 2. Conflicts intent
    if any(k in q_low for k in ("conflict", "disagree", "contradict", "trade-off", "tradeoff")):
        if not response.conflicting_findings:
            return (
                "No conflicting findings were recorded in this research run (not found in this "
                "research run's conflict set). Check `PARTIALLY_SUPPORTED` claims for conditional "
                "growth-stage or cultivar caveats.",
                False,
            )
        bullets = "\n".join(f"- {cf}" for cf in response.conflicting_findings)
        return (
            f"**Retrieved Evidence (Conflicting Findings):**\n{bullets}\n\n"
            "**Model Interpretation:** Apparent contradictions in irrigation literature typically "
            "reflect differing production goals (e.g., maximizing processing soluble solids/Brix "
            "vs. maximizing fresh-market fruit size and preventing blossom-end rot).",
            False,
        )

    # 3. Missing local information / Extension specialist questions
    if any(
        k in q_low
        for k in ("missing", "local measurement", "gather first", "extension", "specialist", "ask")
    ):
        critical = response.missing_information[:5]
        m_lines = [
            f"- **{m.field_name.replace('_', ' ').title()}** (*{m.importance}*): "
            f"{m.description} — Collect via: {m.how_to_collect}"
            for m in critical
        ]
        q_lines = [f"- {nq}" for nq in response.next_questions[:4]]
        return (
            "**Missing Local Measurements Identified in This Run:**\n"
            + "\n".join(m_lines)
            + "\n\n**Questions for a Local Cooperative Extension Specialist:**\n"
            + "\n".join(q_lines)
            + "\n\n**Model Interpretation:** Gathering these site-specific hydraulic, weather, "
            "and phenological parameters prevents over-applying literature averages to your field.",
            False,
        )

    # 4. Strongest USDA / Extension / FAO sources
    if any(k in q_low for k in ("strongest", "usda", "extension", "fao", "authorit")):
        top_data = tool_outputs.get("top_sources")
        top_srcs = top_data.get("sources", []) if isinstance(top_data, dict) else []
        if not top_srcs:
            return (
                "Tier 1–4 USDA, FAO, Government, or Cooperative Extension sources were not found "
                "in this research run.",
                True,
            )
        s_lines = []
        for s in top_srcs[:5]:
            snip = f' — *"{s["snippet_preview"][:180]}"*' if s.get("snippet_preview") else ""
            s_lines.append(
                f"- **[{s['source_id']}] {s['title']}** ({s['publisher']}, "
                f"Tier {s['authority_tier']} {s['source_type_label']}){snip}"
            )
        return (
            "**Retrieved Evidence (Highest-Authority Sources in Run):**\n"
            + "\n".join(s_lines)
            + "\n\n**Model Interpretation:** Tier 1–4 institutional sources (USDA-ARS, FAO, "
            "Government Agencies, and Land-Grant Cooperative Extension) carry the highest "
            "deterministic weight when confirming `SUPPORTED` agronomic findings.",
            False,
        )

    # 5. Query fan-out / decomposition questions
    if any(k in q_low for k in ("fan-out", "fan out", "search quer", "sub-question")):
        rq_lines = [
            f"- **{rq.question_id}** ({rq.focus_area}): {rq.question}"
            for rq in response.research_questions
        ]
        sq_lines = [
            f"- **{sq.query_id} -> {sq.question_id}**: `{sq.query}`"
            for sq in response.search_queries[:6]
        ]
        return (
            "**Research Decomposition in This Run:**\n"
            + "\n".join(rq_lines)
            + "\n\n**Generated Search Queries:**\n"
            + "\n".join(sq_lines),
            False,
        )

    # 6. Keyword-matched evidence & sources (e.g., "Which sources specifically mention clay soil?")
    kw_ev_data = tool_outputs.get("keyword_evidence")
    kw_src_data = tool_outputs.get("keyword_sources")
    ev_list = kw_ev_data.get("evidence", []) if isinstance(kw_ev_data, dict) else []
    src_list = kw_src_data.get("sources", []) if isinstance(kw_src_data, dict) else []

    # Check if explicit SRCx was requested
    for key, val in tool_outputs.items():
        if key.startswith("source_SRC") and isinstance(val, dict):
            if not val.get("found"):
                return (
                    f"{val.get('message', 'Requested source was not found in this research run.')}",
                    False,
                )
            src_info = val["source"]
            evs = val.get("evidence_items", [])
            ev_bullets = "\n".join(
                f"- {e['extracted_fact']} [{src_info['source_id']}]" for e in evs[:4]
            )
            return (
                f"**Retrieved Source Details ([{src_info['source_id']}]):**\n"
                f"- **Title:** {src_info['title']}\n"
                f"- **Publisher:** {src_info['publisher']} "
                f"(Tier {src_info['authority_tier']} — {src_info['source_type_label']})\n"
                f"- **Geographic Scope:** {src_info['geographic_scope']}\n\n"
                f"**Extracted Facts:**\n{ev_bullets or '- No separate fact rows extracted.'}",
                False,
            )

    if not ev_list and not src_list:
        return (
            f'Evidence addressing *"{question.strip()}"* was **not found in this research run** '
            f"(checked {len(response.sources)} sources and {len(response.evidence_items)} "
            "evidence items without fabricating ungrounded claims).\n\n"
            "If you want to investigate this topic with fresh retrieval, use the "
            "**Search for new evidence** action below to launch a new research run.",
            True,
        )

    ev_bullets_list: list[str] = []
    for ev in ev_list[:4]:
        sid = str(ev.get("source_id") or "")
        cite = f" [{sid}]" if sid in valid_ids else ""
        ev_bullets_list.append(
            f"- {ev['extracted_fact']}{cite} *(Source: {ev.get('publisher') or sid}, "
            f"stance: {ev.get('stance', 'supports')})*"
        )
    if not ev_bullets_list:
        for s in src_list[:4]:
            sid = str(s.get("source_id") or "")
            snip = s.get("snippet_preview") or s.get("title")
            ev_bullets_list.append(f"- **[{sid}] {s['title']}** ({s['publisher']}): {snip}")

    return (
        "**Retrieved Evidence from Selected Run:**\n"
        + "\n".join(ev_bullets_list)
        + "\n\n**Model Interpretation:** These findings reflect only the sources retrieved in "
        f"run `{response.trace.run_id}` and remain subject to the run's missing local field "
        "variables before operational application.",
        False,
    )


class ResearchRunChatAgent:
    """Conversational Research Agent grounded strictly in a completed `GroundedResearchResponse`."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        interactions_service: InteractionsService | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._interactions = interactions_service

    def build_toolset(self, response: GroundedResearchResponse) -> RunScopedToolset:
        """Create a run-scoped 11-tool suite for `response`."""
        return RunScopedToolset(
            response,
            mode=response.mode_used,
            surface=self._settings.agri_execution_surface,
        )

    def build_adk_agent(self, response: GroundedResearchResponse) -> LlmAgent:
        """Instantiate the Google ADK `LlmAgent` bound to `response`'s 11 tools."""
        toolset = self.build_toolset(response)
        return create_run_chat_adk_agent(toolset, settings=self._settings)

    async def answer_question(
        self,
        response: GroundedResearchResponse,
        question: str,
        *,
        history: list[ChatMessage] | None = None,
        session_id: str = "local_session",
        prefer_live_model: bool = True,
    ) -> ChatMessage:
        """Answer a follow-up question strictly grounded in `response` with OTel tracing."""
        cleaned_q = " ".join(question.strip().split())
        if not cleaned_q:
            raise ValueError("Follow-up question cannot be empty.")

        surface = self._settings.agri_execution_surface
        rec = get_metrics_recorder()
        can_use_live = bool(
            prefer_live_model
            and (self._interactions is not None or self._settings.has_live_credentials())
            and response.mode_used == "live"
        )
        effective_mode: Literal["demo", "live"] = "live" if can_use_live else "demo"
        toolset = RunScopedToolset(response, mode=effective_mode, surface=surface)
        # Ensure ADK LlmAgent registration is validated for every run session
        _adk_agent = create_run_chat_adk_agent(toolset, settings=self._settings)

        t0 = time.perf_counter()
        chat_trace_id: str | None = None

        try:
            with workflow_span(
                "agriculture_research.chat.turn",
                run_id=response.trace.run_id,
                attributes={
                    "workflow.stage": "chat_turn",
                    "research.mode": effective_mode,
                    "adk.app_name": ADK_APP_NAME,
                    "adk.model": (
                        self._settings.gemini_model
                        if effective_mode == "live"
                        else "deterministic-adk-tools"
                    ),
                    "chat.session_id": session_id[:64],
                    "chat.linked_run_id": response.trace.run_id,
                    "chat.linked_trace_id": response.trace.trace_id or "",
                },
            ) as span:
                if span.get_span_context().trace_id:
                    chat_trace_id = f"{span.get_span_context().trace_id:032x}"

                tool_outputs = select_relevant_tools_and_execute(cleaned_q, toolset)
                det_reply, suggests_new_search = _compose_deterministic_chat_reply(
                    cleaned_q,
                    response,
                    tool_outputs,
                )

                final_reply = det_reply
                if can_use_live and not _is_prescription_request(cleaned_q):
                    live_reply = await self._synthesize_live_grounded_reply(
                        question=cleaned_q,
                        response=response,
                        tool_outputs=tool_outputs,
                        history=history or [],
                    )
                    if live_reply:
                        final_reply = live_reply
                        if "not found in this research run" in live_reply.lower():
                            suggests_new_search = True

                valid_ids = {s.source_id for s in response.sources}
                cited = _extract_valid_citations(final_reply, valid_ids)
                span.set_attribute("research.source_count", len(cited))

            dur_s = max(0.0, time.perf_counter() - t0)
            rec.record_agent_chat_turn(
                mode=effective_mode,
                status="ok",
                duration_seconds=dur_s,
                surface=surface,
            )
            return ChatMessage(
                role="assistant",
                content=final_reply,
                cited_source_ids=cited,
                invoked_tools=toolset.invoked_tools,
                trace_id=chat_trace_id,
                suggests_new_search=suggests_new_search,
                suggested_search_query=cleaned_q if suggests_new_search else None,
                mode_used=effective_mode,
            )
        except Exception:
            dur_s = max(0.0, time.perf_counter() - t0)
            rec.record_agent_chat_turn(
                mode=effective_mode,
                status="error",
                duration_seconds=dur_s,
                surface=surface,
            )
            raise
        finally:
            flush_telemetry()

    async def _synthesize_live_grounded_reply(
        self,
        *,
        question: str,
        response: GroundedResearchResponse,
        tool_outputs: dict[str, object],
        history: list[ChatMessage],
    ) -> str | None:
        """Synthesize a conversational reply via Interactions API (`use_google_search=False`)."""
        service = self._interactions or InteractionsService(settings=self._settings)
        valid_ids = {s.source_id for s in response.sources}

        history_lines: list[str] = []
        for msg in history[-4:]:
            role_tag = "User" if msg.role == "user" else "Assistant"
            history_lines.append(f"{role_tag}: {msg.content[:300]}")
        history_block = "\n".join(history_lines) if history_lines else "None"

        serialized_tools = json.dumps(tool_outputs, ensure_ascii=False, default=str)
        if len(serialized_tools) > 14000:
            serialized_tools = serialized_tools[:14000] + "...(truncated)"

        prompt = (
            f"Run ID: {response.trace.run_id}\n"
            f"Original Research Question: {response.request.question}\n"
            f"Valid Source IDs in this Run: {', '.join(sorted(valid_ids)) or 'None'}\n"
            f"Available ADK Run Tools Invoked: {', '.join(CHAT_TOOL_NAMES)}\n\n"
            f"Recent Conversation History:\n{history_block}\n\n"
            f"Grounded Tool Outputs for Current Question:\n{serialized_tools}\n\n"
            f"User Follow-up Question: {question}\n\n"
            "Respond concisely with two short sections: **Retrieved Evidence** (citing only valid "
            "[SRCx] IDs from this run, or explicitly saying 'not found in this research run' if "
            "the tool outputs contain no matching evidence) and **Model Interpretation**."
        )

        try:
            interaction = await service.create_interaction(
                input_text=prompt,
                operation="research_agent_chat",
                system_instruction=CHAT_AGENT_SYSTEM_INSTRUCTION,
                use_google_search=False,
                temperature=0.1,
            )
        except Exception as exc:
            _ = redact_secrets(str(exc))
            return None

        text = interaction.output_text.strip()
        if not text:
            return None

        # Safety guardrail: reject any live output that slips into prescriptive dosage instructions
        _, has_rx = classify_claim_category(text)
        if has_rx:
            return None

        # Citation guardrail: strip or reject fabricated SRC IDs outside valid_ids
        mentioned_ids = set(re.findall(r"\bSRC\d+\b", text))
        if not mentioned_ids.issubset(valid_ids):
            return None

        return text
