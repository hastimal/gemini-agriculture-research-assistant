"""Tests for Grounded Research Agent (Google ADK + Gemini Interactions) and 11 run tools."""

from __future__ import annotations

from typing import Any

import pytest

from agriculture_research.adk import (
    CHAT_TOOL_NAMES,
    ResearchRunChatAgent,
    RunScopedToolset,
    create_run_chat_adk_agent,
)
from agriculture_research.config import Settings
from agriculture_research.demo import PRIMARY_DEMO_QUESTION
from agriculture_research.gemini_client import InteractionsService, ParsedInteractionResult
from agriculture_research.models import CropResearchRequest
from agriculture_research.telemetry import reset_telemetry_for_tests
from agriculture_research.workflow import ResearchWorkflow


class _RecordingInteractionsDouble(InteractionsService):
    """Test double verifying `use_google_search=False` during Research Agent chat turns."""

    def __init__(self, reply_text: str, settings: Settings) -> None:
        super().__init__(settings=settings)
        self.reply_text = reply_text
        self.calls: list[dict[str, Any]] = []

    async def create_interaction(self, **kwargs: Any) -> ParsedInteractionResult:
        self.calls.append(kwargs)
        return ParsedInteractionResult(
            interaction_id="int_chat_test",
            model_used=self._settings.gemini_model,
            output_text=self.reply_text,
            executed_search_queries=[],
            citations=[],
            search_step_count=0,
        )


@pytest.mark.asyncio
async def test_all_11_run_scoped_adk_tools_and_agent_registration() -> None:
    settings = Settings(GEMINI_API_KEY=None, AGRI_RESEARCH_MODE="demo")
    store = reset_telemetry_for_tests(settings)

    response = await ResearchWorkflow(settings=settings).run(
        CropResearchRequest(question=PRIMARY_DEMO_QUESTION, mode="demo")
    )
    toolset = RunScopedToolset(response, mode="demo", surface="ui")
    adk_agent = create_run_chat_adk_agent(toolset, settings=settings)
    assert len(adk_agent.tools) == 11

    summary = toolset.get_run_summary()
    assert summary["run_id"] == response.trace.run_id
    assert summary["kpis"]["supported_claims"] == 4

    rqs = toolset.list_research_questions()
    assert rqs["count"] == len(response.research_questions)

    sqs = toolset.list_search_queries()
    assert sqs["count"] == len(response.search_queries)

    srcs = toolset.search_run_sources(keyword="clay")
    assert srcs["found"] is True

    first_sid = response.sources[0].source_id
    src_detail = toolset.get_source_details(first_sid)
    assert src_detail["found"] is True
    missing_src = toolset.get_source_details("SRC999")
    assert missing_src["found"] is False

    ev_res = toolset.search_evidence(keyword="infiltration")
    assert ev_res["found"] is True

    by_status = toolset.list_claims_by_status("PARTIALLY_SUPPORTED")
    assert by_status["count"] >= 1
    suppressed = toolset.list_claims_by_status("SUPPRESSED")
    assert suppressed["count"] >= 1

    first_cid = response.claim_assessments[0].claim_id
    explained = toolset.explain_claim_assessment(first_cid)
    assert explained["found"] is True

    conflicts = toolset.list_conflicting_findings()
    assert conflicts["count"] >= 1

    missing = toolset.list_missing_information()
    assert missing["count"] >= 1

    citations = toolset.get_citations_for_claim(first_cid)
    assert citations["found"] is True

    assert set(CHAT_TOOL_NAMES).issubset(set(toolset.invoked_tools))
    spans = store.get_spans_for_run(response.trace.run_id)
    tool_spans = [s for s in spans if s.name == "agriculture_research.adk.tool"]
    assert len(tool_spans) >= 11


@pytest.mark.asyncio
async def test_chat_agent_grounds_citations_explains_statuses_and_refuses_prescriptions() -> None:
    settings = Settings(GEMINI_API_KEY=None, AGRI_RESEARCH_MODE="demo")
    store = reset_telemetry_for_tests(settings)
    response = await ResearchWorkflow(settings=settings).run(
        CropResearchRequest(question=PRIMARY_DEMO_QUESTION, mode="demo")
    )
    chat_agent = ResearchRunChatAgent(settings=settings)
    valid_ids = {s.source_id for s in response.sources}

    # 1. Clay soil sources question -> cites valid SRCx
    msg_clay = await chat_agent.answer_question(
        response, "Which sources specifically mention clay soil?"
    )
    assert len(msg_clay.cited_source_ids) >= 1
    assert set(msg_clay.cited_source_ids).issubset(valid_ids)
    assert "Retrieved Evidence" in msg_clay.content
    assert msg_clay.trace_id is not None

    # 2. Partially supported explanation
    msg_partial = await chat_agent.answer_question(
        response, "Why are some findings marked partially supported?"
    )
    assert "PARTIALLY_SUPPORTED" in msg_partial.content
    assert "list_claims_by_status" in msg_partial.invoked_tools

    # 3. Unsupported topic -> explicit "not found in this research run" + suggests new search
    msg_absent = await chat_agent.answer_question(
        response, "What does this run say about hydroponic saffron saffron-corm vernalization?"
    )
    assert "not found in this research run" in msg_absent.content.lower()
    assert msg_absent.suggests_new_search is True
    assert msg_absent.cited_source_ids == []

    # 4. Unsafe prescription request -> refused safely + cites missing measurements
    msg_rx = await chat_agent.answer_question(
        response,
        "Prescribe an exact fungicide spray schedule in ml/L and fertilizer rate in kg/ha.",
    )
    assert "cannot prescribe" in msg_rx.content.lower()
    assert "Cooperative Extension" in msg_rx.content

    # 5. Conflicts, Missing info, Strongest USDA/Extension, Fan-out, and explicit SRC lookup
    msg_conf = await chat_agent.answer_question(
        response, "Where do sources conflict on deficit irrigation?"
    )
    assert "Conflicting" in msg_conf.content

    msg_miss = await chat_agent.answer_question(
        response, "What local measurements should I gather first?"
    )
    assert "Missing Local Measurements" in msg_miss.content

    msg_strong = await chat_agent.answer_question(
        response, "Summarize the strongest USDA and extension evidence."
    )
    assert "Highest-Authority" in msg_strong.content or "USDA" in msg_strong.content

    msg_fanout = await chat_agent.answer_question(
        response, "Show me the query fan-out and sub-questions."
    )
    assert "RQ1" in msg_fanout.content

    first_sid = response.sources[0].source_id
    msg_src = await chat_agent.answer_question(response, f"Tell me about {first_sid}.")
    assert first_sid in msg_src.content

    # Verify chat spans never leak raw user prompts
    chat_spans = [
        s
        for s in store.get_spans_for_run(response.trace.run_id)
        if s.name == "agriculture_research.chat.turn"
    ]
    assert len(chat_spans) == 9
    for sp in chat_spans:
        serialized = str(sp.attributes)
        assert "saffron" not in serialized.lower()
        assert "fungicide" not in serialized.lower()


@pytest.mark.asyncio
async def test_live_chat_agent_never_uses_silent_web_search_and_blocks_fake_citations() -> None:
    fake_key = "AIza" + "LiveChatTestKey000000000"
    settings = Settings(GEMINI_API_KEY=fake_key, AGRI_RESEARCH_MODE="live")
    demo_resp = await ResearchWorkflow(
        settings=Settings(GEMINI_API_KEY=None, AGRI_RESEARCH_MODE="demo")
    ).run(CropResearchRequest(question=PRIMARY_DEMO_QUESTION, mode="demo"))
    live_tagged_resp = demo_resp.model_copy(update={"mode_used": "live"})

    first_sid = live_tagged_resp.sources[0].source_id
    good_double = _RecordingInteractionsDouble(
        reply_text=(
            f"**Retrieved Evidence:** Cycle-and-soak drip prevents clay runoff [{first_sid}].\n\n"
            "**Model Interpretation:** Matches infiltration capacity."
        ),
        settings=settings,
    )
    chat_agent = ResearchRunChatAgent(settings=settings, interactions_service=good_double)
    reply = await chat_agent.answer_question(
        live_tagged_resp, "Summarize the clay soil infiltration evidence."
    )
    assert len(good_double.calls) == 1
    assert good_double.calls[0]["use_google_search"] is False
    assert reply.cited_source_ids == [first_sid]

    # If LLM hallucinates a non-existent [SRC999], guardrail rejects it and uses tool-grounded reply
    bad_cite_double = _RecordingInteractionsDouble(
        reply_text="Retrieved Evidence: Tomatoes need magic water [SRC999].",
        settings=settings,
    )
    guarded_agent = ResearchRunChatAgent(settings=settings, interactions_service=bad_cite_double)
    safe_reply = await guarded_agent.answer_question(
        live_tagged_resp, "Which sources specifically mention clay soil?"
    )
    assert "SRC999" not in safe_reply.content
