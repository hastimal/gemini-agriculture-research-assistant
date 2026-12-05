"""Tests for complete workflow, partial failure resilience, credentials, ADK, and secret
redaction.
"""

from __future__ import annotations

import logging
from io import StringIO

import pytest

from agriculture_research.adk import (
    CropResearchAgent,
    create_adk_agent,
    extract_crop_context_tool,
    run_grounded_crop_research_tool,
)
from agriculture_research.config import (
    ConfigurationError,
    RedactingJsonFormatter,
    Settings,
    redact_secrets,
)
from agriculture_research.demo import PRIMARY_DEMO_QUESTION, DemoFixtureRetrievalBackend
from agriculture_research.models import (
    AgriculturalContext,
    CropResearchRequest,
    SearchQuery,
    StepStatus,
    VerificationStatus,
)
from agriculture_research.planner import DeterministicPlannerBackend
from agriculture_research.retrieval import QueryRetrievalOutcome
from agriculture_research.telemetry import InMemoryTelemetryStore, workflow_span
from agriculture_research.workflow import ResearchWorkflow


@pytest.mark.asyncio
async def test_complete_demo_workflow_and_telemetry_spans() -> None:
    store = InMemoryTelemetryStore.get_instance()
    store.clear()

    settings = Settings(GEMINI_API_KEY=None, AGRI_RESEARCH_MODE="demo")
    workflow = ResearchWorkflow(settings=settings)
    req = CropResearchRequest(question=PRIMARY_DEMO_QUESTION, mode="demo")

    callback_events: list[str] = []
    response = await workflow.run(
        req,
        on_step_update=lambda step, _trace: callback_events.append(
            f"{step.step_key}:{step.status.value}"
        ),
    )

    assert response.mode_used == "demo"
    assert len(response.research_questions) == 4
    assert len(response.search_queries) == 4
    assert len(response.sources) == 7
    assert any(s.duplicate_count == 2 for s in response.sources)

    statuses = {a.status for a in response.claim_assessments}
    assert VerificationStatus.SUPPORTED in statuses
    assert VerificationStatus.PARTIALLY_SUPPORTED in statuses
    assert VerificationStatus.CONFLICTING in statuses
    assert VerificationStatus.UNKNOWN in statuses

    assert len(response.key_findings) >= 4
    assert all("[SRC" in f.finding_text for f in response.key_findings)
    assert len(response.conflicting_findings) >= 1
    assert len(response.missing_information) >= 4
    assert all(step.status == StepStatus.COMPLETED for step in response.trace.steps)
    assert len(callback_events) >= 14

    spans = store.get_spans_for_run(response.trace.run_id)
    span_names = {sp.name for sp in spans}
    expected_spans = {
        "agriculture_research.request_interpretation",
        "agriculture_research.planning",
        "agriculture_research.query_generation",
        "agriculture_research.retrieval",
        "agriculture_research.evidence_aggregation",
        "agriculture_research.verification",
        "agriculture_research.answer_composition",
        "agriculture_research.workflow",
    }
    assert expected_spans.issubset(span_names)


@pytest.mark.asyncio
async def test_partial_retrieval_failure_degrades_gracefully() -> None:
    base_demo = DemoFixtureRetrievalBackend()

    class _FlakyRetrievalBackend:
        async def retrieve_for_query(
            self,
            query: SearchQuery,
            context: AgriculturalContext,
        ) -> QueryRetrievalOutcome:
            if query.query_id == "SQ2":
                leak_tok = "AIza" + "SecretLeak999999"
                raise RuntimeError(f"Simulated timeout from search upstream key={leak_tok}")
            return await base_demo.retrieve_for_query(query, context)

    workflow = ResearchWorkflow(
        settings=Settings(GEMINI_API_KEY=None, AGRI_RESEARCH_MODE="demo"),
        planner_backend=DeterministicPlannerBackend(),
        retrieval_backend=_FlakyRetrievalBackend(),
    )
    req = CropResearchRequest(question=PRIMARY_DEMO_QUESTION, mode="demo")
    response = await workflow.run(req)

    ret_step = next(s for s in response.trace.steps if s.step_key == "retrieval")
    assert ret_step.status == StepStatus.DEGRADED
    assert ret_step.counts["queries_failed"] == 1
    assert ret_step.counts["queries_executed"] == 3
    assert len(response.sources) >= 4
    assert any("SQ2" in w for w in response.warnings)
    assert all(("AIza" + "SecretLeak999999") not in w for w in response.warnings)


@pytest.mark.asyncio
async def test_missing_credentials_in_live_mode_raises_clear_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    settings = Settings(GEMINI_API_KEY=None, GOOGLE_API_KEY=None, AGRI_RESEARCH_MODE="auto")
    workflow = ResearchWorkflow(settings=settings)

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        await workflow.run(CropResearchRequest(question=PRIMARY_DEMO_QUESTION, mode="live"))

    agent = CropResearchAgent(settings=settings, workflow=workflow)
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        await agent.run_adk_turn(PRIMARY_DEMO_QUESTION)


@pytest.mark.asyncio
async def test_adk_agent_and_function_tools_work_offline() -> None:
    settings = Settings(GEMINI_API_KEY=None, AGRI_RESEARCH_MODE="demo")
    adk_llm_agent = create_adk_agent(settings=settings, model_override="gemini-2.5-flash")
    assert adk_llm_agent.name == "agriculture_research_agent"
    assert adk_llm_agent.model == "gemini-2.5-flash"
    assert len(adk_llm_agent.tools) == 2

    ctx_out = await extract_crop_context_tool(PRIMARY_DEMO_QUESTION)
    assert ctx_out["context"]["crop"] == "tomato"
    assert len(ctx_out["research_questions"]) == 4

    res_out = await run_grounded_crop_research_tool(
        PRIMARY_DEMO_QUESTION,
        crop="tomato",
        location="Salinas, CA",
        mode="demo",
    )
    assert res_out["mode_used"] == "demo"
    assert len(res_out["key_findings"]) >= 4


@pytest.mark.asyncio
async def test_adk_run_turn_executes_runner_with_mocked_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import AsyncGenerator
    from types import SimpleNamespace

    import agriculture_research.adk.agent as adk_agent_mod

    class _FakeRunner:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        async def run_async(self, **kwargs: object) -> AsyncGenerator[object, None]:
            yield SimpleNamespace(
                is_final_response=lambda: True,
                content=SimpleNamespace(
                    parts=[SimpleNamespace(text="Grounded ADK response [SRC1].")]
                ),
            )

    monkeypatch.setattr(adk_agent_mod, "Runner", _FakeRunner)
    settings = Settings(GEMINI_API_KEY="AIza" + "FakeTestOnlyKey123456", AGRI_RESEARCH_MODE="demo")
    agent = CropResearchAgent(settings=settings)
    assert agent.adk_agent.name == "agriculture_research_agent"
    reply = await agent.run_adk_turn("Summarize tomato clay irrigation research.")
    assert reply == "Grounded ADK response [SRC1]."


def test_secret_redaction_in_strings_logs_and_telemetry() -> None:
    fake_secret = "AIza" + "SyD9_SecretTestTokenValue12345"
    raw = (
        f"Failed calling https://generativelanguage.googleapis.com/v1beta?key={fake_secret} "
        f"with Authorization: Bearer secret_jwt_token_abc and api_key='{fake_secret}'"
    )
    redacted = redact_secrets(raw, extra_secrets=(fake_secret,))
    assert fake_secret not in redacted
    assert "secret_jwt_token_abc" not in redacted
    assert "[REDACTED]" in redacted

    # Structured logger check
    buf = StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(RedactingJsonFormatter(extra_secrets=(fake_secret,)))
    test_logger = logging.getLogger("agriculture_research.redaction_test")
    test_logger.handlers = [handler]
    test_logger.setLevel(logging.INFO)
    test_logger.propagate = False
    test_logger.info(
        f"Request error with key {fake_secret}",
        extra={
            "structured_data": {
                "api_key": fake_secret,
                "user_prompt": "sensitive raw prompt text",
                "endpoint": f"https://example.org/api?api_key={fake_secret}",
            }
        },
    )
    logged = buf.getvalue()
    assert fake_secret not in logged
    assert "sensitive raw prompt text" not in logged

    # OpenTelemetry span redaction check
    store = InMemoryTelemetryStore.get_instance()
    store.clear()
    with (
        pytest.raises(RuntimeError),
        workflow_span(
            "agriculture_research.secret_test",
            run_id="sec_run_1",
            attributes={
                "gemini_api_key": fake_secret,
                "raw_prompt": "do not store prompt",
                "target_url": f"https://fao.org/tomato?token={fake_secret}",
                "research.question_count": 3,
            },
        ),
    ):
        raise RuntimeError(f"Upstream leaked {fake_secret}")

    spans = store.get_spans_for_run("sec_run_1")
    assert len(spans) == 1
    sp = spans[0]
    assert "gemini_api_key" not in sp.attributes
    assert "raw_prompt" not in sp.attributes
    assert "target_url" not in sp.attributes
    assert sp.attributes["research.question_count"] == 3
    assert sp.attributes["error.type"] == "RuntimeError"
    assert sp.error_message is not None and fake_secret not in sp.error_message
