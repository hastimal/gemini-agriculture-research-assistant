"""Tests for Research Planner: context extraction, fact/inference separation, and Gemini DI."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from agriculture_research.config import Settings
from agriculture_research.demo import PRIMARY_DEMO_QUESTION
from agriculture_research.models import (
    AgriculturalContext,
    CropResearchRequest,
    ResearchQuestion,
)
from agriculture_research.planner import (
    DeterministicPlannerBackend,
    GeminiPlannerBackend,
    deduplicate_questions,
    extract_context_deterministically,
    identify_missing_information,
)


class _FakeAsyncInteractions:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    async def create(self, **kwargs: Any) -> Any:
        return SimpleNamespace(
            id="int_plan_1",
            model=kwargs.get("model", "gemini-3.8-flash"),
            output_text=json.dumps(self._payload),
            steps=[],
        )


class _FakeGenAIClient:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.aio = SimpleNamespace(interactions=_FakeAsyncInteractions(payload))


def test_extract_context_separates_provided_facts_from_inferences() -> None:
    ctx = extract_context_deterministically(PRIMARY_DEMO_QUESTION)
    assert ctx.crop == "tomato"
    assert ctx.soil_type == "clay"
    assert ctx.observed_condition == "drought / water stress"
    assert ctx.growth_stage is None
    assert ctx.location is None

    assert any("Crop: tomato" in f for f in ctx.provided_facts)
    assert any("Soil type: clay" in f for f in ctx.provided_facts)
    assert len(ctx.inferred_context) >= 2
    assert all(inf not in ctx.provided_facts for inf in ctx.inferred_context), (
        "Inferred domain framing must remain distinct from user-provided facts."
    )


def test_context_overrides_merge_and_record_user_facts() -> None:
    overrides = AgriculturalContext(
        location="Yolo County, California",
        growth_stage="flowering / bloom",
        variety="Roma VF",
        constraints=["surface drip", "organic certified"],
    )
    ctx = extract_context_deterministically(PRIMARY_DEMO_QUESTION, overrides=overrides)
    assert ctx.location == "Yolo County, California"
    assert ctx.growth_stage == "flowering / bloom"
    assert ctx.variety == "Roma VF"
    assert "surface drip" in ctx.constraints
    assert "organic certified" in ctx.constraints
    assert any("Yolo County, California (user-specified)" in f for f in ctx.provided_facts)


def test_missing_information_adapts_when_optional_context_supplied() -> None:
    sparse_ctx = extract_context_deterministically(PRIMARY_DEMO_QUESTION)
    sparse_missing_fields = {m.field_name for m in identify_missing_information(sparse_ctx)}
    assert "growth_stage" in sparse_missing_fields
    assert "location_and_evapotranspiration" in sparse_missing_fields
    assert "soil_hydraulic_properties_and_moisture" in sparse_missing_fields

    enriched_ctx = sparse_ctx.model_copy(
        update={
            "growth_stage": "flowering / bloom",
            "location": "Davis, CA",
            "variety": "processing tomato",
            "constraints": ["subsurface drip irrigation"],
        }
    )
    enriched_missing_fields = {m.field_name for m in identify_missing_information(enriched_ctx)}
    assert "growth_stage" not in enriched_missing_fields
    assert "location_and_evapotranspiration" not in enriched_missing_fields
    assert "cultivar_and_market_type" not in enriched_missing_fields
    assert "irrigation_system_and_uniformity" not in enriched_missing_fields
    assert "soil_hydraulic_properties_and_moisture" in enriched_missing_fields


def test_deduplicate_questions_removes_near_duplicates() -> None:
    raw = [
        ResearchQuestion(
            question_id="RQ1",
            question="How do clay soil infiltration rates affect drip irrigation for "
            "drought-stressed tomatoes?",
            focus_area="soil",
            rationale="Check soil intake",
            priority=1,
        ),
        ResearchQuestion(
            question_id="RQ2",
            question="How do clay soil infiltration rates impact drip irrigation in "
            "drought-stressed tomatoes?",
            focus_area="soil",
            rationale="Duplicate soil question",
            priority=2,
        ),
        ResearchQuestion(
            question_id="RQ3",
            question="Which tomato growth stages are most vulnerable to blossom-end rot "
            "during water deficit?",
            focus_area="physiology",
            rationale="Check stage sensitivity",
            priority=3,
        ),
    ]
    deduped = deduplicate_questions(raw, max_questions=4)
    assert len(deduped) == 2
    assert [q.question_id for q in deduped] == ["RQ1", "RQ2"]
    assert "physiology" in deduped[1].focus_area


@pytest.mark.asyncio
async def test_deterministic_planner_continues_safely_with_minimal_question() -> None:
    req = CropResearchRequest(
        question="Irrigation research for corn during dry weather?", mode="demo"
    )
    plan = await DeterministicPlannerBackend().build_plan(req)
    assert plan.context.crop == "corn"
    assert len(plan.research_questions) == 4
    assert len(plan.search_queries) == 4
    assert len(plan.missing_information) >= 3


@pytest.mark.asyncio
async def test_gemini_planner_backend_uses_injected_client_without_network() -> None:
    fake_payload = {
        "crop": "tomato",
        "variety": None,
        "location": None,
        "climate": "drought",
        "soil_type": "clay",
        "growth_stage": None,
        "observed_condition": "drought stress",
        "management_objective": "evaluate deficit irrigation",
        "timeframe": "mid-season",
        "constraints": ["limited water"],
        "provided_facts": ["Crop: tomato", "Soil: clay"],
        "inferred_context": ["Clay has slow infiltration"],
        "questions": [
            {
                "question": "What regulated deficit irrigation thresholds apply to tomatoes in "
                "clay?",
                "focus_area": "irrigation_strategy",
                "rationale": "Assess RDI",
                "search_query": "tomato regulated deficit irrigation clay USDA extension",
            },
            {
                "question": "What regulated deficit irrigation thresholds apply to tomatoes on "
                "clay soil?",
                "focus_area": "irrigation_strategy",
                "rationale": "Near duplicate to test deduplication",
                "search_query": "duplicate query",
            },
            {
                "question": "What local soil moisture tension sensors work best in heavy clay?",
                "focus_area": "local_diagnostics",
                "rationale": "Sensor selection",
                "search_query": "soil matric potential sensor heavy clay extension",
            },
        ],
        "missing_information": [
            {
                "field_name": "root_depth",
                "description": "Effective rooting depth",
                "why_it_matters": "Determines irrigation volume",
                "how_to_collect": "Auger soil core",
                "importance": "critical",
            }
        ],
    }
    client = _FakeGenAIClient(fake_payload)
    planner = GeminiPlannerBackend(
        client=client,  # type: ignore[arg-type]
        settings=Settings(GEMINI_API_KEY="AIza" + "FakeTestKeyForUnitTestsOnly"),
    )
    req = CropResearchRequest(question=PRIMARY_DEMO_QUESTION, mode="live", max_questions=4)
    plan = await planner.build_plan(req)
    assert len(plan.research_questions) == 2
    assert plan.search_queries[0].query == "tomato regulated deficit irrigation clay USDA extension"
    assert any(m.field_name == "root_depth" for m in plan.missing_information)
    assert any(m.field_name == "growth_stage" for m in plan.missing_information)


def test_crop_research_request_rejects_short_or_empty_question() -> None:
    with pytest.raises(ValidationError):
        CropResearchRequest(question="   ")
    with pytest.raises(ValidationError):
        CropResearchRequest(question="hi")
