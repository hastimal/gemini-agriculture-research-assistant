"""Google ADK tool definitions wrapping deterministic and grounded research capabilities."""

from __future__ import annotations

from typing import Any

from google.adk.tools.function_tool import FunctionTool

from agriculture_research.config import get_settings
from agriculture_research.models import CropResearchRequest
from agriculture_research.planner import (
    DeterministicPlannerBackend,
    extract_context_deterministically,
)
from agriculture_research.workflow import ResearchWorkflow


async def extract_crop_context_tool(question: str) -> dict[str, Any]:
    """Extract structured agricultural context and distinguish provided facts from inferences.

    Args:
        question: Natural-language agricultural research question.

    Returns:
        Dictionary representation of AgriculturalContext and missing information items.
    """
    request = CropResearchRequest(question=question, mode="demo")
    plan = await DeterministicPlannerBackend().build_plan(request)
    return {
        "context": plan.context.model_dump(),
        "research_questions": [rq.model_dump() for rq in plan.research_questions],
        "missing_information": [mi.model_dump() for mi in plan.missing_information],
    }


async def run_grounded_crop_research_tool(
    question: str,
    crop: str = "",
    location: str = "",
    soil_type: str = "",
    growth_stage: str = "",
    mode: str = "auto",
) -> dict[str, Any]:
    """Execute the complete evidence-grounded agricultural research workflow with claim
    verification.

        Args:
            question: Primary crop research question to investigate.
            crop: Optional explicit crop override (e.g., 'tomato').
            location: Optional geographic location override.
            soil_type: Optional soil texture override (e.g., 'clay').
            growth_stage: Optional phenological stage override.
            mode: Execution mode ('auto', 'demo', or 'live').

        Returns:
            GroundedResearchResponse dictionary with verified findings, citations, conflicts, and
            gaps.
    """
    normalized_mode = mode if mode in {"auto", "demo", "live"} else "auto"
    overrides = extract_context_deterministically("")
    overrides = overrides.model_copy(
        update={
            "crop": crop.strip() or None,
            "location": location.strip() or None,
            "soil_type": soil_type.strip() or None,
            "growth_stage": growth_stage.strip() or None,
        }
    )
    has_any_override = any(
        [
            overrides.crop,
            overrides.location,
            overrides.soil_type,
            overrides.growth_stage,
        ]
    )
    req = CropResearchRequest(
        question=question,
        context_overrides=overrides if has_any_override else None,
        mode=normalized_mode,  # type: ignore[arg-type]
    )
    workflow = ResearchWorkflow(settings=get_settings())
    result = await workflow.run(req)
    return {
        "summary": result.summary,
        "mode_used": result.mode_used,
        "key_findings": [f.model_dump() for f in result.key_findings],
        "conflicting_findings": result.conflicting_findings,
        "unknown_or_unverified": result.unknown_or_unverified,
        "sources": [
            {
                "source_id": s.source_id,
                "title": s.title,
                "url": s.canonical_url,
                "publisher": s.publisher,
                "source_type": s.source_type.value,
            }
            for s in result.sources
        ],
        "missing_information": [m.model_dump() for m in result.missing_information],
        "responsible_use_notice": result.responsible_use_notice,
    }


def build_adk_function_tools() -> list[FunctionTool]:
    """Build official Google ADK FunctionTool wrappers for LlmAgent registration."""
    return [
        FunctionTool(func=extract_crop_context_tool),
        FunctionTool(func=run_grounded_crop_research_tool),
    ]
