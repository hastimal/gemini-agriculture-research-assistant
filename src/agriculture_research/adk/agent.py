"""Google ADK Agent and Runner integration for Evidence-Grounded Crop Research."""

from __future__ import annotations

import os
import uuid

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agriculture_research.adk.tools import build_adk_function_tools
from agriculture_research.config import ConfigurationError, Settings, get_settings
from agriculture_research.models import CropResearchRequest, GroundedResearchResponse
from agriculture_research.telemetry import workflow_span
from agriculture_research.workflow import ResearchWorkflow, StepCallback

ADK_APP_NAME = "gemini_agriculture_research_assistant"

CROP_RESEARCH_AGENT_INSTRUCTION = """You are the Agriculture Research Assistant
orchestrated via Google ADK.
You help researchers, extension educators, developers, and students investigate crop questions
transparently while keeping consequential agronomic decisions under human control.

Strict Operational Rules:
1. Always invoke `run_grounded_crop_research_tool` to gather verified agricultural sources and
   deterministic claim assessments before answering substantive crop questions.
2. Never override deterministic verification statuses (SUPPORTED, PARTIALLY_SUPPORTED,
CONFLICTING, UNKNOWN).
3. Never fabricate source titles, URLs, publication dates, publishers, or quotations.
4. Clearly separate source-supported findings (with [SRCx] citations), model synthesis,
conflicting
   results, and missing local field information.
5. Never generate unsupported pesticide, fertilizer, chemical dosage, or rigid irrigation
schedule
   instructions. Direct users to local Cooperative Extension and Certified Crop Advisers.
"""


def create_adk_agent(
    *,
    settings: Settings | None = None,
    model_override: str | None = None,
) -> LlmAgent:
    """Instantiate a configured Google ADK `LlmAgent` with typed agricultural research tools."""
    cfg = settings or get_settings()
    model_name = model_override or cfg.gemini_model
    return LlmAgent(
        name="agriculture_research_agent",
        model=model_name,
        description=(
            "Evidence-grounded crop research assistant using Gemini, Google Search grounding, "
            "and deterministic claim verification."
        ),
        instruction=CROP_RESEARCH_AGENT_INSTRUCTION,
        tools=list(build_adk_function_tools()),
    )


class CropResearchAgent:
    """High-level Google ADK orchestrator combining ADK LlmAgent sessions and deterministic
    workflow.
    """

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        workflow: ResearchWorkflow | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._workflow = workflow or ResearchWorkflow(settings=self._settings)
        self._adk_agent = create_adk_agent(settings=self._settings)
        self._session_service = InMemorySessionService()

    @property
    def adk_agent(self) -> LlmAgent:
        """Return the underlying Google ADK LlmAgent instance."""
        return self._adk_agent

    async def research(
        self,
        request: CropResearchRequest,
        *,
        on_step_update: StepCallback | None = None,
    ) -> GroundedResearchResponse:
        """Execute the deterministic 7-stage research pipeline preserving strict verification."""
        with workflow_span(
            "agriculture_research.adk_orchestration",
            attributes={
                "workflow.stage": "adk_orchestration",
                "adk.app_name": ADK_APP_NAME,
                "adk.model": self._settings.gemini_model,
            },
        ):
            return await self._workflow.run(request, on_step_update=on_step_update)

    async def run_adk_turn(
        self,
        question: str,
        *,
        user_id: str = "local_researcher",
        session_id: str | None = None,
    ) -> str:
        """Execute an interactive conversational turn through Google ADK Runner +
        InMemorySessionService.
        """
        api_key = self._settings.resolved_api_key()
        if not api_key:
            raise ConfigurationError(
                "GEMINI_API_KEY is required to run a live Google ADK LlmAgent session. "
                "Use `CropResearchAgent.research(...)` with mode='demo' for offline execution."
            )
        if "GEMINI_API_KEY" not in os.environ and "GOOGLE_API_KEY" not in os.environ:
            os.environ["GEMINI_API_KEY"] = api_key

        sid = session_id or f"session_{uuid.uuid4().hex[:10]}"
        await self._session_service.create_session(
            app_name=ADK_APP_NAME,
            user_id=user_id,
            session_id=sid,
        )
        runner = Runner(
            app_name=ADK_APP_NAME,
            agent=self._adk_agent,
            session_service=self._session_service,
        )
        user_message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=question.strip())],
        )

        collected_chunks: list[str] = []
        with workflow_span(
            "agriculture_research.adk_turn",
            attributes={
                "workflow.stage": "adk_orchestration",
                "adk.app_name": ADK_APP_NAME,
                "adk.model": self._settings.gemini_model,
            },
        ):
            async for event in runner.run_async(
                user_id=user_id,
                session_id=sid,
                new_message=user_message,
            ):
                if event.is_final_response() and event.content and event.content.parts:
                    for part in event.content.parts:
                        if getattr(part, "text", None):
                            collected_chunks.append(str(part.text))

        return "\n".join(collected_chunks).strip()
