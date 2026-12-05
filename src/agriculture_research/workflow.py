"""End-to-end Evidence-Grounded Crop Research Workflow with OpenTelemetry instrumentation."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Literal

from agriculture_research.answer import (
    AnswerSynthesisBackend,
    GeminiAnswerSynthesisBackend,
    compose_grounded_response,
)
from agriculture_research.config import (
    ConfigurationError,
    Settings,
    configure_logging,
    get_settings,
    redact_secrets,
)
from agriculture_research.demo import (
    DemoFixtureRetrievalBackend,
    build_demo_supplementary_claims,
)
from agriculture_research.evidence import aggregate_evidence
from agriculture_research.models import (
    CropResearchRequest,
    GroundedResearchResponse,
    ResearchPlan,
    StepStatus,
    VerificationStatus,
    WorkflowStep,
    WorkflowTrace,
)
from agriculture_research.planner import (
    DeterministicPlannerBackend,
    GeminiPlannerBackend,
    PlannerBackend,
    extract_context_deterministically,
)
from agriculture_research.retrieval import (
    GeminiSearchRetrievalBackend,
    QueryRetrievalOutcome,
    RetrievalBackend,
)
from agriculture_research.telemetry import init_telemetry, workflow_span
from agriculture_research.verifier import verify_claims

logger = logging.getLogger("agriculture_research.workflow")

WORKFLOW_STAGES: tuple[tuple[str, str], ...] = (
    ("request_interpretation", "Request Interpretation & Context Extraction"),
    ("planning", "Research Question Decomposition"),
    ("query_generation", "Trusted-Source Query Generation"),
    ("retrieval", "Trusted-Source Grounded Retrieval"),
    ("evidence_aggregation", "Evidence Normalization & Deduplication"),
    ("verification", "Deterministic Claim Verification"),
    ("answer_composition", "Grounded Answer Composition"),
)

StepCallback = Callable[[WorkflowStep, WorkflowTrace], None]


class ResearchWorkflow:
    """Orchestrates the 7-stage agricultural research workflow independent of UI frameworks."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        planner_backend: PlannerBackend | None = None,
        retrieval_backend: RetrievalBackend | None = None,
        synthesis_backend: AnswerSynthesisBackend | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._planner_override = planner_backend
        self._retrieval_override = retrieval_backend
        self._synthesis_override = synthesis_backend
        configure_logging(self._settings)
        init_telemetry()

    def _select_backends(
        self,
        effective_mode: Literal["demo", "live"],
    ) -> tuple[PlannerBackend, RetrievalBackend, AnswerSynthesisBackend | None]:
        if effective_mode == "demo":
            planner = self._planner_override or DeterministicPlannerBackend()
            retrieval = self._retrieval_override or DemoFixtureRetrievalBackend()
            synthesis = self._synthesis_override
            return planner, retrieval, synthesis

        planner = self._planner_override or GeminiPlannerBackend(settings=self._settings)
        retrieval = self._retrieval_override or GeminiSearchRetrievalBackend(
            settings=self._settings
        )
        synthesis = self._synthesis_override or GeminiAnswerSynthesisBackend(
            settings=self._settings
        )
        return planner, retrieval, synthesis

    async def run(
        self,
        request: CropResearchRequest,
        *,
        on_step_update: StepCallback | None = None,
    ) -> GroundedResearchResponse:
        """Execute the full research pipeline and return a GroundedResearchResponse."""
        effective_mode = self._settings.resolve_execution_mode(request.mode)
        planner_backend, retrieval_backend, synthesis_backend = self._select_backends(
            effective_mode
        )

        run_id = f"agri_{uuid.uuid4().hex[:12]}"
        started_at = datetime.now(UTC).isoformat()
        overall_start = time.perf_counter()

        steps = [
            WorkflowStep(step_key=key, label=label, status=StepStatus.PENDING)
            for key, label in WORKFLOW_STAGES
        ]
        step_by_key = {s.step_key: s for s in steps}
        trace_model = WorkflowTrace(
            run_id=run_id,
            mode=effective_mode,
            started_at=started_at,
            steps=steps,
        )

        def emit_update(step: WorkflowStep) -> None:
            if on_step_update is not None:
                on_step_update(step, trace_model)

        warnings: list[str] = []

        with workflow_span(
            "agriculture_research.workflow",
            run_id=run_id,
            attributes={
                "workflow.mode": effective_mode,
                "workflow.max_questions": request.max_questions,
            },
        ) as root_span:
            if root_span.get_span_context().trace_id:
                trace_model.trace_id = f"{root_span.get_span_context().trace_id:032x}"

            # 1. Request Interpretation
            s_interp = step_by_key["request_interpretation"]
            s_interp.status = StepStatus.RUNNING
            emit_update(s_interp)
            t0 = time.perf_counter()
            try:
                with workflow_span(
                    "agriculture_research.request_interpretation",
                    run_id=run_id,
                    attributes={"request.has_overrides": request.context_overrides is not None},
                ) as span:
                    initial_context = extract_context_deterministically(
                        request.question,
                        request.context_overrides,
                    )
                    span.set_attribute(
                        "context.provided_facts_count",
                        len(initial_context.provided_facts),
                    )
                    span.set_attribute(
                        "context.inferred_count",
                        len(initial_context.inferred_context),
                    )
                s_interp.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                s_interp.status = StepStatus.COMPLETED
                s_interp.counts = {
                    "provided_facts": len(initial_context.provided_facts),
                    "inferred_context": len(initial_context.inferred_context),
                }
                s_interp.detail = (
                    f"Crop={initial_context.crop or 'unspecified'}, "
                    f"Soil={initial_context.soil_type or 'unspecified'}"
                )
                emit_update(s_interp)
            except Exception as exc:
                self._fail_step(s_interp, t0, exc, emit_update)
                raise

            # 2. Planning (Research Question Decomposition + Missing Info)
            s_plan = step_by_key["planning"]
            s_plan.status = StepStatus.RUNNING
            emit_update(s_plan)
            t0 = time.perf_counter()
            plan: ResearchPlan
            try:
                with workflow_span("agriculture_research.planning", run_id=run_id) as span:
                    try:
                        plan = await planner_backend.build_plan(request)
                        s_plan.status = StepStatus.COMPLETED
                    except ConfigurationError:
                        raise
                    except Exception as plan_exc:
                        safe_err = redact_secrets(str(plan_exc))
                        warnings.append(
                            f"Live planner failed ({safe_err}); "
                            "used deterministic agricultural planner."
                        )
                        plan = await DeterministicPlannerBackend().build_plan(request)
                        s_plan.status = StepStatus.DEGRADED
                    span.set_attribute("plan.question_count", len(plan.research_questions))
                    span.set_attribute("plan.missing_info_count", len(plan.missing_information))
                s_plan.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                s_plan.counts = {
                    "questions": len(plan.research_questions),
                    "missing_info": len(plan.missing_information),
                }
                s_plan.detail = f"Generated {len(plan.research_questions)} research question(s)"
                emit_update(s_plan)
            except Exception as exc:
                self._fail_step(s_plan, t0, exc, emit_update)
                raise

            # 3. Query Generation
            s_query = step_by_key["query_generation"]
            s_query.status = StepStatus.RUNNING
            emit_update(s_query)
            t0 = time.perf_counter()
            try:
                with workflow_span("agriculture_research.query_generation", run_id=run_id) as span:
                    queries = list(plan.search_queries)
                    span.set_attribute("queries.generated_count", len(queries))
                s_query.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                s_query.status = StepStatus.COMPLETED
                s_query.counts = {"queries": len(queries)}
                s_query.detail = f"Prepared {len(queries)} trusted-source search query(ies)"
                emit_update(s_query)
            except Exception as exc:
                self._fail_step(s_query, t0, exc, emit_update)
                raise

            # 4. Retrieval
            s_ret = step_by_key["retrieval"]
            s_ret.status = StepStatus.RUNNING
            emit_update(s_ret)
            t0 = time.perf_counter()
            outcomes: list[QueryRetrievalOutcome] = []
            try:
                with workflow_span("agriculture_research.retrieval", run_id=run_id) as span:
                    failed_queries = 0
                    for sq in queries:
                        try:
                            outcome = await retrieval_backend.retrieve_for_query(sq, plan.context)
                        except Exception as q_exc:
                            safe_q_err = redact_secrets(str(q_exc))
                            outcome = QueryRetrievalOutcome(query=sq, error=safe_q_err)
                        if outcome.error:
                            failed_queries += 1
                        outcomes.append(outcome)

                    raw_source_count = sum(len(o.sources) for o in outcomes)
                    span.set_attribute("retrieval.queries_attempted", len(queries))
                    span.set_attribute("retrieval.queries_failed", failed_queries)
                    span.set_attribute("retrieval.raw_sources_count", raw_source_count)

                s_ret.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                s_ret.status = StepStatus.DEGRADED if failed_queries > 0 else StepStatus.COMPLETED
                s_ret.counts = {
                    "queries_executed": len(queries) - failed_queries,
                    "queries_failed": failed_queries,
                    "raw_sources": raw_source_count,
                }
                s_ret.detail = (
                    f"Retrieved {raw_source_count} raw source hit(s) across "
                    f"{len(queries) - failed_queries}/{len(queries)} query(ies)"
                )
                emit_update(s_ret)
            except Exception as exc:
                self._fail_step(s_ret, t0, exc, emit_update)
                raise

            # 5. Evidence Aggregation
            s_agg = step_by_key["evidence_aggregation"]
            s_agg.status = StepStatus.RUNNING
            emit_update(s_agg)
            t0 = time.perf_counter()
            try:
                with workflow_span(
                    "agriculture_research.evidence_aggregation",
                    run_id=run_id,
                ) as span:
                    bundle = aggregate_evidence(outcomes, plan.research_questions)
                    if effective_mode == "demo" and isinstance(
                        retrieval_backend, DemoFixtureRetrievalBackend
                    ):
                        first_qid = (
                            plan.research_questions[0].question_id
                            if plan.research_questions
                            else "RQ1"
                        )
                        bundle.claims.extend(build_demo_supplementary_claims(first_qid))
                    warnings.extend(bundle.warnings)
                    span.set_attribute("evidence.sources_count", len(bundle.sources))
                    span.set_attribute("evidence.items_count", len(bundle.evidence_items))
                    span.set_attribute("evidence.duplicate_merges", bundle.duplicate_merges)
                    span.set_attribute("evidence.claims_count", len(bundle.claims))

                s_agg.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                s_agg.status = StepStatus.COMPLETED
                s_agg.counts = {
                    "sources": len(bundle.sources),
                    "evidence_items": len(bundle.evidence_items),
                    "duplicate_merges": bundle.duplicate_merges,
                    "candidate_claims": len(bundle.claims),
                }
                s_agg.detail = (
                    f"{len(bundle.sources)} unique source(s), "
                    f"{len(bundle.evidence_items)} evidence item(s), "
                    f"{bundle.duplicate_merges} duplicate(s) merged"
                )
                emit_update(s_agg)
            except Exception as exc:
                self._fail_step(s_agg, t0, exc, emit_update)
                raise

            # 6. Deterministic Claim Verification
            s_ver = step_by_key["verification"]
            s_ver.status = StepStatus.RUNNING
            emit_update(s_ver)
            t0 = time.perf_counter()
            try:
                with workflow_span("agriculture_research.verification", run_id=run_id) as span:
                    assessments = verify_claims(
                        claims=bundle.claims,
                        evidence_items=bundle.evidence_items,
                        sources=bundle.sources,
                        context=plan.context,
                    )
                    sup_cnt = sum(
                        1 for a in assessments if a.status == VerificationStatus.SUPPORTED
                    )
                    part_cnt = sum(
                        1 for a in assessments if a.status == VerificationStatus.PARTIALLY_SUPPORTED
                    )
                    conf_cnt = sum(
                        1 for a in assessments if a.status == VerificationStatus.CONFLICTING
                    )
                    unk_cnt = sum(1 for a in assessments if a.status == VerificationStatus.UNKNOWN)
                    span.set_attribute("verification.total_claims", len(assessments))
                    span.set_attribute("verification.supported_count", sup_cnt)
                    span.set_attribute("verification.partially_supported_count", part_cnt)
                    span.set_attribute("verification.conflicting_count", conf_cnt)
                    span.set_attribute("verification.unknown_count", unk_cnt)

                s_ver.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                s_ver.status = StepStatus.COMPLETED
                s_ver.counts = {
                    "verified_claims": sup_cnt + part_cnt,
                    "supported": sup_cnt,
                    "partially_supported": part_cnt,
                    "conflicting": conf_cnt,
                    "unknown": unk_cnt,
                }
                s_ver.detail = (
                    f"SUPPORTED={sup_cnt}, PARTIALLY_SUPPORTED={part_cnt}, "
                    f"CONFLICTING={conf_cnt}, UNKNOWN={unk_cnt}"
                )
                emit_update(s_ver)
            except Exception as exc:
                self._fail_step(s_ver, t0, exc, emit_update)
                raise

            # 7. Grounded Answer Composition
            s_ans = step_by_key["answer_composition"]
            s_ans.status = StepStatus.RUNNING
            emit_update(s_ans)
            t0 = time.perf_counter()
            try:
                trace_model.totals = {
                    "questions": len(plan.research_questions),
                    "queries": len(queries),
                    "sources": len(bundle.sources),
                    "evidence_items": len(bundle.evidence_items),
                    "verified_claims": sup_cnt + part_cnt,
                    "conflicting_claims": conf_cnt,
                    "unknown_claims": unk_cnt,
                }
                with workflow_span(
                    "agriculture_research.answer_composition",
                    run_id=run_id,
                ) as span:
                    response = await compose_grounded_response(
                        request=request,
                        context=plan.context,
                        research_questions=plan.research_questions,
                        search_queries=queries,
                        executed_web_queries=bundle.executed_web_queries,
                        sources=bundle.sources,
                        evidence_items=bundle.evidence_items,
                        claims=bundle.claims,
                        claim_assessments=assessments,
                        missing_information=plan.missing_information,
                        mode_used=effective_mode,
                        warnings=warnings,
                        trace=trace_model,
                        synthesis_backend=synthesis_backend,
                    )
                    span.set_attribute("answer.key_findings_count", len(response.key_findings))
                    span.set_attribute(
                        "answer.missing_info_count",
                        len(response.missing_information),
                    )

                s_ans.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                s_ans.status = StepStatus.COMPLETED
                s_ans.counts = {
                    "key_findings": len(response.key_findings),
                    "missing_information": len(response.missing_information),
                }
                s_ans.detail = f"Composed {len(response.key_findings)} grounded finding(s)"
                trace_model.total_duration_ms = round(
                    (time.perf_counter() - overall_start) * 1000.0,
                    2,
                )
                emit_update(s_ans)
            except Exception as exc:
                self._fail_step(s_ans, t0, exc, emit_update)
                raise

            root_span.set_attribute("workflow.questions_count", len(plan.research_questions))
            root_span.set_attribute("workflow.queries_count", len(queries))
            root_span.set_attribute("workflow.sources_count", len(bundle.sources))
            root_span.set_attribute("workflow.evidence_count", len(bundle.evidence_items))
            root_span.set_attribute("workflow.verified_claims_count", sup_cnt + part_cnt)

            logger.info(
                "Completed agricultural research workflow",
                extra={
                    "structured_data": {
                        "run_id": run_id,
                        "mode": effective_mode,
                        "sources": len(bundle.sources),
                        "verified_claims": sup_cnt + part_cnt,
                        "duration_ms": trace_model.total_duration_ms,
                    }
                },
            )
            return response

    @staticmethod
    def _fail_step(
        step: WorkflowStep,
        t0: float,
        exc: Exception,
        emit_update: Callable[[WorkflowStep], None],
    ) -> None:
        step.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        step.status = StepStatus.FAILED
        step.error = redact_secrets(str(exc))
        emit_update(step)
