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
from agriculture_research.gemini_client import InteractionsService
from agriculture_research.models import (
    CropResearchRequest,
    GroundedResearchResponse,
    QueryExecutionRecord,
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
from agriculture_research.telemetry import (
    AgricultureMetricsRecorder,
    flush_telemetry,
    get_metrics_recorder,
    init_telemetry,
    workflow_span,
)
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
        init_telemetry(settings=self._settings)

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
        overall_start = time.perf_counter()
        surface = self._settings.agri_execution_surface
        metrics_rec = get_metrics_recorder()

        try:
            effective_mode = self._settings.resolve_execution_mode(request.mode)
        except ConfigurationError as cfg_err:
            fallback_mode = "live" if request.mode == "live" else "demo"
            metrics_rec.record_workflow_start(mode=fallback_mode, surface=surface)
            metrics_rec.record_workflow_failure(
                mode=fallback_mode,
                error_type=type(cfg_err).__name__,
                duration_seconds=max(0.0, time.perf_counter() - overall_start),
                surface=surface,
            )
            flush_telemetry()
            raise

        planner_backend, retrieval_backend, synthesis_backend = self._select_backends(
            effective_mode
        )

        warnings: list[str] = []
        active_model_name = (
            "deterministic-fixture" if effective_mode == "demo" else self._settings.gemini_model
        )
        if (
            effective_mode == "live"
            and self._planner_override is None
            and self._retrieval_override is None
        ):
            try:
                startup_service = InteractionsService(settings=self._settings)
                resolved_model, fallback_warn = await startup_service.validate_startup_models()
                active_model_name = resolved_model
                if fallback_warn:
                    warnings.append(fallback_warn)
                if isinstance(planner_backend, GeminiPlannerBackend):
                    planner_backend._interactions = startup_service
                if isinstance(retrieval_backend, GeminiSearchRetrievalBackend):
                    retrieval_backend._interactions = startup_service
                if isinstance(synthesis_backend, GeminiAnswerSynthesisBackend):
                    synthesis_backend._interactions = startup_service
            except ConfigurationError as cfg_err:
                metrics_rec.record_workflow_start(mode="live", surface=surface)
                metrics_rec.record_workflow_failure(
                    mode="live",
                    error_type=type(cfg_err).__name__,
                    duration_seconds=max(0.0, time.perf_counter() - overall_start),
                    surface=surface,
                )
                flush_telemetry()
                raise

        run_id = f"agri_{uuid.uuid4().hex[:12]}"
        started_at = datetime.now(UTC).isoformat()
        metrics_rec.record_workflow_start(mode=effective_mode, surface=surface)

        steps = [
            WorkflowStep(step_key=key, label=label, status=StepStatus.PENDING)
            for key, label in WORKFLOW_STAGES
        ]
        step_by_key = {s.step_key: s for s in steps}
        trace_model = WorkflowTrace(
            run_id=run_id,
            session_id=request.session_id,
            mode=effective_mode,
            model_used=active_model_name,
            started_at=started_at,
            steps=steps,
        )

        def emit_update(step: WorkflowStep) -> None:
            if on_step_update is not None:
                on_step_update(step, trace_model)

        try:
            root_attrs: dict[str, str] = {
                "research.mode": effective_mode,
                "workflow.stage": "workflow",
                "workflow.surface": surface,
                "gen_ai.request.model": active_model_name,
            }
            if request.session_id:
                root_attrs["workflow.session_id"] = request.session_id

            with workflow_span(
                "agriculture_research.workflow",
                run_id=run_id,
                attributes=root_attrs,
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
                        attributes={
                            "research.mode": effective_mode,
                            "workflow.stage": "request_interpretation",
                        },
                    ) as span:
                        initial_context = extract_context_deterministically(
                            request.question,
                            request.context_overrides,
                        )
                        span.set_attribute(
                            "research.provided_facts_count",
                            len(initial_context.provided_facts),
                        )
                        span.set_attribute(
                            "research.inferred_context_count",
                            len(initial_context.inferred_context),
                        )
                    dur_s = max(0.0, time.perf_counter() - t0)
                    s_interp.duration_ms = round(dur_s * 1000.0, 2)
                    s_interp.status = StepStatus.COMPLETED
                    s_interp.counts = {
                        "provided_facts": len(initial_context.provided_facts),
                        "inferred_context": len(initial_context.inferred_context),
                    }
                    s_interp.detail = (
                        f"Crop={initial_context.crop or 'unspecified'}, "
                        f"Soil={initial_context.soil_type or 'unspecified'}"
                    )
                    metrics_rec.record_stage_completion(
                        mode=effective_mode,
                        stage="request_interpretation",
                        status="completed",
                        duration_seconds=dur_s,
                        surface=surface,
                    )
                    emit_update(s_interp)
                except Exception as exc:
                    self._fail_step(
                        s_interp,
                        t0,
                        exc,
                        emit_update,
                        metrics_rec=metrics_rec,
                        mode=effective_mode,
                        surface=surface,
                    )
                    raise

                # 2. Planning (Research Question Decomposition + Missing Info)
                s_plan = step_by_key["planning"]
                s_plan.status = StepStatus.RUNNING
                emit_update(s_plan)
                t0 = time.perf_counter()
                plan: ResearchPlan
                try:
                    with workflow_span(
                        "agriculture_research.planning",
                        run_id=run_id,
                        attributes={
                            "research.mode": effective_mode,
                            "workflow.stage": "planning",
                        },
                    ) as span:
                        try:
                            plan = await planner_backend.build_plan(request)
                            s_plan.status = StepStatus.COMPLETED
                            span.set_attribute("workflow.status", "completed")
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
                            span.set_attribute("workflow.status", "degraded")
                            span.set_attribute("error.type", type(plan_exc).__name__)
                        span.set_attribute("research.question_count", len(plan.research_questions))
                        span.set_attribute(
                            "research.missing_info_count", len(plan.missing_information)
                        )
                    dur_s = max(0.0, time.perf_counter() - t0)
                    s_plan.duration_ms = round(dur_s * 1000.0, 2)
                    s_plan.counts = {
                        "questions": len(plan.research_questions),
                        "missing_info": len(plan.missing_information),
                    }
                    s_plan.detail = f"Generated {len(plan.research_questions)} research question(s)"
                    metrics_rec.record_stage_completion(
                        mode=effective_mode,
                        stage="planning",
                        status=s_plan.status.value,
                        duration_seconds=dur_s,
                        surface=surface,
                    )
                    emit_update(s_plan)
                except Exception as exc:
                    self._fail_step(
                        s_plan,
                        t0,
                        exc,
                        emit_update,
                        metrics_rec=metrics_rec,
                        mode=effective_mode,
                        surface=surface,
                    )
                    raise

                # 3. Query Generation
                s_query = step_by_key["query_generation"]
                s_query.status = StepStatus.RUNNING
                emit_update(s_query)
                t0 = time.perf_counter()
                try:
                    with workflow_span(
                        "agriculture_research.query_generation",
                        run_id=run_id,
                        attributes={
                            "research.mode": effective_mode,
                            "workflow.stage": "query_generation",
                        },
                    ) as span:
                        queries = list(plan.search_queries)
                        span.set_attribute("research.query_count", len(queries))
                    dur_s = max(0.0, time.perf_counter() - t0)
                    s_query.duration_ms = round(dur_s * 1000.0, 2)
                    s_query.status = StepStatus.COMPLETED
                    s_query.counts = {"queries": len(queries)}
                    s_query.detail = f"Prepared {len(queries)} trusted-source search query(ies)"
                    metrics_rec.record_stage_completion(
                        mode=effective_mode,
                        stage="query_generation",
                        status="completed",
                        duration_seconds=dur_s,
                        surface=surface,
                    )
                    emit_update(s_query)
                except Exception as exc:
                    self._fail_step(
                        s_query,
                        t0,
                        exc,
                        emit_update,
                        metrics_rec=metrics_rec,
                        mode=effective_mode,
                        surface=surface,
                    )
                    raise

                # 4. Retrieval
                s_ret = step_by_key["retrieval"]
                s_ret.status = StepStatus.RUNNING
                emit_update(s_ret)
                t0 = time.perf_counter()
                outcomes: list[QueryRetrievalOutcome] = []
                try:
                    with workflow_span(
                        "agriculture_research.retrieval",
                        run_id=run_id,
                        attributes={
                            "research.mode": effective_mode,
                            "workflow.stage": "retrieval",
                        },
                    ) as span:
                        failed_queries = 0
                        for sq in queries:
                            q_t0 = time.perf_counter()
                            try:
                                with workflow_span(
                                    "agriculture_research.query_retrieval",
                                    run_id=run_id,
                                    attributes={
                                        "research.mode": effective_mode,
                                        "workflow.stage": "retrieval",
                                        "research.query_id": sq.query_id,
                                        "research.question_id": sq.question_id,
                                    },
                                ) as q_span:
                                    outcome = await retrieval_backend.retrieve_for_query(
                                        sq, plan.context
                                    )
                                    if outcome.latency_ms <= 0.0:
                                        outcome.latency_ms = round(
                                            max(0.0, (time.perf_counter() - q_t0) * 1000.0), 2
                                        )
                                    q_span.set_attribute(
                                        "research.source_count", len(outcome.sources)
                                    )
                                    q_span.set_attribute(
                                        "workflow.status",
                                        "error"
                                        if outcome.error
                                        else ("degraded" if outcome.warning else "completed"),
                                    )
                            except Exception as q_exc:
                                safe_q_err = redact_secrets(str(q_exc))
                                outcome = QueryRetrievalOutcome(
                                    query=sq,
                                    latency_ms=round(
                                        max(0.0, (time.perf_counter() - q_t0) * 1000.0), 2
                                    ),
                                    model_used=active_model_name,
                                    grounding_status="failed",
                                    error=safe_q_err,
                                )
                                metrics_rec.record_grounding_failure(
                                    mode=effective_mode,
                                    error_type=type(q_exc).__name__,
                                    surface=surface,
                                )
                            if outcome.error:
                                failed_queries += 1
                            if outcome.model_used and outcome.model_used != "deterministic-fixture":
                                active_model_name = outcome.model_used
                            outcomes.append(outcome)

                        raw_source_count = sum(len(o.sources) for o in outcomes)
                        span.set_attribute("research.query_count", len(queries))
                        span.set_attribute("research.raw_source_count", raw_source_count)
                        span.set_attribute(
                            "workflow.status",
                            "degraded" if failed_queries > 0 else "completed",
                        )

                    dur_s = max(0.0, time.perf_counter() - t0)
                    s_ret.duration_ms = round(dur_s * 1000.0, 2)
                    s_ret.status = (
                        StepStatus.DEGRADED if failed_queries > 0 else StepStatus.COMPLETED
                    )
                    s_ret.counts = {
                        "queries_executed": len(queries) - failed_queries,
                        "queries_failed": failed_queries,
                        "raw_sources": raw_source_count,
                    }
                    s_ret.detail = (
                        f"Retrieved {raw_source_count} raw source hit(s) across "
                        f"{len(queries) - failed_queries}/{len(queries)} query(ies)"
                    )
                    metrics_rec.record_stage_completion(
                        mode=effective_mode,
                        stage="retrieval",
                        status=s_ret.status.value,
                        duration_seconds=dur_s,
                        surface=surface,
                    )
                    emit_update(s_ret)
                except Exception as exc:
                    self._fail_step(
                        s_ret,
                        t0,
                        exc,
                        emit_update,
                        metrics_rec=metrics_rec,
                        mode=effective_mode,
                        surface=surface,
                    )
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
                        attributes={
                            "research.mode": effective_mode,
                            "workflow.stage": "evidence_aggregation",
                        },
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
                        span.set_attribute("research.source_count", len(bundle.sources))
                        span.set_attribute("research.evidence_count", len(bundle.evidence_items))
                        span.set_attribute(
                            "research.duplicate_merge_count", bundle.duplicate_merges
                        )
                        span.set_attribute("research.claim_count", len(bundle.claims))

                    dur_s = max(0.0, time.perf_counter() - t0)
                    s_agg.duration_ms = round(dur_s * 1000.0, 2)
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
                    metrics_rec.record_stage_completion(
                        mode=effective_mode,
                        stage="evidence_aggregation",
                        status="completed",
                        duration_seconds=dur_s,
                        surface=surface,
                    )
                    emit_update(s_agg)
                except Exception as exc:
                    self._fail_step(
                        s_agg,
                        t0,
                        exc,
                        emit_update,
                        metrics_rec=metrics_rec,
                        mode=effective_mode,
                        surface=surface,
                    )
                    raise

                # 6. Deterministic Claim Verification
                s_ver = step_by_key["verification"]
                s_ver.status = StepStatus.RUNNING
                emit_update(s_ver)
                t0 = time.perf_counter()
                try:
                    with workflow_span(
                        "agriculture_research.verification",
                        run_id=run_id,
                        attributes={
                            "research.mode": effective_mode,
                            "workflow.stage": "verification",
                        },
                    ) as span:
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
                            1
                            for a in assessments
                            if a.status == VerificationStatus.PARTIALLY_SUPPORTED
                        )
                        conf_cnt = sum(
                            1 for a in assessments if a.status == VerificationStatus.CONFLICTING
                        )
                        unk_cnt = sum(
                            1 for a in assessments if a.status == VerificationStatus.UNKNOWN
                        )
                        suppressed_cnt = sum(
                            1
                            for a in assessments
                            if a.is_safety_suppressed
                            or (
                                not a.allow_as_established_finding
                                and a.status != VerificationStatus.CONFLICTING
                            )
                        )
                        span.set_attribute("research.claim_count", len(assessments))
                        span.set_attribute("research.supported_claim_count", sup_cnt)
                        span.set_attribute("research.partially_supported_claim_count", part_cnt)
                        span.set_attribute("research.conflicting_claim_count", conf_cnt)
                        span.set_attribute("research.unknown_claim_count", unk_cnt)
                        span.set_attribute("research.suppressed_claim_count", suppressed_cnt)

                    dur_s = max(0.0, time.perf_counter() - t0)
                    s_ver.duration_ms = round(dur_s * 1000.0, 2)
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
                    metrics_rec.record_stage_completion(
                        mode=effective_mode,
                        stage="verification",
                        status="completed",
                        duration_seconds=dur_s,
                        surface=surface,
                    )
                    metrics_rec.record_funnel_and_claims(
                        mode=effective_mode,
                        surface=surface,
                        questions_count=len(plan.research_questions),
                        queries_count=len(queries),
                        raw_sources_count=raw_source_count,
                        deduplicated_sources_count=len(bundle.sources),
                        evidence_items_count=len(bundle.evidence_items),
                        claims_total_count=len(assessments),
                        supported_count=sup_cnt,
                        partially_supported_count=part_cnt,
                        conflicting_count=conf_cnt,
                        unknown_count=unk_cnt,
                        suppressed_count=suppressed_cnt,
                    )
                    emit_update(s_ver)
                except Exception as exc:
                    self._fail_step(
                        s_ver,
                        t0,
                        exc,
                        emit_update,
                        metrics_rec=metrics_rec,
                        mode=effective_mode,
                        surface=surface,
                    )
                    raise

                # 7. Grounded Answer Composition
                s_ans = step_by_key["answer_composition"]
                s_ans.status = StepStatus.RUNNING
                emit_update(s_ans)
                t0 = time.perf_counter()
                try:
                    rq_text_by_id = {rq.question_id: rq.question for rq in plan.research_questions}
                    query_executions: list[QueryExecutionRecord] = []
                    for outcome in outcomes:
                        sq = outcome.query
                        q_status = (
                            StepStatus.FAILED
                            if outcome.error
                            else (
                                StepStatus.DEGRADED
                                if outcome.grounding_status == "empty"
                                else StepStatus.COMPLETED
                            )
                        )
                        dedup_sids = list(bundle.query_to_source_ids.get(sq.query_id, []))
                        query_executions.append(
                            QueryExecutionRecord(
                                query_id=sq.query_id,
                                question_id=sq.question_id,
                                research_question=rq_text_by_id.get(sq.question_id, ""),
                                query=sq.query,
                                status=q_status,
                                source_count=len(outcome.sources),
                                deduplicated_source_ids=dedup_sids,
                                executed_web_queries=list(outcome.executed_web_queries),
                                latency_ms=outcome.latency_ms,
                                model_used=outcome.model_used or active_model_name,
                                grounding_status=outcome.grounding_status,
                                used_fallback_model=outcome.used_fallback_model,
                                error=outcome.error,
                                warning=outcome.warning,
                            )
                        )

                    trace_model.model_used = active_model_name
                    trace_model.totals = {
                        "questions": len(plan.research_questions),
                        "queries": len(queries),
                        "sources_retrieved": raw_source_count,
                        "sources": len(bundle.sources),
                        "evidence_items": len(bundle.evidence_items),
                        "supported_claims": sup_cnt,
                        "partially_supported_claims": part_cnt,
                        "verified_claims": sup_cnt + part_cnt,
                        "conflicting_claims": conf_cnt,
                        "unknown_claims": unk_cnt,
                        "suppressed_claims": suppressed_cnt,
                    }
                    with workflow_span(
                        "agriculture_research.answer_composition",
                        run_id=run_id,
                        attributes={
                            "research.mode": effective_mode,
                            "workflow.stage": "answer_composition",
                        },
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
                            query_executions=query_executions,
                            model_used=active_model_name,
                            synthesis_backend=synthesis_backend,
                        )
                        span.set_attribute(
                            "research.supported_claim_count", len(response.key_findings)
                        )
                        span.set_attribute(
                            "research.missing_info_count",
                            len(response.missing_information),
                        )

                    dur_s = max(0.0, time.perf_counter() - t0)
                    s_ans.duration_ms = round(dur_s * 1000.0, 2)
                    s_ans.status = StepStatus.COMPLETED
                    s_ans.counts = {
                        "key_findings": len(response.key_findings),
                        "missing_information": len(response.missing_information),
                    }
                    s_ans.detail = f"Composed {len(response.key_findings)} grounded finding(s)"
                    total_elapsed_s = max(0.0, time.perf_counter() - overall_start)
                    trace_model.total_duration_ms = round(total_elapsed_s * 1000.0, 2)
                    metrics_rec.record_stage_completion(
                        mode=effective_mode,
                        stage="answer_composition",
                        status="completed",
                        duration_seconds=dur_s,
                        surface=surface,
                    )
                    emit_update(s_ans)
                except Exception as exc:
                    self._fail_step(
                        s_ans,
                        t0,
                        exc,
                        emit_update,
                        metrics_rec=metrics_rec,
                        mode=effective_mode,
                        surface=surface,
                    )
                    raise

                has_degraded = any(s.status == StepStatus.DEGRADED for s in steps)
                wf_status = "degraded" if has_degraded else "completed"
                trace_model.status = StepStatus.DEGRADED if has_degraded else StepStatus.COMPLETED
                root_span.set_attribute("workflow.status", wf_status)
                root_span.set_attribute("research.question_count", len(plan.research_questions))
                root_span.set_attribute("research.query_count", len(queries))
                root_span.set_attribute("research.source_count", len(bundle.sources))
                root_span.set_attribute("research.evidence_count", len(bundle.evidence_items))
                root_span.set_attribute("research.claim_count", len(assessments))
                root_span.set_attribute("research.supported_claim_count", sup_cnt)
                root_span.set_attribute("research.partially_supported_claim_count", part_cnt)
                root_span.set_attribute("research.conflicting_claim_count", conf_cnt)
                root_span.set_attribute("research.unknown_claim_count", unk_cnt)
                root_span.set_attribute("research.suppressed_claim_count", suppressed_cnt)

                metrics_rec.record_workflow_success(
                    mode=effective_mode,
                    status=wf_status,
                    duration_seconds=total_elapsed_s,
                    surface=surface,
                )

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
        except Exception as exc:
            metrics_rec.record_workflow_failure(
                mode=effective_mode,
                error_type=type(exc).__name__,
                duration_seconds=max(0.0, time.perf_counter() - overall_start),
                surface=surface,
            )
            raise
        finally:
            flush_telemetry()

    @staticmethod
    def _fail_step(
        step: WorkflowStep,
        t0: float,
        exc: Exception,
        emit_update: Callable[[WorkflowStep], None],
        *,
        metrics_rec: AgricultureMetricsRecorder,
        mode: str,
        surface: str,
    ) -> None:
        dur_s = max(0.0, time.perf_counter() - t0)
        step.duration_ms = round(dur_s * 1000.0, 2)
        step.status = StepStatus.FAILED
        step.error = redact_secrets(str(exc))
        metrics_rec.record_stage_completion(
            mode=mode,
            stage=step.step_key,
            status="failed",
            duration_seconds=dur_s,
            surface=surface,
        )
        emit_update(step)
