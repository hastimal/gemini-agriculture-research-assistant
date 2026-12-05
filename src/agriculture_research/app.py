"""Streamlit 'Crop Research Journey' user interface for Evidence-Grounded Crop Research."""

from __future__ import annotations

import asyncio
from typing import Literal

import streamlit as st

from agriculture_research.adk import CropResearchAgent
from agriculture_research.answer import build_evidence_table_rows
from agriculture_research.config import ConfigurationError, get_settings, redact_secrets
from agriculture_research.demo import DEMO_PRESETS, PRIMARY_DEMO_QUESTION
from agriculture_research.models import (
    SOURCE_TYPE_LABELS,
    AgriculturalContext,
    CropResearchRequest,
    GroundedResearchResponse,
    StepStatus,
    VerificationStatus,
    WorkflowStep,
    WorkflowTrace,
)
from agriculture_research.telemetry import (
    InMemoryTelemetryStore,
    get_active_otlp_endpoint,
    init_telemetry,
)

STATUS_BADGES: dict[VerificationStatus, str] = {
    VerificationStatus.SUPPORTED: "✅ SUPPORTED",
    VerificationStatus.PARTIALLY_SUPPORTED: "🟡 PARTIALLY_SUPPORTED",
    VerificationStatus.CONFLICTING: "⚠️ CONFLICTING",
    VerificationStatus.UNKNOWN: "❓ UNKNOWN (Suppressed)",
}

STEP_ICONS: dict[StepStatus, str] = {
    StepStatus.PENDING: "⏳",
    StepStatus.RUNNING: "🔄",
    StepStatus.COMPLETED: "✅",
    StepStatus.DEGRADED: "⚠️",
    StepStatus.FAILED: "❌",
}


def build_context_overrides_from_inputs(
    *,
    crop: str,
    location: str,
    soil_type: str,
    growth_stage: str,
    climate: str,
    management_objective: str,
    constraints_raw: str,
) -> AgriculturalContext | None:
    """Convert editable UI crop-context inputs into an AgriculturalContext override if non-empty."""
    constraints = [c.strip() for c in constraints_raw.split(",") if c.strip()]
    ctx = AgriculturalContext(
        crop=crop,
        location=location,
        soil_type=soil_type,
        growth_stage=growth_stage,
        climate=climate,
        management_objective=management_objective,
        constraints=constraints,
    )
    has_values = any(
        [
            ctx.crop,
            ctx.location,
            ctx.soil_type,
            ctx.growth_stage,
            ctx.climate,
            ctx.management_objective,
            bool(ctx.constraints),
        ]
    )
    return ctx if has_values else None


def _sync_preset_to_session(preset_index: int) -> None:
    preset = DEMO_PRESETS[preset_index]
    st.session_state["question_input"] = preset.question
    st.session_state["ctx_crop"] = preset.crop
    st.session_state["ctx_location"] = preset.location
    st.session_state["ctx_soil"] = preset.soil_type
    st.session_state["ctx_stage"] = preset.growth_stage
    st.session_state["ctx_climate"] = preset.climate
    st.session_state["ctx_objective"] = preset.management_objective
    st.session_state["ctx_constraints"] = preset.constraints


def _init_session_defaults() -> None:
    if "question_input" not in st.session_state:
        _sync_preset_to_session(0)
    if "research_response" not in st.session_state:
        st.session_state["research_response"] = None
    if "research_error" not in st.session_state:
        st.session_state["research_error"] = None


def _render_trace_steps(trace: WorkflowTrace) -> None:
    cols = st.columns(len(trace.steps))
    for col, step in zip(cols, trace.steps, strict=False):
        icon = STEP_ICONS.get(step.status, "•")
        with col:
            st.markdown(f"**{icon} {step.label}**")
            st.caption(f"`{step.status.value}` · {step.duration_ms:.1f} ms")


def _render_response(response: GroundedResearchResponse) -> None:
    mode_banner = (
        "🧪 **Demo Mode (Deterministic Offline Fixtures)** — Running without live API calls."
        if response.mode_used == "demo"
        else "🌐 **Live Gemini + Google Search Grounding Mode** — Grounded in real-time "
        "web retrieval."
    )
    st.info(mode_banner)

    if response.warnings:
        for warn in response.warnings:
            st.warning(warn)

    # Metrics overview
    sup_cnt = sum(1 for a in response.claim_assessments if a.status == VerificationStatus.SUPPORTED)
    part_cnt = sum(
        1 for a in response.claim_assessments if a.status == VerificationStatus.PARTIALLY_SUPPORTED
    )
    conf_cnt = sum(
        1 for a in response.claim_assessments if a.status == VerificationStatus.CONFLICTING
    )
    unk_cnt = sum(1 for a in response.claim_assessments if a.status == VerificationStatus.UNKNOWN)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Research Questions", len(response.research_questions))
    m2.metric("Trusted Sources", len(response.sources))
    m3.metric("Supported / Partial", f"{sup_cnt} / {part_cnt}")
    m4.metric("Conflicting Claims", conf_cnt)
    m5.metric("Unknown / Suppressed", unk_cnt)

    # 1. Grounded Response Panel
    st.subheader("1. Grounded Research Synthesis")
    with st.container(border=True):
        st.markdown("#### Direct Research Summary")
        st.write(response.summary)

        st.markdown("#### Source-Supported Findings (Verified)")
        if response.key_findings:
            for finding in response.key_findings:
                badge = STATUS_BADGES[finding.status]
                st.markdown(f"- **{badge}** — {finding.finding_text}")
                if finding.caveat:
                    st.caption(f"  ↳ Scope note: {finding.caveat}")
        else:
            st.info(
                "No claims met the verification threshold to be presented as established findings."
            )

        st.markdown(
            "#### Model-Generated Synthesis *(Interpretive — Distinct from Direct Source Facts)*"
        )
        for note in response.model_synthesis:
            st.markdown(f"- {note}")

        if response.unknown_or_unverified:
            st.markdown("#### Unknown or Suppressed Claims *(Excluded from Established Findings)*")
            for unk in response.unknown_or_unverified:
                st.markdown(f"- ❓ {unk}")

    # 2. Conflicting Evidence & Missing Information Panels
    col_conf, col_miss = st.columns(2)
    with col_conf:
        st.subheader("2. Conflicting Evidence & Trade-Offs")
        with st.container(border=True):
            if response.conflicting_findings:
                for conflict in response.conflicting_findings:
                    st.warning(conflict)
            else:
                st.caption(
                    "No direct contradictions detected among retrieved sources for this run."
                )

    with col_miss:
        st.subheader("3. Missing Local Information")
        with st.container(border=True):
            for item in response.missing_information:
                imp_tag = item.importance.upper()
                st.markdown(f"**[{imp_tag}] {item.field_name.replace('_', ' ').title()}**")
                st.markdown(f"- *What is missing:* {item.description}")
                st.markdown(f"- *Why it matters:* {item.why_it_matters}")
                st.caption(f"How to collect: {item.how_to_collect}")

    # 4. Evidence & Claim-Verification Table
    st.subheader("4. Evidence & Claim-Verification Table")
    table_rows = build_evidence_table_rows(response)
    for row in table_rows:
        status_enum = VerificationStatus(row["status"])
        row["status"] = STATUS_BADGES[status_enum]
    st.dataframe(table_rows, width="stretch", hide_index=True)

    with st.expander("Inspect Retrieved Facts vs. Model Interpretation (Provenance Detail)"):
        for ev in response.evidence_items:
            st.markdown(
                f"**{ev.evidence_id}** (Source `{ev.source_id}` · Stance: `{ev.stance}` · "
                f"Questions: `{', '.join(ev.question_ids)}`)"
            )
            st.markdown(f"- **Retrieved Fact:** {ev.extracted_fact}")
            if ev.direct_snippet:
                st.markdown(f'- **Source Snippet:** *"{ev.direct_snippet}"*')
            if ev.model_interpretation:
                st.caption(f"Model Interpretation (separated): {ev.model_interpretation}")

    # 5. Research Plan & Search Queries
    st.subheader("5. Research Plan & Generated Search Queries")
    p_col1, p_col2 = st.columns(2)
    with p_col1, st.container(border=True):
        st.markdown("##### Provided Facts *(User-Stated)*")
        if response.context.provided_facts:
            for fact in response.context.provided_facts:
                st.markdown(f"- {fact}")
        else:
            st.caption("No explicit agronomic facts stated beyond general query.")

        st.markdown("##### Inferred Context *(Domain Framing — Unconfirmed Locally)*")
        if response.context.inferred_context:
            for inf in response.context.inferred_context:
                st.markdown(f"- {inf}")
        else:
            st.caption("No inferred domain assumptions added.")

    with p_col2, st.container(border=True):
        st.markdown("##### Decomposed Research Questions & Search Queries")
        sq_by_rq = {sq.question_id: sq for sq in response.search_queries}
        for rq in response.research_questions:
            st.markdown(f"**{rq.question_id}** (`{rq.focus_area}`): {rq.question}")
            paired_sq = sq_by_rq.get(rq.question_id)
            if paired_sq:
                st.code(paired_sq.query, language="text")
        if response.executed_web_queries:
            st.caption("Executed grounding queries: " + " | ".join(response.executed_web_queries))

    # 6. Sources Consulted
    st.subheader("6. Trusted Agricultural Sources Consulted")
    if response.sources:
        for src in response.sources:
            dup_label = (
                f" · Consolidated {src.duplicate_count} duplicate hits"
                if src.duplicate_count > 1
                else ""
            )
            with st.container(border=True):
                pub_str = src.publication_date or "Unspecified"
                type_lbl = SOURCE_TYPE_LABELS[src.source_type]
                st.markdown(
                    f"**[{src.source_id}] {src.title}**  \n"
                    f"Publisher: **{src.publisher}** · Category: `{type_lbl}` "
                    f"(Tier {src.authority_tier}) · Published: `{pub_str}` · "
                    f"Retrieved: `{src.retrieval_date}` · "
                    f"Scope: `{src.geographic_scope}`{dup_label}  \n"
                    f"Canonical URL: {src.canonical_url}"
                )
    else:
        st.warning("No verifiable sources were returned during retrieval.")

    # 7. Next Questions, Professional Consultation, Limitations & Responsible Use
    st.subheader("7. Next Investigation Questions, Consultation & Limitations")
    n_col1, n_col2 = st.columns(2)
    with n_col1, st.container(border=True):
        st.markdown("##### Questions to Investigate Next on Your Farm / Site")
        for nq in response.next_questions:
            st.markdown(f"- {nq}")
        st.markdown("##### Matters Requiring a Qualified Local Agricultural Professional")
        for pm in response.professional_consultation_matters:
            st.markdown(f"- {pm}")
    with n_col2, st.container(border=True):
        st.markdown("##### Workflow & Evidence Limitations")
        for lim in response.limitations:
            st.markdown(f"- {lim}")
        st.info(response.responsible_use_notice)

    # 8. Expandable Workflow Execution Trace & OpenTelemetry Spans
    with st.expander(
        f"🔍 Workflow Execution Trace & OpenTelemetry Spans (Run ID: {response.trace.run_id} · "
        f"Total: {response.trace.total_duration_ms:.1f} ms)",
        expanded=False,
    ):
        if get_active_otlp_endpoint():
            gf_base = get_settings().grafana_url.rstrip("/")
            st.caption(
                f"📡 OTLP export active (`{get_active_otlp_endpoint()}`) · "
                f"[Open Grafana Overview Dashboard]({gf_base}/d/agriculture-research-overview) · "
                f"[Explore Trace `{response.trace.trace_id or ''}` in Tempo]({gf_base}/explore)"
            )
        step_rows = [
            {
                "step": s.label,
                "status": s.status.value,
                "duration_ms": s.duration_ms,
                "counts": ", ".join(f"{k}={v}" for k, v in s.counts.items()),
                "detail": s.detail or "",
                "error": s.error or "",
            }
            for s in response.trace.steps
        ]
        st.dataframe(step_rows, width="stretch", hide_index=True)

        spans = InMemoryTelemetryStore.get_instance().get_spans_for_run(response.trace.run_id)
        if spans:
            st.markdown("##### Recorded OpenTelemetry Spans (Sanitized)")
            span_rows = [
                {
                    "span_name": sp.name,
                    "status": sp.status,
                    "duration_ms": sp.duration_ms,
                    "span_id": sp.span_id,
                    "attributes": ", ".join(f"{k}={v}" for k, v in sp.attributes.items()),
                }
                for sp in spans
            ]
            st.dataframe(span_rows, width="stretch", hide_index=True)


def render_app() -> None:
    """Render the Streamlit Crop Research Journey application."""
    settings = get_settings().model_copy(update={"agri_execution_surface": "ui"})
    init_telemetry(settings=settings)
    _init_session_defaults()

    st.set_page_config(
        page_title="Gemini Agriculture Research Assistant",
        page_icon="🌱",
        layout="wide",
    )

    st.title("🌱 Gemini Agriculture Research Assistant")
    st.markdown(
        "*From complex crop questions to transparent, evidence-grounded research.*  \n"
        "Built with **Gemini**, **Google ADK**, **Google Search Grounding**, and "
        "**deterministic claim verification**. "
        "This tool is a **research assistant, not an autonomous "
        "agronomist**—consequential field decisions stay under human control."
    )

    top_left, top_right = st.columns([3, 2])
    with top_right:
        preset_titles = [p.title for p in DEMO_PRESETS]
        selected_preset_idx = st.selectbox(
            "Example-Question Loader",
            options=list(range(len(preset_titles))),
            format_func=lambda idx: preset_titles[idx],
            index=0,
            key="preset_selector",
        )
        if st.button("Load Selected Example", width="stretch"):
            _sync_preset_to_session(int(selected_preset_idx))

        default_mode_idx = 0 if settings.has_live_credentials() else 1
        mode_choice = st.selectbox(
            "Execution Mode",
            options=["auto", "demo", "live"],
            index=default_mode_idx,
            format_func=lambda m: {
                "auto": "Auto (Live if GEMINI_API_KEY configured, else Demo)",
                "demo": "Demo Mode (Deterministic Offline Fixtures — No API Key Required)",
                "live": "Live Mode (Gemini + Google Search Grounding)",
            }[m],
            key="execution_mode_select",
        )
        if not settings.has_live_credentials():
            st.caption(
                "ℹ️ `GEMINI_API_KEY` not detected in environment; Demo Mode runs out-of-the-box."
            )

    with top_left:
        question = st.text_area(
            "Crop Research Question",
            height=135,
            placeholder=PRIMARY_DEMO_QUESTION,
            key="question_input",
        )

    with st.expander("🌾 Editable Crop & Field Context (Optional Overrides)", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            crop_val = st.text_input("Crop", key="ctx_crop", placeholder="e.g., tomato")
            soil_val = st.text_input("Soil Type", key="ctx_soil", placeholder="e.g., clay")
        with c2:
            loc_val = st.text_input(
                "Location",
                key="ctx_location",
                placeholder="e.g., Davis, California",
            )
            stage_val = st.text_input(
                "Growth Stage",
                key="ctx_stage",
                placeholder="e.g., flowering / fruit set",
            )
        with c3:
            climate_val = st.text_input(
                "Weather or Drought Context",
                key="ctx_climate",
                placeholder="e.g., severe mid-season drought",
            )
            objective_val = st.text_input(
                "Management Objective",
                key="ctx_objective",
                placeholder="e.g., conserve water while preventing BER",
            )
        with c4:
            constraints_val = st.text_area(
                "Constraints (comma-separated)",
                key="ctx_constraints",
                height=108,
                placeholder="e.g., limited water allocation, surface drip",
            )

    run_clicked = st.button("🔬 Run Crop Research Journey", type="primary", width="stretch")

    if run_clicked:
        if not question or len(question.strip()) < 5:
            st.session_state["research_error"] = (
                "Please enter a crop research question of at least 5 characters."
            )
            st.session_state["research_response"] = None
        else:
            overrides = build_context_overrides_from_inputs(
                crop=crop_val,
                location=loc_val,
                soil_type=soil_val,
                growth_stage=stage_val,
                climate=climate_val,
                management_objective=objective_val,
                constraints_raw=constraints_val,
            )
            progress_box = st.empty()

            def handle_step(_step: WorkflowStep, live_trace: WorkflowTrace) -> None:
                with progress_box.container(border=True):
                    _render_trace_steps(live_trace)

            try:
                typed_mode: Literal["auto", "demo", "live"] = (
                    "demo"
                    if mode_choice == "demo"
                    else ("live" if mode_choice == "live" else "auto")
                )
                req = CropResearchRequest(
                    question=question,
                    context_overrides=overrides,
                    mode=typed_mode,
                    max_questions=settings.agri_max_research_questions,
                )
                agent = CropResearchAgent(settings=settings)
                result = asyncio.run(agent.research(req, on_step_update=handle_step))
                st.session_state["research_response"] = result
                st.session_state["research_error"] = None
                progress_box.empty()
            except ConfigurationError as cfg_err:
                progress_box.empty()
                st.session_state["research_error"] = redact_secrets(str(cfg_err))
                st.session_state["research_response"] = None
            except Exception as exc:
                progress_box.empty()
                st.session_state["research_error"] = (
                    f"Research workflow failed safely: {redact_secrets(str(exc))}"
                )
                st.session_state["research_response"] = None

    if st.session_state.get("research_error"):
        st.error(st.session_state["research_error"])

    active_response: GroundedResearchResponse | None = st.session_state.get("research_response")
    if active_response is not None:
        _render_response(active_response)
    elif not st.session_state.get("research_error"):
        st.caption(
            "Click **🔬 Run Crop Research Journey** above to execute the full context extraction, "
            "trusted-source retrieval, claim verification, and grounded synthesis pipeline."
        )


if __name__ == "__main__":
    render_app()
