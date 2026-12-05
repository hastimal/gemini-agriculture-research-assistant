"""Tab 1: Research — Compact two-stage input, 10 KPI cards, and progressive disclosure."""

from __future__ import annotations

import asyncio
from typing import Literal

import streamlit as st

from agriculture_research.adk import CropResearchAgent
from agriculture_research.config import ConfigurationError, Settings, redact_secrets
from agriculture_research.demo import DEMO_PRESETS, PRIMARY_DEMO_QUESTION
from agriculture_research.models import (
    CropResearchRequest,
    GroundedResearchResponse,
    StepStatus,
    VerificationStatus,
    WorkflowStep,
    WorkflowTrace,
    compute_run_kpis,
)
from agriculture_research.ui.state import (
    build_context_overrides_from_inputs,
    register_completed_run,
    sync_preset_to_session,
)

STEP_ICONS: dict[StepStatus, str] = {
    StepStatus.PENDING: "⏳",
    StepStatus.RUNNING: "🔄",
    StepStatus.COMPLETED: "✅",
    StepStatus.DEGRADED: "⚠️",
    StepStatus.FAILED: "❌",
}

FINDING_BADGES: dict[VerificationStatus, str] = {
    VerificationStatus.SUPPORTED: "🟢 SUPPORTED",
    VerificationStatus.PARTIALLY_SUPPORTED: "🟡 PARTIALLY SUPPORTED",
    VerificationStatus.CONFLICTING: "🟠 CONFLICTING",
    VerificationStatus.UNKNOWN: "⚪ UNKNOWN",
}


def _render_live_step_strip(trace: WorkflowTrace) -> None:
    cols = st.columns(len(trace.steps))
    for col, step in zip(cols, trace.steps, strict=False):
        icon = STEP_ICONS.get(step.status, "•")
        with col:
            short_lbl = step.label.split("&")[0].strip()
            st.caption(f"{icon} **{short_lbl}**  \n`{step.duration_ms:.0f} ms`")


def render_research_tab(
    *,
    settings: Settings,
    selected_run: GroundedResearchResponse | None,
) -> GroundedResearchResponse | None:
    """Render the primary Research input form and progressive-disclosure executive synthesis."""
    is_running = bool(st.session_state.get("research_is_running", False))

    with st.container(border=True):
        in_left, in_right = st.columns([7, 3])
        with in_right:
            preset_titles = [p.title for p in DEMO_PRESETS]
            p_col, b_col = st.columns([65, 35], vertical_alignment="bottom")
            with p_col:
                selected_preset_idx = st.selectbox(
                    "Example Preset",
                    options=list(range(len(preset_titles))),
                    format_func=lambda idx: preset_titles[idx],
                    index=0,
                    key="preset_selector",
                )
            with b_col:
                if st.button(
                    "Load Preset",
                    use_container_width=True,
                    disabled=is_running,
                    help="Load this example question and its crop context.",
                    key="load_preset_btn",
                ):
                    sync_preset_to_session(int(selected_preset_idx))
                    st.session_state["preset_loaded_notice"] = True

            if st.session_state.pop("preset_loaded_notice", False):
                st.caption("Preset loaded.")

            if settings.agri_research_mode == "demo" or not settings.has_live_credentials():
                default_mode_idx = 1
            elif settings.agri_research_mode == "live":
                default_mode_idx = 2
            else:
                default_mode_idx = 0
            mode_choice = st.selectbox(
                "Execution Mode",
                options=["auto", "demo", "live"],
                index=default_mode_idx,
                format_func=lambda m: {
                    "auto": "Auto (Live if key set, else Demo)",
                    "demo": "Demo — Deterministic offline evidence",
                    "live": "Live — Gemini + Google Search",
                }[m],
                key="execution_mode_select",
            )
            if not settings.has_live_credentials():
                st.caption("Demo mode active (no GEMINI_API_KEY required).")
            else:
                st.caption(
                    f"Model: `{settings.gemini_model}` "
                    f"(fallback `{settings.gemini_fallback_model}`)"
                )
        with in_left:
            question = st.text_area(
                "Crop Research Question",
                height=138,
                placeholder=PRIMARY_DEMO_QUESTION,
                key="question_input",
            )

        with st.expander("🌾 Advanced Crop & Field Context (Optional Overrides)", expanded=False):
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
                    "Weather / Drought Context",
                    key="ctx_climate",
                    placeholder="e.g., mid-season drought",
                )
                objective_val = st.text_input(
                    "Management Objective",
                    key="ctx_objective",
                    placeholder="e.g., conserve water, prevent BER",
                )
            with c4:
                constraints_val = st.text_area(
                    "Constraints (comma-separated)",
                    key="ctx_constraints",
                    height=104,
                    placeholder="e.g., limited water allocation, surface drip",
                )

        run_clicked = st.button(
            "Run Crop Research",
            type="primary",
            use_container_width=True,
            key="run_research_primary_btn",
        )

    if run_clicked:
        if not question or len(question.strip()) < 5:
            st.session_state["research_error"] = (
                "Please enter a crop research question of at least 5 characters."
            )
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
                    _render_live_step_strip(live_trace)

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
                    session_id=str(st.session_state.get("ui_session_id") or ""),
                )
                st.session_state["research_is_running"] = True
                agent = CropResearchAgent(settings=settings)
                result = asyncio.run(agent.research(req, on_step_update=handle_step))
                st.session_state["research_is_running"] = False
                progress_box.empty()
                register_completed_run(result)
                st.rerun()
            except ConfigurationError as cfg_err:
                st.session_state["research_is_running"] = False
                progress_box.empty()
                st.session_state["research_error"] = redact_secrets(str(cfg_err))
            except Exception as exc:
                st.session_state["research_is_running"] = False
                progress_box.empty()
                st.session_state["research_error"] = (
                    f"Research workflow failed safely: {redact_secrets(str(exc))}"
                )

    if st.session_state.get("research_error"):
        st.error(st.session_state["research_error"])

    if selected_run is None:
        with st.container(border=True):
            st.markdown("**Ask → Research → Inspect evidence**")
            st.caption("The remaining tabs populate after your first completed research run.")
        return None

    if selected_run.warnings:
        with st.expander(f"⚠️ Operational Notices ({len(selected_run.warnings)})", expanded=False):
            for warn in selected_run.warnings:
                st.warning(warn)

    # 10 Accurate, Separate Summary KPI Cards (2 compact rows of 5)
    kpis = compute_run_kpis(selected_run)
    r1 = st.columns(5)
    r1[0].metric("Research Questions", kpis.research_questions)
    r1[1].metric("Search Queries", kpis.search_queries)
    r1[2].metric("Sources", kpis.sources_deduplicated)
    r1[3].metric("Evidence", kpis.evidence_items)
    r1[4].metric("Duration", f"{kpis.duration_ms / 1000.0:.2f}s")

    r2 = st.columns(5)
    r2[0].metric("Supported", kpis.supported_claims)
    r2[1].metric("Partially Supported", kpis.partially_supported_claims)
    r2[2].metric("Conflicting", kpis.conflicting_claims)
    r2[3].metric("Unknown", kpis.unknown_claims)
    r2[4].metric("Suppressed", kpis.suppressed_unsafe_claims)

    # Executive Summary (Expanded by Default)
    with st.container(border=True):
        st.markdown("#### Executive Research Summary")
        st.write(selected_run.summary)
        ctx_bits = [
            f"**Crop:** `{selected_run.context.crop or 'unspecified'}`",
            f"**Soil:** `{selected_run.context.soil_type or 'unspecified'}`",
            f"**Stage:** `{selected_run.context.growth_stage or 'unspecified'}`",
            f"**Location:** `{selected_run.context.location or 'unspecified'}`",
        ]
        st.caption(" · ".join(ctx_bits))

    # Progressive Disclosure Sections (collapsed by default for clean scanning)
    with st.expander(
        f"Key Source-Supported Findings ({len(selected_run.key_findings)}) & Model Synthesis",
        expanded=False,
    ):
        if selected_run.key_findings:
            for f in selected_run.key_findings:
                badge = FINDING_BADGES.get(f.status, f.status.value)
                st.markdown(f"- **{badge}** — {f.finding_text}")
                if f.caveat:
                    st.caption(f"  ↳ Conditional scope: {f.caveat}")
        else:
            st.info(
                "No candidate claims met the authority and alignment thresholds for established "
                "findings in this run. Inspect **4. Verification** for per-claim details."
            )

        if selected_run.model_synthesis:
            st.markdown("##### Model Synthesis *(Interpretive — Distinct from Retrieved Facts)*")
            for note in selected_run.model_synthesis:
                st.markdown(f"- {note}")

    with st.expander(
        f"Conflicting Findings & Trade-Offs ({len(selected_run.conflicting_findings)})",
        expanded=False,
    ):
        if selected_run.conflicting_findings:
            for cf in selected_run.conflicting_findings:
                st.warning(cf)
        else:
            st.caption("No direct contradictions detected across retrieved sources.")

    with st.expander(
        f"Missing Local Information ({len(selected_run.missing_information)})",
        expanded=False,
    ):
        for item in selected_run.missing_information:
            imp = item.importance.upper()
            st.markdown(
                f"- **[{imp}] {item.field_name.replace('_', ' ').title()}**: "
                f"{item.description} *(Collect via: {item.how_to_collect})*"
            )

    with st.expander(
        f"Recommended Next Questions ({len(selected_run.next_questions)})",
        expanded=False,
    ):
        for nq in selected_run.next_questions:
            st.markdown(f"- {nq}")
        st.markdown("##### Professional Agronomic Consultation")
        for pm in selected_run.professional_consultation_matters:
            st.markdown(f"- {pm}")

    with st.expander(
        f"Limitations & Responsible-Use Notice ({len(selected_run.limitations)})",
        expanded=False,
    ):
        st.markdown("**User-Provided Facts:**")
        for pf in selected_run.context.provided_facts or ["None explicitly stated."]:
            st.markdown(f"- {pf}")
        st.markdown("**Domain Inferences (Unconfirmed Locally):**")
        for inf in selected_run.context.inferred_context or ["None inferred."]:
            st.markdown(f"- {inf}")
        st.markdown("**Workflow & Evidence Limitations:**")
        for lim in selected_run.limitations:
            st.markdown(f"- {lim}")
        st.info(selected_run.responsible_use_notice)
    return selected_run
