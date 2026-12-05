"""Application shell, agriculture-inspired CSS theme, compact header, and empty states."""

from __future__ import annotations

import html

import streamlit as st

from agriculture_research.config import Settings
from agriculture_research.models import GroundedResearchResponse, StepStatus
from agriculture_research.tempo_client import (
    build_grafana_exact_trace_url,
    build_grafana_tempo_explore_url,
)
from agriculture_research.ui.state import (
    clear_all_session_history,
    export_run_json,
    list_session_runs,
    select_run_by_id,
)

AGRI_THEME_CSS = """
<style>
:root {
    --agri-green: #2d6a4f;
    --agri-green-soft: rgba(45, 106, 79, 0.14);
    --agri-earth: #8c5a2b;
    --agri-earth-soft: rgba(140, 90, 43, 0.14);
    --agri-amber: #b45309;
    --agri-red: #b91c1c;
    --agri-border: rgba(128, 138, 132, 0.28);
}

.block-container {
    padding-top: 2.9rem !important;
    padding-bottom: 2.2rem !important;
    max-width: 1380px !important;
}

div[data-testid="stMetric"] {
    padding: 0.55rem 0.75rem !important;
    border-radius: 10px !important;
    border: 1px solid var(--agri-border) !important;
    background: rgba(127, 140, 132, 0.05) !important;
}

div[data-testid="stMetricLabel"] p {
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.01em !important;
}

div[data-testid="stMetricValue"] {
    font-size: 1.32rem !important;
    font-weight: 700 !important;
}

.agri-shell {
    border: 1px solid var(--agri-border);
    border-radius: 12px;
    padding: 0.85rem 1.1rem;
    margin-bottom: 0.75rem;
    background: linear-gradient(135deg, rgba(45, 106, 79, 0.09), rgba(140, 90, 43, 0.06));
}

.agri-shell-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
}

.agri-brand-title {
    font-size: 1.35rem;
    font-weight: 700;
    margin: 0;
    line-height: 1.25;
}

.agri-brand-tagline {
    font-size: 0.85rem;
    opacity: 0.84;
    margin: 0.15rem 0 0 0;
}

.agri-badge-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.42rem;
    margin-top: 0.6rem;
}

.agri-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.28rem;
    padding: 0.18rem 0.56rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    border: 1px solid var(--agri-border);
    white-space: nowrap;
}

.agri-badge-green {
    background: rgba(45, 106, 79, 0.18);
    border-color: rgba(45, 106, 79, 0.45);
}

.agri-badge-earth {
    background: rgba(140, 90, 43, 0.18);
    border-color: rgba(140, 90, 43, 0.45);
}

.agri-badge-amber {
    background: rgba(180, 83, 9, 0.18);
    border-color: rgba(180, 83, 9, 0.45);
}

.agri-badge-neutral {
    background: rgba(128, 138, 132, 0.13);
}

.agri-obs-links {
    display: inline-flex;
    flex-wrap: wrap;
    gap: 0.55rem;
    font-size: 0.78rem;
}

.agri-obs-links a {
    text-decoration: none;
    padding: 0.2rem 0.58rem;
    border-radius: 8px;
    border: 1px solid var(--agri-border);
    font-weight: 600;
}

.agri-obs-links a:hover {
    border-color: var(--agri-green);
}

.agri-card-subtle {
    border: 1px solid var(--agri-border);
    border-radius: 10px;
    padding: 0.7rem 0.9rem;
    margin-bottom: 0.55rem;
    background: rgba(127, 140, 132, 0.04);
}

.agri-journey-flow {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.5rem;
    margin: 0.5rem 0 0.9rem 0;
}

.agri-journey-node {
    border: 1px solid var(--agri-border);
    border-left: 4px solid var(--agri-green);
    border-radius: 9px;
    padding: 0.5rem 0.68rem;
    background: rgba(45, 106, 79, 0.06);
}

.agri-journey-node-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    opacity: 0.78;
}

.agri-journey-node-val {
    font-size: 1.05rem;
    font-weight: 700;
    margin-top: 0.1rem;
}

button[data-baseweb="tab"] {
    font-weight: 600 !important;
    padding-top: 0.45rem !important;
    padding-bottom: 0.45rem !important;
}
</style>
"""


def inject_theme_css() -> None:
    """Inject restrained agriculture-inspired theme CSS once per page render."""
    st.markdown(AGRI_THEME_CSS, unsafe_allow_html=True)


def render_app_shell_header(
    *,
    settings: Settings,
    selected_run: GroundedResearchResponse | None,
) -> GroundedResearchResponse | None:
    """Render compact branded header, status/ID badges, observability links, and run selector."""
    grafana_base = settings.grafana_url.rstrip("/")
    prom_base = settings.prometheus_url.rstrip("/")
    adk_base = settings.adk_dev_ui_url.rstrip("/")

    if selected_run is not None:
        mode_text = "LIVE GROUNDING" if selected_run.mode_used == "live" else "DEMO FIXTURES"
        mode_cls = "agri-badge-green" if selected_run.mode_used == "live" else "agri-badge-earth"
        model_label = selected_run.model_used
        st_val = selected_run.trace.status
        status_text = st_val.value.upper()
        status_cls = (
            "agri-badge-green"
            if st_val == StepStatus.COMPLETED
            else ("agri-badge-amber" if st_val == StepStatus.DEGRADED else "agri-badge-neutral")
        )
        run_id_str = selected_run.trace.run_id
        trace_id_str = selected_run.trace.trace_id or "pending"
        trace_short = f"{trace_id_str[:16]}…" if len(trace_id_str) > 18 else trace_id_str
        exact_trace_href = build_grafana_exact_trace_url(grafana_base, selected_run.trace.trace_id)
    else:
        has_live = settings.has_live_credentials()
        mode_text = "READY (LIVE CAPABLE)" if has_live else "READY (DEMO DEFAULT)"
        mode_cls = "agri-badge-green" if has_live else "agri-badge-earth"
        model_label = settings.gemini_model if has_live else f"{settings.gemini_model} / demo"
        status_text = "IDLE"
        status_cls = "agri-badge-neutral"
        run_id_str = "none"
        trace_id_str = "none"
        trace_short = "none"
        exact_trace_href = build_grafana_tempo_explore_url(grafana_base)

    esc = html.escape
    header_html = f"""
    <div class="agri-shell">
      <div class="agri-shell-top">
        <div>
          <p class="agri-brand-title">🌱 Crop Research Assistant</p>
          <p class="agri-brand-tagline">
            From complex crop questions to transparent, evidence-grounded research ·
            Human-in-the-loop decision support
          </p>
        </div>
        <div class="agri-obs-links">
          <a href="{esc(adk_base)}" target="_blank"
             rel="noopener noreferrer">🤖 Open ADK Dev UI</a>
          <a href="{esc(grafana_base)}/d/agriculture-research-overview" target="_blank"
             rel="noopener noreferrer">📊 Grafana Overview</a>
          <a href="{esc(exact_trace_href)}" target="_blank"
             rel="noopener noreferrer">🔎 Open Tempo Explore</a>
          <a href="{esc(prom_base)}" target="_blank"
             rel="noopener noreferrer">📈 Prometheus</a>
        </div>
      </div>
      <div class="agri-badge-row">
        <span class="agri-badge {mode_cls}">Mode: {esc(mode_text)}</span>
        <span class="agri-badge agri-badge-neutral">Gemini: {esc(model_label)}</span>
        <span class="agri-badge {status_cls}">Status: {esc(status_text)}</span>
        <span class="agri-badge agri-badge-neutral">Run ID: <code>{esc(run_id_str)}</code></span>
        <span class="agri-badge agri-badge-neutral" title="{esc(trace_id_str)}">
          Trace ID: <code>{esc(trace_short)}</code>
        </span>
      </div>
    </div>
    """
    st.markdown(header_html, unsafe_allow_html=True)

    runs = list_session_runs()
    if runs:
        bar_c1, bar_c2, bar_c3 = st.columns([6, 2, 2])
        with bar_c1:
            run_ids = [r.trace.run_id for r in runs]
            cur_idx = (
                run_ids.index(selected_run.trace.run_id)
                if selected_run and selected_run.trace.run_id in run_ids
                else 0
            )
            label_by_id = {
                r.trace.run_id: (
                    f"{r.trace.run_id} · [{r.mode_used.upper()}] · "
                    f"{r.request.question[:68]}{'…' if len(r.request.question) > 68 else ''}"
                )
                for r in runs
            }
            chosen_id = st.selectbox(
                "Active Research Run",
                options=run_ids,
                index=cur_idx,
                format_func=lambda rid: label_by_id.get(rid, rid),
                key="active_run_selector_widget",
                label_visibility="collapsed",
            )
            if selected_run is None or chosen_id != selected_run.trace.run_id:
                selected_run = select_run_by_id(chosen_id)
        with bar_c2:
            if selected_run is not None:
                st.download_button(
                    "⬇ Export Run JSON",
                    data=export_run_json(selected_run),
                    file_name=f"{selected_run.trace.run_id}.json",
                    mime="application/json",
                    width="stretch",
                    key=f"dl_run_json_{selected_run.trace.run_id}",
                )
        with bar_c3:
            if st.button("🗑 Clear Session", width="stretch", key="clear_session_runs_btn"):
                clear_all_session_history()
                st.rerun()

    return selected_run


def render_empty_tab_state(tab_title: str, guidance: str) -> None:
    """Render a concise empty state on secondary tabs before the first run completes."""
    with st.container(border=True):
        st.markdown(f"#### No Completed Research Run Selected — {tab_title}")
        st.caption(guidance)
        st.info(
            "Open the **1. Research** tab above and click **Run Crop Research** "
            "(works immediately in Demo Mode without an API key, or in Live Mode with "
            "`GEMINI_API_KEY`)."
        )
