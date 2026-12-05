"""Streamlit six-tab Crop Research Assistant application entrypoint."""

from __future__ import annotations

import streamlit as st

from agriculture_research.config import get_settings
from agriculture_research.telemetry import init_telemetry
from agriculture_research.ui import (
    build_context_overrides_from_inputs,
    get_selected_run,
    init_ui_session_state,
    inject_theme_css,
    render_app_shell_header,
    render_chat_tab,
    render_evidence_tab,
    render_fanout_tab,
    render_research_tab,
    render_traces_tab,
    render_verification_tab,
)

PRIMARY_TAB_LABELS: tuple[str, ...] = (
    "1. Research",
    "2. Query Fan-Out",
    "3. Evidence",
    "4. Verification",
    "5. Research Agent",
    "6. Traces",
)


def render_app() -> None:
    """Render the six-tab Crop Research Assistant application shell."""
    settings = get_settings().model_copy(update={"agri_execution_surface": "ui"})
    init_telemetry(settings=settings)
    init_ui_session_state()

    st.set_page_config(
        page_title="Crop Research Assistant · Gemini + Google ADK",
        page_icon="🌱",
        layout="wide",
    )
    inject_theme_css()

    selected_run = get_selected_run()
    selected_run = render_app_shell_header(
        settings=settings,
        selected_run=selected_run,
    )

    tabs = st.tabs(list(PRIMARY_TAB_LABELS))
    with tabs[0]:
        selected_run = render_research_tab(
            settings=settings,
            selected_run=selected_run,
        )
    with tabs[1]:
        render_fanout_tab(selected_run)
    with tabs[2]:
        render_evidence_tab(selected_run)
    with tabs[3]:
        render_verification_tab(selected_run)
    with tabs[4]:
        render_chat_tab(
            settings=settings,
            selected_run=selected_run,
        )
    with tabs[5]:
        render_traces_tab(
            settings=settings,
            selected_run=selected_run,
        )


__all__ = [
    "PRIMARY_TAB_LABELS",
    "build_context_overrides_from_inputs",
    "render_app",
]


if __name__ == "__main__":
    render_app()
