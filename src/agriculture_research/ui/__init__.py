"""Modular Streamlit UI package for the v0.3.0 Crop Research Assistant."""

from agriculture_research.ui.chat import render_chat_tab
from agriculture_research.ui.evidence import (
    filter_and_sort_sources,
    paginate_items,
    render_evidence_tab,
)
from agriculture_research.ui.fanout import (
    build_fanout_table_rows,
    filter_fanout_records,
    render_fanout_tab,
    synthesize_fanout_records,
)
from agriculture_research.ui.layout import (
    inject_theme_css,
    render_app_shell_header,
    render_empty_tab_state,
)
from agriculture_research.ui.research import render_research_tab
from agriculture_research.ui.state import (
    build_citation_mapping_rows,
    build_context_overrides_from_inputs,
    build_evidence_export_rows,
    build_sources_export_rows,
    clear_all_session_history,
    export_run_json,
    get_chat_history_for_run,
    get_selected_run,
    init_ui_session_state,
    list_session_runs,
    register_completed_run,
    reset_chat_for_run,
    rows_to_csv,
    select_run_by_id,
    sync_preset_to_session,
)
from agriculture_research.ui.traces import render_traces_tab
from agriculture_research.ui.verification import (
    build_verification_compact_rows,
    filter_claim_assessments,
    render_verification_tab,
)

__all__ = [
    "build_citation_mapping_rows",
    "build_context_overrides_from_inputs",
    "build_evidence_export_rows",
    "build_fanout_table_rows",
    "build_sources_export_rows",
    "build_verification_compact_rows",
    "clear_all_session_history",
    "export_run_json",
    "filter_and_sort_sources",
    "filter_claim_assessments",
    "filter_fanout_records",
    "get_chat_history_for_run",
    "get_selected_run",
    "init_ui_session_state",
    "inject_theme_css",
    "list_session_runs",
    "paginate_items",
    "register_completed_run",
    "render_app_shell_header",
    "render_chat_tab",
    "render_empty_tab_state",
    "render_evidence_tab",
    "render_fanout_tab",
    "render_research_tab",
    "render_traces_tab",
    "render_verification_tab",
    "reset_chat_for_run",
    "rows_to_csv",
    "select_run_by_id",
    "sync_preset_to_session",
    "synthesize_fanout_records",
]
