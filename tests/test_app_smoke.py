"""Smoke and interaction tests for the 6-tab Streamlit UI and CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from urllib.error import URLError

import pytest
from streamlit.testing.v1 import AppTest

from agriculture_research import app as streamlit_app

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_FILE = REPO_ROOT / "src" / "agriculture_research" / "app.py"


def test_app_module_imports_and_context_builder_helper() -> None:
    assert len(streamlit_app.PRIMARY_TAB_LABELS) == 6
    empty_ctx = streamlit_app.build_context_overrides_from_inputs(
        crop="",
        location="",
        soil_type="",
        growth_stage="",
        climate="",
        management_objective="",
        constraints_raw="",
    )
    assert empty_ctx is None

    populated = streamlit_app.build_context_overrides_from_inputs(
        crop="tomato",
        location="Fresno, CA",
        soil_type="clay loam",
        growth_stage="flowering",
        climate="drought",
        management_objective="water efficiency",
        constraints_raw="drip, low salinity tolerance",
    )
    assert populated is not None
    assert populated.crop == "tomato"
    assert populated.constraints == ["drip", "low salinity tolerance"]


def test_streamlit_six_tabs_empty_states_run_chat_and_multi_run_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    def _offline_tempo(*_args: Any, **_kwargs: Any) -> Any:
        raise URLError("offline in unit test")

    monkeypatch.setattr("urllib.request.urlopen", _offline_tempo)

    at = AppTest.from_file(str(APP_FILE), default_timeout=25)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 6

    # Empty states should render cleanly before the first run
    empty_md = "\n".join(m.value for m in at.markdown)
    assert "Ask → Research → Inspect evidence" in empty_md

    # Test Load Preset: loads question/context, preserves mode, no auto-run, shows confirmation
    at.selectbox(key="execution_mode_select").select("demo").run()
    at.selectbox(key="preset_selector").select(1).run()
    load_btn = at.button(key="load_preset_btn")
    assert load_btn.label == "Load Preset"
    load_btn.click().run()
    assert not at.exception
    assert at.session_state["execution_mode_select"] == "demo"
    assert at.session_state["runs_history"] == []
    assert any("Preset loaded." in c.value for c in at.caption)

    # Restore preset 0 and run research
    at.selectbox(key="preset_selector").select(0).run()
    at.button(key="load_preset_btn").click().run()

    # Run #1 (Default preset: drought-stressed tomatoes in clay soil)
    run_btn = at.button(key="run_research_primary_btn")
    run_btn.click().run()
    assert not at.exception

    # Verify separate KPI metrics rendered (no combined 'Supported / Partial')
    metric_labels = [m.label for m in at.metric]
    assert "Supported" in metric_labels
    assert "Partially Supported" in metric_labels
    assert "Suppressed" in metric_labels
    assert "Supported / Partial" not in metric_labels

    # Switch Query Fan-Out radio to Table view and verify dataframe renders
    fanout_radio = at.radio(key="fanout_view_mode_radio")
    fanout_radio.set_value("Table view").run()
    assert not at.exception
    assert len(at.dataframe) >= 2

    # Trigger a suggested follow-up question in Research Agent tab
    runs_hist = at.session_state["runs_history"]
    assert len(runs_hist) == 1
    first_run_id = runs_hist[0].trace.run_id
    sug_btn = at.button(key=f"sug_q_{first_run_id}_1")
    sug_btn.click().run()
    assert not at.exception
    assert len(at.chat_message) == 2

    # Load Preset #2 and run a second research workflow to test multi-run selector
    preset_box = at.selectbox(key="preset_selector")
    preset_box.select(1).run()
    at.button(key="load_preset_btn").click().run()
    at.button(key="run_research_primary_btn").click().run()
    assert not at.exception

    runs_hist_after = at.session_state["runs_history"]
    assert len(runs_hist_after) == 2
    second_run_id = runs_hist_after[0].trace.run_id
    assert second_run_id != first_run_id

    # Switch back to first run via top-level active run selector
    run_selector = at.selectbox(key="active_run_selector_widget")
    run_selector.select(first_run_id).run()
    assert not at.exception
    assert at.session_state["selected_run_id"] == first_run_id

    # Reset chat thread on first run, then ask a conflict question via chat_input
    at.button(key=f"reset_chat_{first_run_id}").click().run()
    assert not at.exception
    assert len(at.chat_message) == 0

    at.chat_input(key=f"chat_input_{first_run_id}").set_value(
        "Where do sources conflict on deficit irrigation?"
    ).run()
    assert not at.exception
    assert len(at.chat_message) == 2

    # Clear all session history via header button
    at.button(key="clear_session_runs_btn").click().run()
    assert not at.exception
    assert at.session_state["runs_history"] == []


def test_streamlit_app_live_mode_without_credentials_shows_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    at = AppTest.from_file(str(APP_FILE), default_timeout=20)
    at.run()
    assert not at.exception

    mode_box = at.selectbox(key="execution_mode_select")
    mode_box.select("live").run()

    at.button(key="run_research_primary_btn").click().run()

    assert not at.exception
    assert len(at.error) == 1
    assert "GEMINI_API_KEY" in at.error[0].value

    # Short-question validation
    q_input = at.text_area(key="question_input")
    q_input.input("hi").run()
    at.button(key="run_research_primary_btn").click().run()
    assert len(at.error) == 1
    assert "at least 5 characters" in at.error[0].value


def test_cli_demo_script_json_and_missing_live_key(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import demo_research

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    rc_demo = demo_research.main(["--mode", "demo", "--json"])
    assert rc_demo == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["mode_used"] == "demo"
    assert len(parsed["sources"]) == 7
    assert len(parsed["query_executions"]) == 4

    rc_live_err = demo_research.main(["--mode", "live"])
    assert rc_live_err == 2
    err_captured = capsys.readouterr()
    assert "GEMINI_API_KEY" in err_captured.err
