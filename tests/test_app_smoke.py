"""Smoke and interaction tests for Streamlit UI (`app.py`) and CLI (`demo_research.py`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from agriculture_research import app as streamlit_app

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_FILE = REPO_ROOT / "src" / "agriculture_research" / "app.py"


def test_app_module_imports_and_context_builder_helper() -> None:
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


def test_streamlit_app_headless_demo_journey(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    at = AppTest.from_file(str(APP_FILE), default_timeout=20)
    at.run()
    assert not at.exception

    # Click 'Run Crop Research Journey' button (second button; first is 'Load Selected Example')
    run_buttons = [b for b in at.button if "Run Crop Research Journey" in b.label]
    assert len(run_buttons) == 1
    run_buttons[0].click().run()

    assert not at.exception
    assert len(at.dataframe) >= 1
    markdown_joined = "\n".join(m.value for m in at.markdown)
    assert "SUPPORTED" in markdown_joined
    assert "FAO" in markdown_joined
    assert "USDA" in markdown_joined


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

    run_buttons = [b for b in at.button if "Run Crop Research Journey" in b.label]
    run_buttons[0].click().run()

    assert not at.exception
    assert len(at.error) == 1
    assert "GEMINI_API_KEY" in at.error[0].value

    # Also verify preset loader and short-question validation
    preset_box = at.selectbox(key="preset_selector")
    preset_box.select(1).run()
    load_buttons = [b for b in at.button if "Load Selected Example" in b.label]
    load_buttons[0].click().run()
    assert not at.exception

    q_input = at.text_area(key="question_input")
    q_input.input("hi").run()
    run_buttons = [b for b in at.button if "Run Crop Research Journey" in b.label]
    run_buttons[0].click().run()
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

    rc_live_err = demo_research.main(["--mode", "live"])
    assert rc_live_err == 2
    err_captured = capsys.readouterr()
    assert "GEMINI_API_KEY" in err_captured.err
