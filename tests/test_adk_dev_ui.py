"""Tests for ADK Dev UI discovery, SharedRunStore, session state, EvalSet, and Compose wiring."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from google.adk.evaluation.eval_set import EvalSet

from agriculture_research.config import Settings
from agriculture_research.demo import PRIMARY_DEMO_QUESTION
from agriculture_research.models import CropResearchRequest
from agriculture_research.run_store import SharedRunSnapshot, SharedRunStore
from agriculture_research.workflow import ResearchWorkflow

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENTS_DIR = REPO_ROOT / "agents"


def _import_crop_agent() -> tuple[Any, Any]:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    pkg = importlib.import_module("agents.crop_research_agent")
    ctx_mod = importlib.import_module("agents.crop_research_agent.context")
    return pkg, ctx_mod


def test_adk_root_agent_discovery_and_14_tools_registered() -> None:
    pkg, _ = _import_crop_agent()
    assert hasattr(pkg, "root_agent")
    root = pkg.root_agent
    assert root.name == "crop_research_agent"
    assert len(root.tools) == 14
    tool_names = {getattr(t, "name", None) or getattr(t.func, "__name__", "") for t in root.tools}
    expected = {
        "list_available_runs",
        "select_research_run",
        "get_selected_run",
        "get_run_summary",
        "list_research_questions",
        "list_search_queries",
        "search_run_sources",
        "get_source_details",
        "search_evidence",
        "list_claims_by_status",
        "explain_claim_assessment",
        "list_conflicting_findings",
        "list_missing_information",
        "get_citations_for_claim",
    }
    assert expected.issubset(tool_names)


@pytest.mark.asyncio
async def test_shared_run_store_atomic_export_selection_corrupt_and_fallback(
    tmp_path: Path,
) -> None:
    store = SharedRunStore(tmp_path)

    # 1. Empty directory -> deterministic fallback
    fallback_resp, origin = store.load_run()
    assert origin == "deterministic_fallback"
    assert len(fallback_resp.sources) == 7

    # 2. Export two runs atomically
    wf = ResearchWorkflow(settings=Settings(GEMINI_API_KEY=None, AGRI_RESEARCH_MODE="demo"))
    r1 = await wf.run(CropResearchRequest(question=PRIMARY_DEMO_QUESTION, mode="demo"))
    r2 = await wf.run(
        CropResearchRequest(
            question="How should drip irrigation be managed in sandy soil?",
            mode="demo",
        )
    )
    p1 = store.export_run(r1)
    p2 = store.export_run(r2)
    assert p1.exists() and p2.exists()

    # Validate schema & zero secrets in exported JSON
    snap1 = SharedRunSnapshot.model_validate_json(p1.read_text(encoding="utf-8"))
    assert snap1.run_id == r1.trace.run_id
    assert "AIza" not in p1.read_text(encoding="utf-8")

    # Latest run is r2
    latest_loaded, latest_origin = store.load_run()
    assert latest_origin == "latest"
    assert latest_loaded.trace.run_id == r2.trace.run_id

    # Explicit run selection loads r1
    explicit_loaded, explicit_origin = store.load_run(run_id=r1.trace.run_id)
    assert explicit_origin == "explicit"
    assert explicit_loaded.trace.run_id == r1.trace.run_id

    # Corrupt file is safely rejected and skipped
    (tmp_path / "corrupt_run.json").write_text("{not valid json", encoding="utf-8")
    listed = store.list_runs()
    assert len(listed) == 2
    corrupt_snap, corrupt_origin = store.load_snapshot(run_id="corrupt_run")
    assert corrupt_snap is None
    assert corrupt_origin == "corrupt_explicit"


@pytest.mark.asyncio
async def test_adk_session_state_metadata_contains_all_fields_and_no_secrets(
    tmp_path: Path,
) -> None:
    _, ctx_mod = _import_crop_agent()
    store = SharedRunStore(tmp_path)
    wf = ResearchWorkflow(settings=Settings(GEMINI_API_KEY=None, AGRI_RESEARCH_MODE="demo"))
    resp = await wf.run(CropResearchRequest(question=PRIMARY_DEMO_QUESTION, mode="demo"))
    store.export_run(resp)

    state: dict[str, Any] = {}
    loaded, _ = ctx_mod.sync_state_for_run(state, store=store, increment_turn=True)
    assert loaded.trace.run_id == resp.trace.run_id
    for key in ctx_mod.ADK_STATE_KEYS:
        assert key in state
    assert state["selected_run_id"] == resp.trace.run_id
    assert state["conversation_turn_count"] == 1
    assert state["supported_claim_count"] == 4
    # Ensure no full evidence passages or API keys in state
    serialized = json.dumps(state)
    assert "AIza" not in serialized
    assert "extracted_fact" not in serialized


def test_adk_starter_evalset_validates_against_official_schema() -> None:
    eval_path = AGENTS_DIR / "crop_research_agent" / "eval" / "irrigation_research.evalset.json"
    assert eval_path.exists()
    eval_set = EvalSet.model_validate_json(eval_path.read_text(encoding="utf-8"))
    assert eval_set.eval_set_id == "irrigation_research_starter"
    assert len(eval_set.eval_cases) == 10


def test_compose_adk_dev_ui_service_and_run_all_output() -> None:
    compose_data = yaml.safe_load((REPO_ROOT / "compose.yaml").read_text(encoding="utf-8"))
    adk_svc = compose_data["services"]["adk-dev-ui"]
    assert "127.0.0.1:8000:8000" in adk_svc["ports"]
    assert "healthcheck" in adk_svc
    assert "shared_runs_data" in compose_data["volumes"]
    assert "adk_data" in compose_data["volumes"]
    cmd_joined = " ".join(adk_svc["command"])
    assert "--session_service_uri" in cmd_joined
    assert "--artifact_service_uri" in cmd_joined
    assert "--no-reload" in cmd_joined

    run_all_txt = (REPO_ROOT / "scripts" / "run_all.sh").read_text(encoding="utf-8")
    assert "Google ADK Dev UI:       http://localhost:8000" in run_all_txt
    assert "ADK Agent: crop_research_agent" in run_all_txt
