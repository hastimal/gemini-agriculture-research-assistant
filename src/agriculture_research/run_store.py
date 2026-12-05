"""Typed, atomic shared-run snapshot store bridging Streamlit and Google ADK Dev UI."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agriculture_research.config import Settings, get_settings
from agriculture_research.demo import PRIMARY_DEMO_QUESTION
from agriculture_research.models import (
    AgriculturalContext,
    ClaimAssessment,
    CropResearchRequest,
    EvidenceItem,
    GroundedFinding,
    GroundedResearchResponse,
    MissingInformation,
    ResearchQuestion,
    SearchQuery,
    SourceRecord,
    WorkflowTrace,
)

LATEST_INDEX_FILENAME = "latest.json"


class SharedRunSnapshot(BaseModel):
    """Sanitized, typed research-run snapshot shared between Streamlit and ADK Dev UI."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    run_id: str
    trace_id: str | None = None
    mode_used: Literal["demo", "live"] = "demo"
    model_used: str = "deterministic-fixture"
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    question: str
    context: AgriculturalContext
    research_questions: list[ResearchQuestion] = Field(default_factory=list)
    search_queries: list[SearchQuery] = Field(default_factory=list)
    sources: list[SourceRecord] = Field(default_factory=list)
    evidence_items: list[EvidenceItem] = Field(default_factory=list)
    claim_assessments: list[ClaimAssessment] = Field(default_factory=list)
    missing_information: list[MissingInformation] = Field(default_factory=list)
    summary: str
    key_findings: list[GroundedFinding] = Field(default_factory=list)
    model_synthesis: list[str] = Field(default_factory=list)
    conflicting_findings: list[str] = Field(default_factory=list)
    next_questions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    responsible_use_notice: str
    citations: list[dict[str, str]] = Field(default_factory=list)

    @classmethod
    def from_response(cls, response: GroundedResearchResponse) -> SharedRunSnapshot:
        """Build a sanitized SharedRunSnapshot from a completed GroundedResearchResponse."""
        citations = [
            {
                "source_id": s.source_id,
                "title": s.title,
                "publisher": s.publisher,
                "canonical_url": s.canonical_url,
            }
            for s in response.sources
        ]
        return cls(
            run_id=response.trace.run_id,
            trace_id=response.trace.trace_id,
            mode_used=response.mode_used,
            model_used=response.model_used,
            timestamp=response.trace.started_at,
            question=response.request.question,
            context=response.context,
            research_questions=list(response.research_questions),
            search_queries=list(response.search_queries),
            sources=list(response.sources),
            evidence_items=list(response.evidence_items),
            claim_assessments=list(response.claim_assessments),
            missing_information=list(response.missing_information),
            summary=response.summary,
            key_findings=list(response.key_findings),
            model_synthesis=list(response.model_synthesis),
            conflicting_findings=list(response.conflicting_findings),
            next_questions=list(response.next_questions),
            limitations=list(response.limitations),
            responsible_use_notice=response.responsible_use_notice,
            citations=citations,
        )

    def to_response(self) -> GroundedResearchResponse:
        """Reconstruct a `GroundedResearchResponse` for `RunScopedToolset`."""
        return GroundedResearchResponse(
            request=CropResearchRequest(
                question=self.question,
                mode=self.mode_used,
            ),
            context=self.context,
            research_questions=list(self.research_questions),
            search_queries=list(self.search_queries),
            sources=list(self.sources),
            evidence_items=list(self.evidence_items),
            claim_assessments=list(self.claim_assessments),
            missing_information=list(self.missing_information),
            summary=self.summary,
            key_findings=list(self.key_findings),
            model_synthesis=list(self.model_synthesis),
            conflicting_findings=list(self.conflicting_findings),
            next_questions=list(self.next_questions),
            limitations=list(self.limitations),
            responsible_use_notice=self.responsible_use_notice,
            mode_used=self.mode_used,
            model_used=self.model_used,
            trace=WorkflowTrace(
                run_id=self.run_id,
                trace_id=self.trace_id,
                mode=self.mode_used,
                model_used=self.model_used,
                started_at=self.timestamp,
            ),
        )


def _atomic_write_text(target: Path, content: str) -> None:
    """Atomically write UTF-8 text via a temporary file in the same directory + `os.replace`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.stem}_",
        suffix=".tmp",
        dir=str(target.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        with contextlib_suppress(OSError):
            os.unlink(tmp_name)
        raise


def contextlib_suppress(*exceptions: type[BaseException]) -> Any:
    import contextlib

    return contextlib.suppress(*exceptions)


def build_deterministic_fallback_run() -> GroundedResearchResponse:
    """Execute the offline deterministic demo workflow when no exported run exists."""
    from agriculture_research.workflow import ResearchWorkflow

    settings = Settings(GEMINI_API_KEY=None, AGRI_RESEARCH_MODE="demo")
    wf = ResearchWorkflow(settings=settings)
    coro = wf.run(CropResearchRequest(question=PRIMARY_DEMO_QUESTION, mode="demo"))
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result(timeout=30)
    return asyncio.run(coro)


class SharedRunStore:
    """Manages exported `SharedRunSnapshot` JSON files in `AGRI_SHARED_RUNS_DIR`."""

    def __init__(self, runs_dir: Path | str | None = None) -> None:
        base = runs_dir if runs_dir is not None else get_settings().agri_shared_runs_dir
        self._dir = Path(base)

    @property
    def runs_dir(self) -> Path:
        return self._dir

    def export_run(self, response: GroundedResearchResponse) -> Path:
        """Validate and atomically export `response` as `<run_id>.json` and `latest.json`."""
        snapshot = SharedRunSnapshot.from_response(response)
        payload = json.dumps(snapshot.model_dump(mode="json"), indent=2, ensure_ascii=False)
        run_path = self._dir / f"{snapshot.run_id}.json"
        _atomic_write_text(run_path, payload)
        latest_meta = json.dumps(
            {
                "latest_run_id": snapshot.run_id,
                "timestamp": snapshot.timestamp,
                "mode_used": snapshot.mode_used,
            },
            indent=2,
        )
        _atomic_write_text(self._dir / LATEST_INDEX_FILENAME, latest_meta)
        return run_path

    def list_runs(self) -> list[dict[str, Any]]:
        """List valid exported runs sorted newest-first, skipping corrupt files safely."""
        if not self._dir.exists():
            return []
        entries: list[dict[str, Any]] = []
        for path in self._dir.glob("*.json"):
            if path.name == LATEST_INDEX_FILENAME or path.name.startswith("."):
                continue
            try:
                snap = SharedRunSnapshot.model_validate_json(path.read_text(encoding="utf-8"))
                entries.append(
                    {
                        "run_id": snap.run_id,
                        "trace_id": snap.trace_id,
                        "mode_used": snap.mode_used,
                        "timestamp": snap.timestamp,
                        "question": snap.question,
                        "source_count": len(snap.sources),
                        "claim_count": len(snap.claim_assessments),
                    }
                )
            except (OSError, ValidationError, ValueError):
                continue
        entries.sort(key=lambda item: str(item.get("timestamp") or ""), reverse=True)
        return entries

    def load_snapshot(self, run_id: str | None = None) -> tuple[SharedRunSnapshot | None, str]:
        """Load a specific or latest valid `SharedRunSnapshot`, returning `(snapshot, source)`."""
        if not self._dir.exists():
            return None, "missing_dir"

        if run_id:
            target = self._dir / f"{run_id.strip()}.json"
            if target.exists():
                try:
                    snap = SharedRunSnapshot.model_validate_json(target.read_text(encoding="utf-8"))
                    return snap, "explicit"
                except (OSError, ValidationError, ValueError):
                    return None, "corrupt_explicit"
            return None, "missing_explicit"

        # Try latest.json pointer first
        latest_file = self._dir / LATEST_INDEX_FILENAME
        if latest_file.exists():
            try:
                meta = json.loads(latest_file.read_text(encoding="utf-8"))
                latest_id = str(meta.get("latest_run_id") or "").strip()
                if latest_id:
                    cand = self._dir / f"{latest_id}.json"
                    if cand.exists():
                        snap = SharedRunSnapshot.model_validate_json(
                            cand.read_text(encoding="utf-8")
                        )
                        return snap, "latest"
            except (OSError, ValidationError, ValueError, json.JSONDecodeError):
                pass

        # Fallback to newest valid *.json
        for item in self.list_runs():
            cand = self._dir / f"{item['run_id']}.json"
            try:
                snap = SharedRunSnapshot.model_validate_json(cand.read_text(encoding="utf-8"))
                return snap, "newest_valid"
            except (OSError, ValidationError, ValueError):
                continue

        return None, "empty"

    def load_run(self, run_id: str | None = None) -> tuple[GroundedResearchResponse, str]:
        """Load a `GroundedResearchResponse` for ADK tools, falling back to demo fixture."""
        snap, origin = self.load_snapshot(run_id=run_id)
        if snap is not None:
            return snap.to_response(), origin
        return build_deterministic_fallback_run(), "deterministic_fallback"
