"""Tests for the installed `crop-research` CLI."""

from __future__ import annotations

import json
from pathlib import Path

from pytest import CaptureFixture, MonkeyPatch

from agriculture_research import __version__
from agriculture_research.cli import main


def test_cli_version(capsys: CaptureFixture[str]) -> None:
    """`crop-research version` prints the package version."""
    exit_code = main(["version"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out.strip() == __version__


def test_cli_demo_json(capsys: CaptureFixture[str]) -> None:
    """`crop-research demo --json` runs offline and emits valid JSON."""
    exit_code = main(["demo", "--json"])
    captured = capsys.readouterr()
    assert exit_code == 0
    payload = json.loads(captured.out)
    assert payload["mode_used"] == "demo"
    assert len(payload["claims"]) >= 1
    assert len(payload["sources"]) >= 1


def test_cli_research_output_file(tmp_path: Path, capsys: CaptureFixture[str]) -> None:
    """`crop-research research` writes report to --output."""
    out_file = tmp_path / "report.json"
    exit_code = main(
        [
            "research",
            "How should I irrigate tomatoes in clay soil during drought?",
            "--mode",
            "demo",
            "--crop",
            "tomato",
            "--soil",
            "clay",
            "--json",
            "--output",
            str(out_file),
        ]
    )
    capsys.readouterr()
    assert exit_code == 0
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["mode_used"] == "demo"


def test_cli_doctor_redacts_secrets(monkeypatch: MonkeyPatch, capsys: CaptureFixture[str]) -> None:
    """`crop-research doctor` never prints the Gemini API key."""
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySecretKeyDoNotPrint12345")
    exit_code = main(["doctor"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "AIzaSySecretKeyDoNotPrint12345" not in captured.out
    assert "Gemini API key  : configured" in captured.out
    assert __version__ in captured.out
