"""Shared pytest configuration guaranteeing zero live API calls or ambient secret leakage."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_test_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear ambient API keys so tests never trigger live Gemini calls accidentally."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("AGRI_RESEARCH_MODE", raising=False)
