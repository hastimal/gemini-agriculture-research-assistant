# Contributing to Gemini Agriculture Research Assistant

Thank you for helping build transparent, evidence-grounded agricultural AI workflows!

## Engineering Principles

1. **Preserve Deterministic Verification:** LLM agents may plan queries and summarize verified claims, but deterministic Python (`verifier.py`) owns verification statuses (`SUPPORTED`, `PARTIALLY_SUPPORTED`, `CONFLICTING`, `UNKNOWN`).
2. **Never Fabricate Sources or Prescriptions:** Never introduce hardcoded fake citations in live code paths, and never weaken guardrails blocking unsupported pesticide, fertilizer, chemical dosage, or rigid irrigation schedule prescriptions.
3. **Offline Test Suite:** All tests under `tests/` must execute deterministically offline with zero live API calls and maintain at least **85% coverage**.
4. **Never Commit Secrets:** Keep `.env`, API keys, tokens, and local telemetry logs out of Git commits.

## Local Development Setup

```bash
# 1. Install Python >= 3.11 and uv, then sync dependencies
uv sync --python 3.12 --extra dev

# 2. Run formatting, linting, strict mypy, tests + coverage, and wheel build
make check

# 3. Smoke-test the CLI demo and Streamlit UI in offline Demo Mode
make demo
make app
```

## Pull Request Checklist

- [ ] `uv run ruff format --check src tests scripts` passes
- [ ] `uv run ruff check src tests scripts` passes with zero warnings
- [ ] `uv run mypy src` passes in strict mode
- [ ] `uv run pytest --cov=agriculture_research --cov-report=term-missing` passes with >=85% coverage
- [ ] Documentation (`README.md`, `docs/`) updated if behavior or configuration changed
- [ ] Conventional commit message used (e.g., `feat:`, `fix:`, `docs:`, `test:`, `ci:`)
