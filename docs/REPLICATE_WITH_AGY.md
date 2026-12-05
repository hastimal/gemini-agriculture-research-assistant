# Replicate This Project with AGY

This guide provides two copy-and-paste prompts for **Google Antigravity (AGY)** to build a brand-new, standalone, evidence-grounded research assistant for **another domain** using [`gemini-agriculture-research-assistant`](https://github.com/hastimal/gemini-agriculture-research-assistant) as the architectural reference.

- **Prompt 1 — Build the Complete Project:** Instructs AGY to study this repository and build a new, standalone project with the full evidence-grounded workflow, Gemini Interactions API + Google Search grounding, Google ADK + Dev UI, 6-tab Streamlit UI, OpenTelemetry/Tempo/Prometheus/Grafana observability, one-command Docker Compose startup, CLI, tests, and documentation.
- **Prompt 2 — Audit, Complete, and Polish:** Instructs AGY to run the generated system end-to-end, verify every UI tab, trace waterfall, per-query span, ADK session, and test suite, fix every reproducible issue, and update screenshots and documentation.

> [!WARNING]
> **Do not blindly rename the agriculture project.**
> Instruct AGY to build a **new, standalone repository** and adapt all domain models, terminology, verification rules, example presets, UI context fields, responsible-AI guidance, tests, and documentation to `{{DOMAIN}}`.

---

## Placeholder Customization Table

Replace these placeholders before pasting Prompt 1 into AGY:

| Placeholder | Description | Example |
| :--- | :--- | :--- |
| `{{PROJECT_NAME}}` | Human-readable title of the new application | `Gemini Clinical Trials Research Assistant` |
| `{{PYTHON_PACKAGE_NAME}}` | Python import package name (`snake_case`) | `clinical_research` |
| `{{DOMAIN}}` | Target subject domain | `clinical trial design and oncology literature` |
| `{{PRIMARY_USER}}` | Target user persona | `clinical researchers and medical educators` |
| `{{EXAMPLE_RESEARCH_QUESTION}}` | Representative complex question for demo mode & presets | `What do recent Phase III trials show about neoadjuvant immunotherapy in stage III melanoma?` |
| `{{DOMAIN_CONTEXT_FIELDS}}` | Domain-specific context fields shown in UI & CLI | `condition, population, intervention, study_phase` |
| `{{REPOSITORY_NAME}}` | GitHub repository name | `gemini-clinical-research-assistant` |
| `{{GITHUB_USERNAME}}` | GitHub owner or organization | `hastimal` |
| `{{PYPI_PACKAGE_NAME}}` | Distribution name in `pyproject.toml` | `gemini-clinical-research-assistant` |
| `{{APPLICATION_PORT}}` | Local port for the Streamlit web UI | `8501` |

---

## Prompt 1 — Build the Complete Project

**When to use this prompt:** Use this when starting from an empty or newly initialized repository for `{{REPOSITORY_NAME}}` and you want AGY to design, implement, test, and document the complete system.

````markdown
You are the lead architect and implementation engineer for a new standalone project:

- Project Name: {{PROJECT_NAME}}
- Python Package: {{PYTHON_PACKAGE_NAME}}
- PyPI Distribution Name: {{PYPI_PACKAGE_NAME}}
- GitHub Repository: https://github.com/{{GITHUB_USERNAME}}/{{REPOSITORY_NAME}}
- Target Domain: {{DOMAIN}}
- Primary Users: {{PRIMARY_USER}}
- Example Research Question: {{EXAMPLE_RESEARCH_QUESTION}}
- Domain Context Fields: {{DOMAIN_CONTEXT_FIELDS}}
- Application Port: {{APPLICATION_PORT}}

Study https://github.com/hastimal/gemini-agriculture-research-assistant as your architectural reference implementation. Build a NEW, standalone project for {{DOMAIN}}—do NOT modify or simply rename the agriculture repository. Adapt all domain models, terminology, verification rules, example presets, UI context fields, responsible-AI guidance, tests, and documentation to {{DOMAIN}}.

Work autonomously from discovery through implementation, testing, and verification. Make reasonable engineering decisions independently, preserve working behavior, and pause before destructive operations, PyPI publication, GitHub releases, or external deployment.

REQUIRED ARCHITECTURE & CAPABILITIES

1. Evidence-grounded research workflow
   - Accept a complex natural-language research question.
   - Extract domain context and constraints ({{DOMAIN_CONTEXT_FIELDS}}).
   - Decompose one question into focused research tasks.
   - Fan each task out into multiple targeted searches.
   - Execute live Google Search grounding.
   - Normalize and deduplicate sources.
   - Preserve URLs, titles, citations, and provenance.
   - Extract evidence and claims.
   - Classify claims as `supported`, `partially_supported`, `conflicting`, `unknown`, or `suppressed`.
   - Generate a cited synthesis with limitations and missing local context.
   - Provide deterministic demo and fallback behavior (zero-credential demo mode).

2. Gemini integration
   - Use the current Gemini Interactions API (`client.interactions.create` with `tools=[{"type": "google_search"}]`) as demonstrated by the reference project.
   - Keep model names configurable through environment variables (`GEMINI_MODEL`, `GEMINI_FALLBACK_MODEL`).
   - Support primary and fallback models.
   - Classify retryable and non-retryable failures.
   - Redact secrets from logs and errors.
   - Never silently invent evidence when live retrieval fails.

3. Google ADK
   - Create a coordinator/root agent (`root_agent`) discoverable by `adk web`.
   - Expose planner, retrieval, verification, and answer capabilities as agents or typed tools.
   - Support conversational follow-up questions about evidence, conflicts, limitations, and missing information.
   - Preserve useful session state (e.g., `SharedRunSnapshot` / SQLite sessions).
   - Provide ADK Dev UI access for sessions, events, state, tools, and evaluation.
   - Add evaluation examples (`EvalSet`) and documentation.

4. User interface
   - Build a polished Streamlit interface on port {{APPLICATION_PORT}}.
   - Include tabs for:
     - Research
     - Query Fan-Out
     - Evidence
     - Verification
     - Research Agent
     - Traces
   - Provide example presets and a working `Load Preset` button.
   - Use compact summaries and collapsible detail sections.
   - Prevent oversized text blocks and naive column layouts.
   - Display run ID, trace ID, mode, model, and workflow state.
   - Link directly to ADK Dev UI, Grafana, Tempo Explore, and Prometheus.
   - Clearly distinguish `demo`, `live`, `degraded`, and `failed` execution.

5. Observability
   - Instrument the full workflow with OpenTelemetry.
   - Create a parent workflow span and child spans for planning, each fan-out query, retrieval, verification, answer composition, and ADK chat/tool activity.
   - Attach useful attributes such as run ID, research mode, question ID, query, source count, claim status, model, retry count, and degradation reason.
   - Export telemetry through the OpenTelemetry Collector to Prometheus (metrics) and Grafana Tempo (traces).
   - Provision Grafana data sources automatically.
   - Provide a Tempo/TraceQL exploration experience showing the complete span waterfall, plus ready-to-use TraceQL examples.
   - Do not require Grafana sign-in for local development (`GF_AUTH_ANONYMOUS_ENABLED=true`, `GF_AUTH_ANONYMOUS_ORG_ROLE=Editor`).
   - Add workflow, latency, failure, retrieval, verification, and trace-navigation dashboards.

6. One-command environment
   - Provide `./scripts/run_all.sh` supporting `demo`, `live`, `stop`, `status`, `logs`, `health`, and `smoke` actions.
   - Start: application UI, ADK Dev UI, OpenTelemetry Collector, Prometheus, Tempo, and Grafana via Docker Compose.
   - Wait for health checks and print every service URL.

7. Engineering quality
   - Python 3.11 and 3.12 compatible code with strict `mypy` and `ruff` formatting/linting.
   - Unit, integration, workflow, fallback, observability, ADK, and CLI tests with >=85% coverage.
   - Secret redaction tests and malformed-response/schema-handling tests.
   - GitHub Actions CI for linting, type checking, testing, package building, and Docker Compose observability smoke testing.

8. Distribution
   - Configure `pyproject.toml` for `{{PYPI_PACKAGE_NAME}}` with `[ui]`, `[adk]`, `[observability]`, `[all]`, and `[dev]` extras.
   - Add a polished installed CLI (e.g., `version`, `demo`, `research`, `ui`, `doctor`).
   - Build wheel and source distributions, run `twine check`, and validate installation in a clean virtual environment.
   - Include an optional PyPI Trusted Publishing workflow (`.github/workflows/publish.yml`), but do NOT publish anything without explicit approval.

9. Documentation
   - Create an architecture overview, research lifecycle guide, ADK agents/tools/state/evaluation docs, OpenTelemetry vs Prometheus vs Tempo vs Grafana explanation, TraceQL usage, setup/demo/live/troubleshooting/testing instructions, and a responsible-AI section appropriate to {{DOMAIN}} (making clear that retrieved evidence supports human decisions rather than replacing qualified experts).
   - Add polished screenshots after the system is running.

10. Verification
    - Run formatting, linting, strict type checking, the complete test suite, coverage, package build, Compose validation, service health checks, an observability smoke test, and a minimal live workflow when credentials are available.
    - Fix failures rather than merely reporting them.
    - Provide a final table listing every validation command and its result.
````

---

## Prompt 2 — Audit, Complete, and Polish

**When to use this prompt:** Use this after Prompt 1 finishes to verify the running application, close any parity gaps against `gemini-agriculture-research-assistant`, and polish the UI, traces, and documentation.

````markdown
Audit, complete, and polish the generated {{PROJECT_NAME}} repository ({{REPOSITORY_NAME}}) against the reference implementation at https://github.com/hastimal/gemini-agriculture-research-assistant.

Do NOT publish packages, create releases, push tags, or deploy externally without explicit approval.

AUDIT SCOPE
- Feature completeness and domain adaptation for {{DOMAIN}}
- Query decomposition and fan-out visibility
- Live Google Search grounding (`google_search` tool & `url_citation` provenance)
- Source deduplication and provenance
- Claim verification and safety suppression
- Citation correctness
- Research-agent chat and ADK sessions, state, events, tools, and evaluation
- Streamlit usability, responsive alignment (`1440px`, `1280px`, `1024px`, `768px`, `390px`), `Load Preset` button, tabs, collapsible sections, empty states, and error states
- OpenTelemetry span hierarchy, per-query child spans, and trace/run correlation
- Tempo ingestion, TraceQL exploration, Grafana data sources, dashboards, and exact-trace links
- Prometheus metrics
- One-command startup (`./scripts/run_all.sh`), health checks, and smoke tests
- Demo, live, and degraded behavior
- Secret redaction and failure classification
- Strict typing (`mypy`), linting (`ruff`), full `pytest` suite, and coverage
- CLI and clean-venv package installation
- README accuracy, screenshots, diagrams, and responsible-AI wording

REQUIRED ACTIONS
1. Run the project rather than relying only on static inspection.
2. Exercise the Streamlit UI and all external links (ADK Dev UI, Grafana, Tempo Explore, Prometheus).
3. Execute a representative research workflow.
4. Open its trace in Tempo/Grafana and verify the entire span waterfall.
5. Confirm that each fan-out search appears as an individual child span.
6. Confirm the Research Agent chat produces traceable turns.
7. Confirm the ADK Dev UI exposes session state, events, and evaluation.
8. Identify any visual overflow, clipped text, poor alignment, oversized sections, or unclear labels.
9. Fix every reproducible issue.
10. Re-run all validation (Ruff, mypy, full pytest with coverage, wheel/sdist build, Docker Compose smoke test) after fixes.
11. Update documentation and screenshots to match the final application.
12. Provide a concise completion report with any remaining limitations.
````

---

## Expected Deliverables Checklist

- [ ] Standalone repository for `{{REPOSITORY_NAME}}` with `{{PYTHON_PACKAGE_NAME}}` package
- [ ] Domain-adapted models, planner, retrieval, verifier, and responsible-AI guidance
- [ ] Gemini Interactions API + Google Search grounding + fallback + secret redaction
- [ ] Google ADK `root_agent`, typed tools, persistent sessions, and `EvalSet`
- [ ] 6-tab Streamlit UI (`Research`, `Query Fan-Out`, `Evidence`, `Verification`, `Research Agent`, `Traces`)
- [ ] OpenTelemetry + Collector + Tempo + Prometheus + anonymous Grafana dashboards & TraceQL
- [ ] `./scripts/run_all.sh` one-command lifecycle + smoke tests
- [ ] Installed CLI, `pyproject.toml` extras, `twine check`, and clean-venv wheel validation
- [ ] Passing Ruff, strict `mypy`, full `pytest` suite (>=85% coverage), and CI
- [ ] Updated `README.md`, `docs/`, and `1440px` screenshots
