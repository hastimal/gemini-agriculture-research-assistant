# Gemini Agriculture Research Assistant

> From complex crop questions to transparent, evidence-grounded research.

[![CI](https://github.com/hastimal/gemini-agriculture-research-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/hastimal/gemini-agriculture-research-assistant/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Gemini](https://img.shields.io/badge/Gemini-Interactions%20API-4285F4.svg)](https://ai.google.dev/)
[![Google ADK](https://img.shields.io/badge/Google%20ADK-2.16%2B-34A853.svg)](https://google.github.io/adk-docs/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B.svg)](https://streamlit.io/)
[![OpenTelemetry](https://img.shields.io/badge/OpenTelemetry-Tempo%20%2B%20Prometheus-F5A800.svg)](https://opentelemetry.io/)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED.svg)](compose.yaml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-2d6a4f.svg)](LICENSE)

![Gemini Agriculture Research Assistant](https://raw.githubusercontent.com/hastimal/gemini-agriculture-research-assistant/main/assets/screenshots/crop-research-results.png)

**Gemini Agriculture Research Assistant** is an open-source, evidence-grounded crop research and developer-learning system. It demonstrates how **Gemini** (via the `google-genai` Interactions API), **Google Search Grounding**, **deterministic Python verification**, **Google ADK**, and **OpenTelemetry** work together to turn complex agricultural questions into transparent, citation-backed research—while keeping consequential agronomic decisions under human control.

> [!IMPORTANT]
> **Research Assistant — Not an Autonomous Agronomist:** This system helps researchers, extension professionals, educators, and developers investigate agricultural literature. It never prescribes chemical dosages, fertilizer rates, or rigid irrigation schedules, and it never replaces field inspection or local Cooperative Extension advice.

---

## Why This Project Exists

Agricultural questions involve interacting biological, soil-physics, climatic, and economic variables. Single-shot LLM answers often blend peer-reviewed findings with unverified web advice, gloss over cultivar/stage trade-offs, or emit confident schedules without knowing local soil moisture or evapotranspiration ($\text{ET}_o$). This project separates **planning**, **grounded retrieval**, **evidence normalization**, **deterministic claim verification**, and **missing-information reporting** into an inspectable workflow.

## What It Demonstrates

- **Gemini Interactions API & Grounding:** Structured planning, Google Search grounding (`tools=[{"type": "google_search"}]`), and `url_citation` extraction with safe model fallback (`gemini-3.8-flash` → `gemini-3.5-flash-lite`).
- **Deterministic Claim Verification:** Python verification scoring authority tier, recency, crop/stage relevance, contradictions, and prescription safety rules (`SUPPORTED`, `PARTIALLY_SUPPORTED`, `CONFLICTING`, `UNKNOWN`, `Suppressed`).
- **Google ADK Integration:** A 6-tab Streamlit **Research Agent** plus the official **Google ADK Dev UI** (`crop_research_agent`) backed by 14 typed tools, persistent SQLite sessions, and a 10-case starter `EvalSet`.
- **Full-Stack Observability:** OpenTelemetry traces and metrics exported via OTLP Collector to **Grafana Tempo**, **Prometheus**, and two pre-provisioned **Grafana** dashboards.

## Key Capabilities

- **Zero-Credential Demo Mode:** Runs out of the box with deterministic offline USDA, FAO, Cooperative Extension, NOAA, and peer-reviewed fixtures.
- **Live Grounded Mode:** Uses `GEMINI_API_KEY` for real-time Google Search grounding and live Gemini synthesis.
- **Query Fan-Out Explorer:** Visualizes decomposition from user question → sub-questions → search queries → deduplicated sources.
- **Evidence & Citation Explorer:** Search, 6 filter axes, 4 sort modes, pagination, separated retrieved facts vs. model interpretation, and CSV/JSON exports.
- **Shared-Run Context:** Completed Streamlit runs export atomically as `SharedRunSnapshot` JSON files so `crop_research_agent` in ADK Dev UI can inspect them immediately.

---

## User Experience / Application Tabs

| Tab | Purpose |
| :--- | :--- |
| **Research** | Compact question input, `Load Preset`, execution mode selector, collapsed advanced context, 10 KPI cards, executive summary, and progressive-disclosure findings. |
| **Query Fan-Out** | **Journey view** (6-stage pipeline strip, Altair chart, grouped sub-question cards) and **Table view** with CSV export. |
| **Evidence** | Searchable, filterable, paginated source cards with clickable canonical URLs, separated supporting passages vs. model interpretation, and CSV/JSON downloads. |
| **Verification** | Separate **Supported**, **Partially Supported**, **Conflicting**, **Unknown**, and **Suppressed** KPI cards, distribution chart, and expandable claim rationales. |
| **Research Agent** | Grounded Google ADK chat over the selected run with `[SRCx]` citations, no silent web search, confirmation-gated new evidence search, and ADK Dev UI links. |
| **Traces** | Server-side Tempo trace inspector (with standalone in-memory fallback), Gantt waterfall timeline, hierarchical span tree, and span attribute/event inspector. |

---

## Architecture & Research Workflow

```mermaid
flowchart LR
    U["User Question"] --> P["1–3. Context, Planning & Query Fan-Out"]
    P --> R["4. Grounded Retrieval (Gemini / Fixtures)"]
    R --> E["5. Evidence Normalization & Deduplication"]
    E --> V["6. Deterministic Claim Verification"]
    V --> A["7. Grounded Synthesis & Missing Local Info"]
    A --> UI["Streamlit 6-Tab UI & SharedRunStore"]
    UI --> ADK["Google ADK Dev UI (crop_research_agent)"]
    UI --> OTEL["OTel Collector → Tempo & Prometheus → Grafana"]
```

---

## Quick Start

### Install from PyPI

```bash
pip install gemini-agriculture-research-assistant
```

Optional extras:

```bash
pip install "gemini-agriculture-research-assistant[ui]"            # Streamlit web interface
pip install "gemini-agriculture-research-assistant[adk]"           # Google ADK Dev UI support
pip install "gemini-agriculture-research-assistant[all]"           # UI + ADK + OpenTelemetry
```

Run the installed `crop-research` CLI:

```bash
crop-research demo
crop-research research "How should I irrigate tomatoes in clay soil during drought?" --mode demo
crop-research doctor
crop-research ui
```

> [!NOTE]
> `crop-research ui` launches the Streamlit interface from the installed package. Docker observability services (Grafana, Tempo, Prometheus, OTel Collector) are not started automatically by a `pip` installation—use `./scripts/run_all.sh demo` from the repository for the full observability stack.

### Full Local Stack (Docker Compose + Observability)

```bash
chmod +x scripts/run_all.sh
./scripts/run_all.sh demo
```

### Demo Mode vs. Live Mode

- **Demo Mode (`./scripts/run_all.sh demo`):** Default safe mode. Requires **no API key** and uses deterministic offline agricultural fixtures.
- **Live Mode (`./scripts/run_all.sh live`):** Reads `GEMINI_API_KEY` from your shell environment or untracked `.env` file, validates `GEMINI_MODEL` (`gemini-3.8-flash`) and `GEMINI_FALLBACK_MODEL` (`gemini-3.5-flash-lite`), and fails early if missing.

### Complete Local Service Stack

| Service | Local URL / Endpoint | Purpose |
| :--- | :--- | :--- |
| **Crop Research Assistant** | http://localhost:8501 | 6-tab Streamlit UI |
| **Google ADK Dev UI** | http://localhost:8000 | Official `adk web` for `crop_research_agent` (`127.0.0.1` only) |
| **Grafana** | http://localhost:3000 | Pre-provisioned Overview & Trace Explorer dashboards (`127.0.0.1` only) |
| **Prometheus** | http://localhost:9090 | Metrics TSDB (`127.0.0.1` only) |
| **Grafana Tempo** | http://localhost:3200 | Distributed trace store (`127.0.0.1` only) |
| **OTel Collector** | `localhost:4317` / `4318` | OTLP gRPC & HTTP receivers (`127.0.0.1` only) |

```bash
./scripts/run_all.sh status        # Check container health and print endpoints
./scripts/run_all.sh smoke         # Run 19-point end-to-end observability & ADK smoke suite
./scripts/run_all.sh stop          # Stop containers while preserving all local volumes
./scripts/run_all.sh clean         # Stop containers AND delete local volumes (warns first)
```

---

## ADK Dev UI

The **Google ADK Dev UI** (`http://localhost:8000`) exposes `crop_research_agent` with 14 typed tools, persistent SQLite sessions (`/data/adk/sessions.db`), live **State**, **Events**, **Artifacts**, and the **Eval** tab (`agents/crop_research_agent/eval/irrigation_research.evalset.json`). See [docs/adk-dev-ui.md](docs/adk-dev-ui.md).

> [!WARNING]
> **Security Notice:** The ADK Dev UI is a development and debugging interface. It is bound to localhost and must not be exposed publicly or used as a production user interface.

---

## Observability

Grafana (`http://localhost:3000`) is pre-provisioned with **Agriculture Research Assistant — Overview** (`uid: agriculture-research-overview`) and **Agriculture Research Assistant — Trace Explorer** (`uid: agriculture-research-traces`), with anonymous local `Editor` access enabled so `/explore` and Tempo TraceQL queries work without signing in. See [docs/observability.md](docs/observability.md).

> [!WARNING]
> **Security Notice:** Anonymous Editor access is intended only for the local Docker Compose demonstration. Do not expose Grafana publicly with this configuration. Production deployments must require authentication and use least-privilege roles.

---

## Screenshots

| Home & Preset Loader | Query Fan-Out Explorer |
| :---: | :---: |
| ![Home](https://raw.githubusercontent.com/hastimal/gemini-agriculture-research-assistant/main/assets/screenshots/crop-research-home.png) | ![Query Fan-Out](https://raw.githubusercontent.com/hastimal/gemini-agriculture-research-assistant/main/assets/screenshots/query-fanout.png) |

| Evidence Explorer | Claim Verification |
| :---: | :---: |
| ![Evidence](https://raw.githubusercontent.com/hastimal/gemini-agriculture-research-assistant/main/assets/screenshots/evidence-explorer.png) | ![Verification](https://raw.githubusercontent.com/hastimal/gemini-agriculture-research-assistant/main/assets/screenshots/claim-verification.png) |

| Grounded Research Agent | Tempo Trace Waterfall |
| :---: | :---: |
| ![Research Agent](https://raw.githubusercontent.com/hastimal/gemini-agriculture-research-assistant/main/assets/screenshots/research-agent.png) | ![Traces](https://raw.githubusercontent.com/hastimal/gemini-agriculture-research-assistant/main/assets/screenshots/trace-waterfall.png) |

| Google ADK Dev UI | Grafana Overview & Trace Explorer |
| :---: | :---: |
| ![ADK Dev UI](https://raw.githubusercontent.com/hastimal/gemini-agriculture-research-assistant/main/assets/screenshots/adk-dev-ui.png) | ![Grafana Overview](https://raw.githubusercontent.com/hastimal/gemini-agriculture-research-assistant/main/assets/screenshots/grafana-overview.png) |

| Docker Compose Stack | Grafana Trace Explorer |
| :---: | :---: |
| ![Docker Compose Stack](https://raw.githubusercontent.com/hastimal/gemini-agriculture-research-assistant/main/assets/screenshots/docker.png) | ![Grafana Trace Explorer](https://raw.githubusercontent.com/hastimal/gemini-agriculture-research-assistant/main/assets/screenshots/grafana-trace-explorer.png) |

---

## Replicate This Project with AGY

Want to build a standalone, evidence-grounded research assistant for another domain using this repository as the architectural reference? See [docs/REPLICATE_WITH_AGY.md](docs/REPLICATE_WITH_AGY.md) for two copy-and-paste **AGY** prompts (full build + end-to-end audit and polish) and a placeholder customization table.

---

## Articles & Deep Dives

- **Your AI Agent Gave an Answer. Can It Show Its Work?** — Read on [Dev.to](https://dev.to/hjangid/your-ai-agent-gave-an-answer-can-it-show-its-work-1jfa) or [Medium](https://medium.com/@hastimal-jangid/your-ai-agent-gave-an-answer-can-it-show-its-work-c3f1dce60770).

---

## Trusted-Source Policy & Responsible-Use Boundaries

Sources are ranked across 7 institutional tiers (USDA-ARS/NRCS, FAO, State/National Agricultural Agencies, Land-Grant Cooperative Extension, NOAA/Climate Agencies, Peer-Reviewed Research, and Reputable Research Institutions; see [docs/source-policy.md](docs/source-policy.md)). High-stakes chemical, fertilizer, or rigid-schedule prescriptions are deterministically suppressed. See [docs/responsible-use.md](docs/responsible-use.md).

---

## Testing & Quality

```bash
uv run --no-sync ruff format --check src tests scripts agents
uv run --no-sync ruff check src tests scripts agents
uv run --no-sync mypy src
uv run --no-sync pytest --cov=agriculture_research --cov-report=term-missing
```

---

## Project Structure

- `src/agriculture_research/` — Core pipeline (`planner.py`, `retrieval.py`, `evidence.py`, `verifier.py`, `answer.py`, `workflow.py`), `gemini_client.py`, `run_store.py`, `tempo_client.py`, `telemetry.py`, `adk/`, and `ui/`.
- `agents/crop_research_agent/` — ADK-discoverable `root_agent`, shared-run `context.py`, and starter `eval/`.
- `observability/` — OpenTelemetry Collector, Tempo, Prometheus, and Grafana provisioning/dashboards.
- `scripts/` — `run_all.sh`, `smoke_observability.py`, `demo_research.py`, `run_app.py`.
- `tests/` — 65 unit, integration, UI, ADK, and observability tests (`>=85%` coverage enforced).

## Documentation

- [Architecture](docs/architecture.md) · [Observability](docs/observability.md) · [ADK Dev UI](docs/adk-dev-ui.md) · [Source Policy](docs/source-policy.md) · [Responsible Use](docs/responsible-use.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## Roadmap, Contributing, License & Attribution

- **Roadmap:** Institutional corpus connectors (USDA PubAg, FAO AGRIS) and expanded ADK evaluation suites.
- **Contributing & License:** Contributions welcome via [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under [Apache License 2.0](LICENSE).
- **Attribution:** Architecturally inspired by [hastimal/ai-search-journey-lab](https://github.com/hastimal/ai-search-journey-lab).
