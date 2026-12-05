# Gemini Agriculture Research Assistant

> **From complex crop questions to transparent, evidence-grounded research.**

[![CI](https://github.com/hastimal/gemini-agriculture-research-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/hastimal/gemini-agriculture-research-assistant/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Release: v0.3.2](https://img.shields.io/badge/release-v0.3.2-2d6a4f.svg)](https://github.com/hastimal/gemini-agriculture-research-assistant/releases)

An open-source, evidence-grounded crop research assistant built with **Gemini**, **Google ADK**, **Google Search Grounding**, **OpenTelemetry**, **Prometheus**, **Grafana**, **Tempo**, and **Streamlit**. Designed for developers, agricultural researchers, Cooperative Extension professionals, educators, and students learning how to build responsible, observable AI research workflows.

> [!IMPORTANT]
> **Research Assistant — Not an Autonomous Agronomist:** This application helps users investigate agricultural research literature while keeping consequential field decisions under human control. It never guarantees agricultural outcomes, never replaces field inspection or local Cooperative Extension advice, and deterministically blocks unsupported pesticide, fertilizer, chemical dosage, or site-blind irrigation schedule instructions.

![Architecture Overview](assets/crop-research-architecture.svg)

---

## Run the Complete Observability Stack

Start the entire 5-service environment (**Crop Research Assistant + OpenTelemetry Collector + Tempo + Prometheus + Grafana**) with a single command—**no Gemini API key required** for Demo Mode:

```bash
chmod +x scripts/run_all.sh
./scripts/run_all.sh demo
```

Running `./scripts/run_all.sh` with no arguments safely defaults to `demo` mode, builds the application image, waits for every container health check, executes an automated end-to-end smoke run so dashboards and traces are populated immediately, and prints all local endpoints.

### Local Service Endpoints

| Service | Local URL / Endpoint | Host Port | Purpose |
| :--- | :--- | :---: | :--- |
| **Crop Research Assistant** | http://localhost:8501 | `8501` | 6-tab Streamlit *Crop Research Assistant* UI (`Research`, `Query Fan-Out`, `Evidence`, `Verification`, `Research Agent`, `Traces`) |
| **Google ADK Dev UI** | http://localhost:8000 | `8000` | Official `adk web` interface for `crop_research_agent` (Sessions, State, Events, Tools, Eval; bound to `127.0.0.1`) |
| **Grafana** | http://localhost:3000 | `3000` | Provisioned **Overview** (`agriculture-research-overview`) & **Trace Explorer** (`agriculture-research-traces`) dashboards |
| **Prometheus** | http://localhost:9090 | `9090` | Scrapes Collector metrics (`5s` interval) with 7-day / 1 GB bounded local retention |
| **Grafana Tempo** | http://localhost:3200 | `3200` | Distributed trace backend storing nested workflow, stage, ADK, and Gemini spans |
| **OTel Collector (gRPC)** | `localhost:4317` | `4317` | OpenTelemetry Collector Contrib OTLP gRPC receiver |
| **OTel Collector (HTTP)** | `localhost:4318` | `4318` | OpenTelemetry Collector Contrib OTLP HTTP receiver (used by the app) |

### Stack Lifecycle Commands

```bash
./scripts/run_all.sh              # Safe default: start full stack in offline Demo Mode
./scripts/run_all.sh demo         # Start full stack in deterministic Demo Mode
./scripts/run_all.sh live         # Start full stack in Live Gemini Mode (reads GEMINI_API_KEY from env or .env)
./scripts/run_all.sh status       # Show container health states and print service URLs
./scripts/run_all.sh logs         # Tail logs across all services (or './scripts/run_all.sh logs grafana')
./scripts/run_all.sh smoke        # Verify health checks, Grafana provisioning, Tempo traces, and Prometheus metrics
./scripts/run_all.sh restart demo # Cleanly restart stack in 'demo' or 'live' mode
./scripts/run_all.sh stop         # Stop containers while preserving observability data volumes
./scripts/run_all.sh clean        # Stop containers AND delete local observability volumes (tempo, prometheus, grafana)
```

### Observability Architecture

```mermaid
flowchart LR
    UI["Crop Research Assistant<br/>Streamlit + ADK (:8501)"] -->|"OTLP Traces & Metrics<br/>HTTP (:4318)"| OTEL["OpenTelemetry Collector<br/>memory_limiter · sanitize · batch"]
    OTEL -->|"OTLP gRPC"| TEMPO["Grafana Tempo<br/>Trace Store (:3200)"]
    OTEL -->|"Prometheus Exporter (:8889)"| PROM["Prometheus<br/>Metrics TSDB (:9090)"]
    PROM --> GRAF["Grafana (:3000)<br/>Dashboard UID: agriculture-research-overview"]
    TEMPO --> GRAF
```

### Grafana, Prometheus & Tempo Quick Guide

- **Grafana Access:** Open http://localhost:3000 (bound to `127.0.0.1` only) — anonymous local `Editor` access is enabled automatically so `/explore` and Tempo TraceQL queries work without signing in (local admin credentials: `admin` / `admin`).

> [!WARNING]
> **Security Notice:** Anonymous Editor access is intended only for the local Docker Compose demonstration. Do not expose Grafana publicly with this configuration. Production deployments must require authentication and use least-privilege roles.
- **Provisioned Dashboards:**
  - **Agriculture Research Assistant — Overview** (UID: `agriculture-research-overview`), automatically set as the Grafana home dashboard across 5 rows: *System Health*, *Research Pipeline Funnel & Verification*, *Stage Performance*, *Recent Traces* (Tempo table with clickable Trace IDs), and *Research Agent Activity (Google ADK)*.
  - **Agriculture Research Assistant — Trace Explorer** (UID: `agriculture-research-traces`), dedicated Tempo dashboard for filtering workflow traces, Google ADK chat-turn traces, error/degraded spans, and slow traces.
- **Prometheus Queries (http://localhost:9090):**
  - `sum by (research_mode, surface) (agriculture_research_workflow_runs_total)`
  - `histogram_quantile(0.95, sum by (le, workflow_stage) (agriculture_research_stage_duration_seconds_bucket))`
  - `sum by (tool_name) (agriculture_research_agent_tool_calls_total)`
  - `sum(agriculture_research_claims_supported)` / `sum(agriculture_research_unsupported_claims_suppressed)`
- **Tempo Trace Exploration:** Inspect traces directly inside the Streamlit **6. Traces** tab (server-side Tempo query with Gantt waterfall, hierarchical span tree, span attribute/event inspector, and standalone in-memory fallback) or click **Open Exact Trace in Tempo** to open that exact `trace_id` in Grafana Explore.
- **Credential & Privacy Handling:** `./scripts/run_all.sh live` reads `GEMINI_API_KEY` from your shell environment or untracked `.env` file, fails early if missing or set to a placeholder, and never prints the key. Raw user questions, prompts, answers, API keys, source excerpts, crop/location strings, and full URLs are excluded from trace attributes and Prometheus labels.
- **Volume Persistence & Reset:** Prometheus (`prometheus_data`), Tempo (`tempo_data`), and Grafana (`grafana_data`) persist across `./scripts/run_all.sh stop` and `restart`. Run `./scripts/run_all.sh clean` whenever you want a fresh reset.
- **Docker Requirements & Troubleshooting:** Allocate at least **2 CPUs and 3 GB RAM** to Docker. If startup reports a port binding error on `8501`, `3000`, `9090`, `3200`, `4317`, or `4318`, inspect active listeners (`lsof -i :<port>`) and stop conflicting local services. See [docs/observability.md](docs/observability.md) for complete details.

---

## 1. Problem & Motivation

Agricultural questions are inherently multi-dimensional. Asking *"How should I irrigate drought-stressed tomatoes in clay soil?"* involves interacting constraints across **soil physics** (low infiltration rate, high matric water retention, shrink-swell cracking, root-zone hypoxia), **plant physiology** (stage-dependent sensitivity during flowering vs. late ripening, blossom-end rot, fruit cracking), and **missing local conditions** (evapotranspiration $\text{ET}_o$, cultivar market class, irrigation uniformity, water salinity).

Single-shot LLM responses frequently blend peer-reviewed findings with unverified gardening advice, smooth over genuine trade-offs between yield and fruit soluble solids, or emit confident watering schedules without knowing local soil moisture or weather. **Gemini Agriculture Research Assistant** solves this by separating planning, trusted-source grounded retrieval, duplicate-aware evidence normalization, deterministic claim verification, and explicit missing-information reporting.

---

## 2. Primary Demonstration Scenario

> *"What does current research say about irrigation strategies for drought-stressed tomatoes grown in clay soil, and what additional local information is needed before applying the findings?"*

Out of the box—with **zero API keys required**—running Demo Mode walks this scenario end-to-end across USDA-ARS, USDA-NRCS, FAO, UC ANR Extension, UF/IFAS Extension, NOAA/NIDIS, and peer-reviewed agronomy sources, demonstrating duplicate source merging (`FAO` hit across multiple sub-queries) and all four verification outcomes (`SUPPORTED`, `PARTIALLY_SUPPORTED`, `CONFLICTING`, and `UNKNOWN` suppression of a rigid schedule claim).

---

## 3. Research Pipeline & Component Responsibilities

```mermaid
flowchart LR
    U["User Question"] --> C["Context Extraction<br/>(Facts ≠ Inferences)"]
    C --> D["Question Decomposition<br/>& Gap Identification"]
    D --> R["Trusted-Source Retrieval<br/>(Gemini + Google Search)"]
    R --> N["Evidence Normalization<br/>& Duplicate Merging"]
    N --> V["Deterministic Claim<br/>Verification"]
    V --> A["Grounded Answer<br/>Composition"]
    A --> M["Missing Local Info<br/>& Limitations"]
    M --> H["Human Agronomic<br/>Decision"]
```

1. **Research Planner ([planner.py](src/agriculture_research/planner.py)):** Extracts crop, variety, location, climate, soil type, growth stage, observed condition, management objective, timeframe, and constraints; separates `provided_facts` from `inferred_context`; generates deduplicated `ResearchQuestion` and `SearchQuery` items; identifies critical missing site measurements.
2. **Evidence Researcher ([retrieval.py](src/agriculture_research/retrieval.py), [gemini_client.py](src/agriculture_research/gemini_client.py)):** Executes Google Search grounding via the official `google-genai` **Interactions API** (`client.aio.interactions.create(..., tools=[{"type": "google_search"}])`) using `GEMINI_MODEL` (`gemini-3.8-flash`) with startup validation and safe fallback to `GEMINI_FALLBACK_MODEL` (`gemini-3.5-flash-lite`), extracts `output_text`, executed search queries, and `url_citation` annotations, never fabricates URLs or metadata, and handles partial query failures gracefully.
3. **Evidence Aggregator ([evidence.py](src/agriculture_research/evidence.py)):** Canonicalizes URLs, merges repeated URLs and print/PDF mirrors (`duplicate_count`), links `EvidenceItem`s to research questions and queries, and keeps `extracted_fact` separate from `model_interpretation`.
4. **Evidence Verifier ([verifier.py](src/agriculture_research/verifier.py)):** Deterministically evaluates claim-to-source alignment, authority tier, publication recency, geographic and crop/stage applicability, conflicting evidence, and prescription safety rules.
5. **Answer Composer ([answer.py](src/agriculture_research/answer.py)):** Builds citation-backed findings (`[SRC1]`), conflicting-evidence summaries, labeled model synthesis, missing-information checklists, next field questions, professional-consultation guidance, and responsible-use notices.
6. **Grounded Research Agent ([adk/chat_agent.py](src/agriculture_research/adk/chat_agent.py), [adk/chat_tools.py](src/agriculture_research/adk/chat_tools.py)):** Conversational Google ADK `LlmAgent` + Gemini Interactions assistant strictly grounded in a completed research run via 11 typed inspection tools (`get_run_summary`, `list_research_questions`, `list_search_queries`, `search_run_sources`, `get_source_details`, `search_evidence`, `list_claims_by_status`, `explain_claim_assessment`, `list_conflicting_findings`, `list_missing_information`, `get_citations_for_claim`). Never performs silent web searches in chat, refuses unsafe prescriptions, and explicitly states `"not found in this research run"` when evidence is absent.
7. **Six-Tab UI & Tempo Explorer ([app.py](src/agriculture_research/app.py), [ui/](src/agriculture_research/ui/), [tempo_client.py](src/agriculture_research/tempo_client.py)):** Compact conference-grade Streamlit experience organized into **1. Research**, **2. Query Fan-Out** (Journey + Table views), **3. Evidence** (search, 6 filters, 4 sort modes, pagination, CSV/JSON exports), **4. Verification** (separate Supported, Partially Supported, Conflicting, Unknown, and Suppressed KPIs), **5. Research Agent**, and **6. Traces** (Tempo + in-memory waterfall & span tree).

See [docs/architecture.md](docs/architecture.md) and [docs/observability.md](docs/observability.md) for deep-dive details.

---

## 4. Trusted-Source Policy & Verification Statuses

Sources are prioritized in this exact hierarchy (full details in [docs/source-policy.md](docs/source-policy.md)):
1. **USDA and USDA Agricultural Research Service (ARS) / NRCS**
2. **FAO**
3. **State and national agricultural agencies**
4. **Land-grant universities and Cooperative Extension programs**
5. **NOAA and authoritative weather or climate agencies**
6. **Peer-reviewed agricultural research**
7. **Reputable agricultural research institutions**

| Status | Meaning | Presentation Rule |
| :--- | :--- | :--- |
| `SUPPORTED` | Strong alignment with >=1 trusted Tier 1–7 source, matching crop/geography, and zero contradicting evidence. | Included in **Key Source-Supported Findings** with inline `[SRCx]` citations. |
| `PARTIALLY_SUPPORTED` | Backed by qualifying evidence, partial scope match, older literature, or general web sources requiring local verification. | Included only if backed by trusted Tier 1–7 crop-relevant evidence **with explicit caveat**. |
| `CONFLICTING` | Authoritative sources report opposing outcomes or trade-offs across market classes or stages. | Surfaced in **Conflicting Evidence & Trade-Offs** with both sides' `[SRCx]` citations. |
| `UNKNOWN` | Insufficient retrieved evidence, or a high-stakes dosage/chemical/rigid-schedule prescription lacking verified local inputs. | **Suppressed** from established findings and listed under Unknown/Suppressed Claims. |

---

## 5. Running Standalone (Without the Docker Observability Stack)

You can also run the CLI and Streamlit app directly with Python and `uv` (in-app trace view works standalone in memory):

```bash
# 1. Install dependencies
uv sync --python 3.12 --extra dev

# 2. Run offline CLI demonstration (no API key needed)
uv run --no-sync python scripts/demo_research.py --mode demo

# 3. Launch Streamlit UI locally on http://127.0.0.1:8501
uv run --no-sync python scripts/run_app.py

# 4. Run in Live Gemini Mode (requires GEMINI_API_KEY)
export GEMINI_API_KEY="your-real-gemini-api-key"
uv run --no-sync python scripts/demo_research.py --mode live
```

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | *(unset)* | Google Gemini API key. Required for `live` mode; unused in `demo` mode. |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Primary Gemini model for Interactions API planning, Google Search grounding, and synthesis. |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.5-flash-lite` | Fallback Gemini model used only for model-availability or transient errors. |
| `AGRI_RESEARCH_MODE` | `auto` | `auto` (`live` if key present, else `demo`), `demo`, or `live`. |
| `AGRI_MAX_RESEARCH_QUESTIONS` | `4` | Maximum decomposed sub-questions (`1`–`8`). |
| `LOG_LEVEL` | `INFO` | Structured JSON log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |
| `OTEL_SERVICE_NAME` | `gemini-agriculture-research-assistant` | OpenTelemetry `service.name` resource attribute. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | *(unset)* | Optional OTLP HTTP endpoint (e.g., `http://localhost:4318`). |
| `GRAFANA_URL` | `http://localhost:3000` | Base Grafana URL linked in the application shell and Trace Explorer. |
| `PROMETHEUS_URL` | `http://localhost:9090` | Base Prometheus URL linked in the application shell. |
| `TEMPO_URL` | `http://localhost:3200` | Base Tempo HTTP API URL queried by `TempoClient` when running on the host. |
| `TEMPO_INTERNAL_URL` | *(unset)* | Optional container-internal Tempo URL (e.g., `http://tempo:3200` in Compose). |

---

## 6. Testing & Quality Gates

```bash
# Run offline pytest suite with line + branch coverage (>=85% enforced)
uv run --no-sync pytest --cov=agriculture_research --cov-report=term-missing

# Run formatting, lint, strict mypy, tests, and package build
make check
```

---

## 7. Optional Cloud Run Deployment *(Not Executed)*

> [!NOTE]
> Provided **strictly as optional reference instructions**; no paid Google Cloud resources or Cloud Run deployments are executed by this repository.

```bash
export PROJECT_ID="your-gcp-project-id"
export REGION="us-central1"

gcloud builds submit --tag "${REGION}-docker.pkg.dev/${PROJECT_ID}/apps/agri-research:v0.3.0"

gcloud run deploy gemini-agriculture-research-assistant \
  --image "${REGION}-docker.pkg.dev/${PROJECT_ID}/apps/agri-research:v0.3.0" \
  --region "${REGION}" \
  --platform managed \
  --allow-unauthenticated \
  --port 8080 \
  --set-env-vars "AGRI_RESEARCH_MODE=live,GEMINI_MODEL=gemini-3.8-flash" \
  --set-secrets "GEMINI_API_KEY=gemini-api-key:latest"
```

---

## 8. Responsible Use, Contributing, Security & License

- **Responsible Use:** Always verify local soil, weather, cultivar, pathology, and product-label requirements with your local Cooperative Extension office or Certified Crop Adviser. See [docs/responsible-use.md](docs/responsible-use.md).
- **Contributing & Security:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
- **Attribution:** Architecturally inspired by [hastimal/ai-search-journey-lab](https://github.com/hastimal/ai-search-journey-lab).
- **License:** [Apache License 2.0](LICENSE).
