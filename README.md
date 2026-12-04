# Gemini Agriculture Research Assistant

> **From complex crop questions to transparent, evidence-grounded research.**

[![CI](https://github.com/hastimal/gemini-agriculture-research-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/hastimal/gemini-agriculture-research-assistant/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](pyproject.toml)

An open-source, evidence-grounded crop research assistant built with **Gemini**, **Google ADK**, **Google Search Grounding**, **OpenTelemetry**, and **Streamlit**. Designed for developers, agricultural researchers, Cooperative Extension professionals, educators, and students learning how to build responsible, inspectable AI research workflows.

> [!IMPORTANT]
> **Research Assistant — Not an Autonomous Agronomist:** This application helps users investigate agricultural research literature while keeping consequential field decisions under human control. It never guarantees agricultural outcomes, never replaces field inspection or local Cooperative Extension advice, and deterministically blocks unsupported pesticide, fertilizer, chemical dosage, or site-blind irrigation schedule instructions.

![Architecture Overview](assets/crop-research-architecture.svg)

---

## 1. Problem & Motivation

Agricultural questions are inherently multi-dimensional. Asking *"How should I irrigate drought-stressed tomatoes in clay soil?"* involves interacting constraints across **soil physics** (low infiltration rate, high matric water retention, shrink-swell cracking, root-zone hypoxia), **plant physiology** (stage-dependent sensitivity during flowering vs. late ripening, blossom-end rot, fruit cracking), and **missing local conditions** (evapotranspiration $\text{ET}_o$, cultivar market class, irrigation uniformity, water salinity).

Single-shot LLM responses frequently blend peer-reviewed findings with unverified gardening advice, smooth over genuine trade-offs between yield and fruit soluble solids, or emit confident watering schedules without knowing local soil moisture or weather. **Gemini Agriculture Research Assistant** solves this by separating planning, trusted-source grounded retrieval, duplicate-aware evidence normalization, deterministic claim verification, and explicit missing-information reporting.

---

## 2. Project Scope

- **In Scope (v0.1.0):**
  - Context extraction distinguishing user-provided facts from inferred agronomic framing.
  - Non-duplicative research sub-question decomposition and trusted-source query fan-out.
  - Live retrieval via the official `google-genai` SDK + Google Search grounding, plus a zero-credential deterministic **Demo Mode**.
  - Google ADK (`google-adk`) `LlmAgent`, `FunctionTool`, `Runner`, and `InMemorySessionService` integration.
  - 7-tier agricultural source-authority classification and duplicate/mirror URL consolidation.
  - Deterministic claim verification (`SUPPORTED`, `PARTIALLY_SUPPORTED`, `CONFLICTING`, `UNKNOWN`) and prescription safety filtering.
  - Interactive Streamlit **Crop Research Journey** UI, CLI runner, and sanitized in-app OpenTelemetry execution traces.
- **Out of Scope:**
  - Autonomous farm control, chemical/fertilizer rate prescriptions, or site-blind watering schedules.
  - Persistent databases or vector stores (v0.1.0 operates cleanly in memory with pluggable backend protocols).

---

## 3. Primary Demonstration Scenario

> *"What does current research say about irrigation strategies for drought-stressed tomatoes grown in clay soil, and what additional local information is needed before applying the findings?"*

Out of the box—with **zero API keys required**—running Demo Mode walks this scenario end-to-end across USDA-ARS, USDA-NRCS, FAO, UC ANR Extension, UF/IFAS Extension, NOAA/NIDIS, and peer-reviewed agronomy sources, demonstrating duplicate source merging (`FAO` hit across multiple sub-queries) and all four verification outcomes (`SUPPORTED`, `PARTIALLY_SUPPORTED`, `CONFLICTING`, and `UNKNOWN` suppression of a rigid schedule claim).

---

## 4. Architecture & End-to-End Research Workflow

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

### Component Responsibilities

1. **Research Planner ([planner.py](src/agriculture_research/planner.py)):** Extracts crop, variety, location, climate, soil type, growth stage, observed condition, management objective, timeframe, and constraints; separates `provided_facts` from `inferred_context`; generates deduplicated `ResearchQuestion` and `SearchQuery` items; identifies critical missing site measurements.
2. **Evidence Researcher ([retrieval.py](src/agriculture_research/retrieval.py)):** Executes Google Search grounding via `google-genai` (`GEMINI_MODEL` with fallback to `GEMINI_FALLBACK_MODEL`), extracts `web_search_queries`, `grounding_chunks`, and `grounding_supports`, never fabricates URLs or metadata, and handles partial query failures gracefully.
3. **Evidence Aggregator ([evidence.py](src/agriculture_research/evidence.py)):** Canonicalizes URLs, merges repeated URLs and print/PDF mirrors (`duplicate_count`), links `EvidenceItem`s to research questions and queries, and keeps `extracted_fact` separate from `model_interpretation`.
4. **Evidence Verifier ([verifier.py](src/agriculture_research/verifier.py)):** Deterministically evaluates claim-to-source alignment, authority tier, publication recency, geographic and crop/stage applicability, conflicting evidence, and prescription safety rules.
5. **Answer Composer ([answer.py](src/agriculture_research/answer.py)):** Builds citation-backed findings (`[SRC1]`), conflicting-evidence summaries, labeled model synthesis, missing-information checklists, next field questions, professional-consultation guidance, and responsible-use notices.
6. **Workflow & ADK Orchestration ([workflow.py](src/agriculture_research/workflow.py), [adk/agent.py](src/agriculture_research/adk/agent.py)):** Coordinates the 7 stages with OpenTelemetry spans (`telemetry.py`) and exposes Google ADK `LlmAgent` + `FunctionTool` interfaces.

See [docs/architecture.md](docs/architecture.md) for deep-dive component details.

---

## 5. Trusted-Source Policy

Sources are prioritized and sorted in this order (full details in [docs/source-policy.md](docs/source-policy.md)):

1. **USDA and USDA Agricultural Research Service (ARS) / NRCS** (`usda.gov`, `ars.usda.gov`, `nrcs.usda.gov`)
2. **FAO** (`fao.org`)
3. **State and national agricultural agencies** (`cdfa.ca.gov`, `fdacs.gov`, state `.gov` departments)
4. **Land-grant universities and Cooperative Extension programs** (`ucanr.edu`, `ifas.ufl.edu`, `cornell.edu`, `purdue.edu`, `tamu.edu`, `.edu` extension sites)
5. **NOAA and authoritative weather or climate agencies** (`noaa.gov`, `drought.gov`, `weather.gov`)
6. **Peer-reviewed agricultural research** (*Agricultural Water Management*, *HortScience*, *Agronomy Journal*, etc.)
7. **Reputable agricultural research institutions** (`cgiar.org`, `worldveg.org`, `wur.nl`, `csiro.au`)

General unclassified web pages are assigned Tier 8 (`other_web`) and cannot establish `SUPPORTED` findings on their own.

---

## 6. Deterministic Evidence-Status Definitions

| Status | Meaning | Presentation Rule |
| :--- | :--- | :--- |
| `SUPPORTED` | Strong lexical/topical alignment with >=1 trusted Tier 1–7 source, matching crop/geography, recent/valid publication window, and zero contradicting evidence. | Included in **Key Source-Supported Findings** with inline `[SRCx]` citations. |
| `PARTIALLY_SUPPORTED` | Backed by qualifying evidence, partial scope match, older literature, or general web sources requiring local verification. | Included only if backed by trusted Tier 1–7 crop-relevant evidence **with explicit caveat**; Tier-8-only claims are excluded from established findings. |
| `CONFLICTING` | Authoritative sources report opposing outcomes or trade-offs (e.g., processing Brix gains vs. fresh-market yield loss under deficit irrigation). | Surfaced in **Conflicting Evidence & Trade-Offs** with both sides' `[SRCx]` citations; never presented as settled consensus. |
| `UNKNOWN` | Insufficient/missing retrieved evidence, or a high-stakes dosage/chemical/rigid-schedule prescription lacking verified site-specific inputs. | **Suppressed** from established findings and listed transparently under Unknown/Suppressed Claims. |

---

## 7. Interface Preview & Reproducible Screenshots

The **Streamlit Crop Research Journey** interface surfaces:
- Example-question loader & editable crop/soil/stage/weather/constraint overrides
- Live 7-step execution progress & expandable OpenTelemetry span viewer
- Separated **Source-Supported Findings**, **Model-Generated Synthesis**, **Conflicting Evidence**, and **Missing Local Information**
- Interactive **Evidence & Claim-Verification Table** and **Trusted Sources Consulted** cards

To capture fresh local UI screenshots in Demo Mode (no API key needed), follow [assets/README.md](assets/README.md):

```bash
uv run python scripts/run_app.py --port 8501 --headless
# Open http://localhost:8501 at 1440x900 and click "Run Crop Research Journey"
```

---

## 8. Installation & Environment Configuration

### Prerequisites
- **Python 3.11+** (tested on Python 3.11 and 3.12)
- **[uv](https://docs.astral.sh/uv/)** (recommended) or `pip`

### Local Installation

```bash
git clone https://github.com/hastimal/gemini-agriculture-research-assistant.git
cd gemini-agriculture-research-assistant

# Install runtime and development dependencies
uv sync --python 3.12 --extra dev
```

### Environment Variables

Copy `.env.example` to `.env` if you want to configure Live Gemini Mode:

```bash
cp .env.example .env
```

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | *(unset)* | Google Gemini API key. Required for `live` mode; leave unset for offline `demo` mode. |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Primary Gemini model for planning, Google Search grounding, and synthesis. |
| `GEMINI_FALLBACK_MODEL` | `gemini-2.5-flash-lite` | Secondary fallback model if the primary model encounters transient errors. |
| `AGRI_RESEARCH_MODE` | `auto` | `auto` (uses `live` if `GEMINI_API_KEY` is set, else `demo`), `demo`, or `live`. |
| `AGRI_MAX_RESEARCH_QUESTIONS` | `4` | Maximum decomposed sub-questions per research request (`1`–`8`). |
| `LOG_LEVEL` | `INFO` | Structured JSON log verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |
| `OTEL_SERVICE_NAME` | `gemini-agriculture-research-assistant` | OpenTelemetry service resource name. |

---

## 9. Usage: Demo Mode, Live Mode, CLI & Streamlit

### Offline Demo Mode (No API Key Required)

```bash
# Run the primary tomato-in-clay drought scenario in the terminal
uv run python scripts/demo_research.py --mode demo

# Emit structured JSON output
uv run python scripts/demo_research.py --mode demo --json
```

### Live Gemini + Google Search Grounding Mode

```bash
export GEMINI_API_KEY="your-real-gemini-api-key"
export GEMINI_MODEL="gemini-2.5-flash"

# Run CLI in live grounded mode with optional context overrides
uv run python scripts/demo_research.py \
  --mode live \
  --crop tomato \
  --soil-type "clay loam" \
  --growth-stage "flowering" \
  --location "Yolo County, California"
```

### Streamlit Crop Research Journey App

```bash
# Launch interactive web UI on http://127.0.0.1:8501
uv run python scripts/run_app.py

# Or via Makefile
make app
```

---

## 10. Testing & Quality Gates

The default test suite runs **100% offline** using deterministic fixtures, injected fake GenAI clients, and headless Streamlit `AppTest` checks—never making live network calls even if a local `.env` exists.

```bash
# Run pytest with line + branch coverage (>=85% enforced)
uv run pytest --cov=agriculture_research --cov-report=term-missing

# Run formatting, lint, strict mypy, tests, and package build
make check
```

---

## 11. Docker

Build and run the multi-stage, non-root container locally:

```bash
# Build image
docker build -t gemini-agriculture-research-assistant:v0.1.0 .

# Run CLI demo smoke check inside the container (no API key needed)
docker run --rm --entrypoint python gemini-agriculture-research-assistant:v0.1.0 \
  scripts/demo_research.py --mode demo

# Run Streamlit UI on http://localhost:8080 in Demo Mode
docker run --rm -p 8080:8080 -e AGRI_RESEARCH_MODE=demo \
  gemini-agriculture-research-assistant:v0.1.0
```

To run the container in Live Mode, pass `-e GEMINI_API_KEY` at runtime (never bake secrets into the image).

---

## 12. Optional Cloud Run Deployment *(Not Executed)*

> [!NOTE]
> The commands below are provided **strictly as optional reference instructions** for users who choose to deploy to their own Google Cloud project. No paid cloud resources or Cloud Run services are created by this repository or its CI workflows.

```bash
# OPTIONAL — Reference only (requires user-managed GCP project, billing, and Secret Manager)
export PROJECT_ID="your-gcp-project-id"
export REGION="us-central1"

gcloud builds submit --tag "${REGION}-docker.pkg.dev/${PROJECT_ID}/apps/agri-research:v0.1.0"

gcloud run deploy gemini-agriculture-research-assistant \
  --image "${REGION}-docker.pkg.dev/${PROJECT_ID}/apps/agri-research:v0.1.0" \
  --region "${REGION}" \
  --platform managed \
  --allow-unauthenticated \
  --port 8080 \
  --set-env-vars "AGRI_RESEARCH_MODE=live,GEMINI_MODEL=gemini-2.5-flash" \
  --set-secrets "GEMINI_API_KEY=gemini-api-key:latest"
```

---

## 13. Responsible-Use Limitations

- Synthesizes publicly indexed literature and fixture metadata; does not measure your field's soil moisture tension, infiltration curve, compaction, pathogen load, or irrigation uniformity.
- Suppresses chemical dosages, fertilizer application rates, pesticide spray intervals, and rigid watering schedules by design.
- Always consult your local **Cooperative Extension** office, **Certified Crop Adviser (CCA)**, accredited diagnostic laboratory, and legally binding product labels before acting. Read [docs/responsible-use.md](docs/responsible-use.md) for full details.

---

## 14. Roadmap

- **v0.2.0:** Pluggable connectors for USDA National Agricultural Library (PubAg) and FAO AGRIS APIs alongside Google Search Grounding.
- **v0.3.0:** Read-only regional reference evapotranspiration ($\text{ET}_o$) station lookup adapter (NOAA / CIMIS / OpenET metadata).
- **v0.4.0:** Exportable Markdown/PDF research briefs for extension workshop handouts with full citation bibliography.

---

## 15. Contributing & Security

- Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and PR quality checks.
- See [SECURITY.md](SECURITY.md) for vulnerability reporting and secret-handling policies.

---

## 16. Attribution & License

- **Architectural Inspiration:** Inspired by [hastimal/ai-search-journey-lab](https://github.com/hastimal/ai-search-journey-lab), adapting its multi-stage search-journey decomposition, grounded retrieval provenance, deterministic verification philosophy, Google ADK orchestration, and OpenTelemetry tracing patterns to responsible agricultural research.
- **License:** Released under the [Apache License 2.0](LICENSE).
