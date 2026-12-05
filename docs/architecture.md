# Architecture — Gemini Agriculture Research Assistant

## 1. Guiding Principle

> **Agents reason and plan; grounded tools retrieve; deterministic Python verifies; human professionals decide.**

Agricultural research questions involve interacting biological, edaphic (soil), climatic, and economic variables. Rather than asking an LLM to emit unverified advice in a single opaque prompt, **Gemini Agriculture Research Assistant** decomposes every question into an inspectable, 7-stage pipeline with strict provenance and deterministic safety invariants.

This architecture adapts proven orchestration, fan-out, grounding, deterministic evaluation, and OpenTelemetry patterns from [ai-search-journey-lab](https://github.com/hastimal/ai-search-journey-lab) specifically for responsible crop and extension research—omitting commercial ranking, Maps/Places discovery, brand analytics, and database dependencies.

---

## 2. End-to-End Pipeline

```mermaid
flowchart TD
    UQ["User Crop Question + Optional Context Overrides"] --> RI["1. Request Interpretation<br/>Provided Facts vs. Inferred Context"]
    RI --> RP["2. Research Planner<br/>Decompose Non-Duplicative Questions & Missing Local Info"]
    RP --> QG["3. Query Generation<br/>Trusted Agricultural Domain Targeting"]
    QG --> RET["4. Evidence Researcher<br/>Gemini + Google Search Grounding / Fixture Provider"]
    RET --> AGG["5. Evidence Aggregator<br/>URL Canonicalization · Duplicate Merge · Fact vs. Interpretation"]
    AGG --> VER["6. Deterministic Verifier<br/>SUPPORTED · PARTIALLY_SUPPORTED · CONFLICTING · UNKNOWN"]
    VER --> ANS["7. Grounded Answer Composer<br/>[SRCx] Inline Citations · Conflicts · Gaps · Responsible-Use Notice"]
    ANS --> HD["Human Agronomic Inspection & Local Extension Consultation"]
```

---

## 3. Component Responsibilities

| Module | Role | Key Guarantees |
| :--- | :--- | :--- |
| `models.py` | Typed Pydantic v2 contracts | Enforces `ConfigDict(extra="forbid")`, authority tiers, and verification enums across all boundaries. |
| `config.py` | Environment settings & logging | Loads configuration strictly from environment variables; formats structured JSON logs with automatic secret redaction. |
| `planner.py` | Context & question decomposition | Extracts crop, variety, soil, stage, climate, objective, and constraints; separates `provided_facts` from `inferred_context`; deduplicates sub-questions; flags missing local field variables. |
| `retrieval.py` | Grounded search & source policy | Calls official `google-genai` Interactions API (`tools=[{"type": "google_search"}]`); extracts `output_text`, search queries, and `url_citation` annotations (including institutional classification across redirect URLs); degrades gracefully on partial failures. |
| `evidence.py` | Normalization & provenance | Canonicalizes URLs, merges duplicate hits and mirror publications, maps `query_to_source_ids`, consolidates high-overlap untagged facts, and keeps `extracted_fact` separate from `model_interpretation`. |
| `verifier.py` | Deterministic claim evaluation | Scores claim-to-evidence alignment, source authority tier, recency, crop/stage match, geographic transferability, contradictions, and explicit `is_safety_suppressed` guardrails. |
| `answer.py` | Grounded synthesis | Emits established findings **only** for verified claims with valid `[SRCx]` citations; surfaces conflicts, missing local measurements, next questions, and responsible-use notices. |
| `workflow.py` | Pipeline & span orchestration | Executes all 7 stages + per-query `agriculture_research.query_retrieval` fan-out spans, recording `QueryExecutionRecord`s and `RunKpiSummary` metrics. |
| `adk/` | Google ADK orchestration & chat | Exposes `CropResearchAgent` plus `ResearchRunChatAgent` and 11 run-scoped `FunctionTool`s (`RunScopedToolset`) for strictly grounded post-run chat without silent web searches. |
| `tempo_client.py` | Tempo trace inspection | Queries Grafana Tempo `/api/traces/<trace_id>` and `/api/search`, builds hierarchical span trees and waterfall offsets, and falls back cleanly to `InMemoryTelemetryStore`. |
| `telemetry.py` | Observability | OpenTelemetry traces/metrics, OTLP HTTP export, and bounded `InMemoryTelemetryStore` with strict secret/prompt/URL sanitization. |
| `ui/` & `app.py` | Six-tab Streamlit UI | Modular *Crop Research Assistant* shell (`Research`, `Query Fan-Out`, `Evidence`, `Verification`, `Research Agent`, `Traces`) with multi-run session history and CSV/JSON exports. |

---

## 4. Provider Interfaces & Extensibility

`planner.py`, `retrieval.py`, and `answer.py` define Python `Protocol` interfaces (`PlannerBackend`, `RetrievalBackend`, `AnswerSynthesisBackend`) injected into `ResearchWorkflow`:

- **Offline / Demo & Test Doubles:** `DeterministicPlannerBackend` and `DemoFixtureRetrievalBackend` run in milliseconds with zero network calls or cloud credentials.
- **Live Gemini + Google Search Grounding:** `GeminiPlannerBackend`, `GeminiSearchRetrievalBackend`, and `GeminiAnswerSynthesisBackend` connect to Gemini models (`GEMINI_MODEL`, with automatic fallback to `GEMINI_FALLBACK_MODEL`).
- **Future Backends:** Custom institutional corpora (e.g., USDA PubAg API, FAO AGRIS, or university extension APIs) can implement `RetrievalBackend` without changing downstream aggregation, verification, or UI code.

---

## 5. Observability Design

Every workflow run generates a unique `run_id` (`agri_<hex>`) and records nested OpenTelemetry spans:

1. `agriculture_research.workflow` (root span)
2. `agriculture_research.request_interpretation`
3. `agriculture_research.planning`
4. `agriculture_research.query_generation`
5. `agriculture_research.retrieval`
6. `agriculture_research.evidence_aggregation`
7. `agriculture_research.verification`
8. `agriculture_research.answer_composition`

Span attributes record counts (`questions`, `queries`, `sources`, `evidence_items`, `verified_claims`), status (`OK`/`ERROR`), and latency (`duration_ms`). Sensitive keys (`api_key`, `token`, `secret`, `prompt`, `authorization`) and URL query strings are automatically stripped before spans enter `InMemoryTelemetryStore`.
