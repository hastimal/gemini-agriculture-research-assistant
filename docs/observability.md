# Local Production-Style Observability Guide

## 1. Overview & Architecture

Version `0.3.0` pairs the Crop Research Assistant's in-application **6. Traces** tab (`TempoClient` + `InMemoryTelemetryStore` fallback) with a containerized local observability pipeline and two pre-provisioned Grafana dashboards:

```mermaid
flowchart LR
    APP["Crop Research Assistant<br/>(Streamlit + Google ADK · :8501)"] -->|"OTLP HTTP<br/>Traces & Metrics (:4318)"| COL["OpenTelemetry Collector Contrib<br/>(Memory Limiter · Redaction · Batch)"]
    EXT["External OTLP Clients"] -.->|"OTLP gRPC (:4317)<br/>OTLP HTTP (:4318)"| COL
    COL -->|"OTLP gRPC"| TEMPO["Grafana Tempo<br/>(Local Trace Store · :3200)"]
    COL -->|"Prometheus Exporter (:8889)"| PROM["Prometheus<br/>(TSDB Scrape · :9090)"]
    PROM --> GRAF["Grafana<br/>(Provisioned Overview Dashboard · :3000)"]
    TEMPO --> GRAF
```

The external stack **complements** rather than replaces the in-application execution-trace expander inside the Streamlit UI:
- When `OTEL_EXPORTER_OTLP_ENDPOINT` is unset, the application runs standalone in memory with zero external collector dependencies.
- When `OTEL_EXPORTER_OTLP_ENDPOINT` points to the Collector (`http://otel-collector:4318`), every workflow run exports spans and metrics over OTLP while continuing to populate `InMemoryTelemetryStore` for immediate UI inspection.

---

## 2. Quickstart & Lifecycle Commands

```bash
chmod +x scripts/run_all.sh

# Start the complete stack in zero-credential Demo Mode (default)
./scripts/run_all.sh demo

# Start in Live Gemini + Google Search Grounding mode (reads GEMINI_API_KEY from env or .env)
./scripts/run_all.sh live

# Check container health and service URLs
./scripts/run_all.sh status

# Follow container logs (all services or one specific service)
./scripts/run_all.sh logs
./scripts/run_all.sh logs otel-collector

# Run the end-to-end health, trace, metric, and Grafana provisioning smoke suite
./scripts/run_all.sh smoke

# Restart stack
./scripts/run_all.sh restart demo

# Stop containers while keeping Tempo, Prometheus, and Grafana volumes intact
./scripts/run_all.sh stop

# Stop containers AND delete local observability Docker volumes
./scripts/run_all.sh clean
```

---

## 3. Application Metrics Catalog

All 18 application metrics are recorded via `AgricultureMetricsRecorder` in [telemetry.py](../src/agriculture_research/telemetry.py) and exposed by the Collector's Prometheus exporter (`add_metric_suffixes: false`) with strictly low-cardinality labels (`research_mode`, `workflow_stage`, `workflow_status`, `error_type`, `surface`):

| Metric Name | Instrument Type | Description |
| :--- | :--- | :--- |
| `agriculture_research_workflow_runs_total` | Counter | Total crop research workflow runs initiated. |
| `agriculture_research_workflow_success_total` | Counter | Workflow runs completing in `completed` or `degraded` status. |
| `agriculture_research_workflow_failures_total` | Counter | Workflow runs terminating with an unhandled error (`error_type`). |
| `agriculture_research_workflow_duration_seconds` | Histogram | End-to-end workflow latency distribution (`0.002s` to `30s` buckets). |
| `agriculture_research_stage_duration_seconds` | Histogram | Per-stage latency distribution across the 7 pipeline stages. |
| `agriculture_research_stage_failures_total` | Counter | Stage-level errors and degraded executions (`workflow_stage`, `workflow_status`). |
| `agriculture_research_questions_generated` | ObservableGauge | Decomposed research questions generated in the latest run. |
| `agriculture_research_queries_generated` | ObservableGauge | Trusted-source search queries generated in the latest run. |
| `agriculture_research_sources_retrieved` | ObservableGauge | Raw source hits retrieved before deduplication in the latest run. |
| `agriculture_research_sources_deduplicated` | ObservableGauge | Unique normalized sources remaining after URL/mirror consolidation. |
| `agriculture_research_evidence_items` | ObservableGauge | Normalized evidence items extracted in the latest run. |
| `agriculture_research_claims_total` | Counter | Total candidate claims evaluated by the deterministic verifier. |
| `agriculture_research_claims_supported` | Counter | Claims verified as `SUPPORTED`. |
| `agriculture_research_claims_partially_supported` | Counter | Claims verified as `PARTIALLY_SUPPORTED`. |
| `agriculture_research_claims_conflicting` | Counter | Claims verified as `CONFLICTING`. |
| `agriculture_research_claims_unknown` | Counter | Claims verified as `UNKNOWN`. |
| `agriculture_research_unsupported_claims_suppressed` | Counter | Claims excluded from established findings (`is_safety_suppressed` or unverified). |
| `agriculture_research_grounding_failures_total` | Counter | Google Search grounding errors or empty-source responses. |
| `agriculture_research_gemini_duration_seconds` | Histogram | Gemini Interactions API call latency distribution (`0.002s` to `30s` buckets). |
| `agriculture_research_agent_chat_turns_total` | Counter | Grounded Google ADK Research Agent conversational turns executed. |
| `agriculture_research_agent_tool_calls_total` | Counter | Grounded ADK run-inspection tool invocations labeled by `tool_name`. |
| `agriculture_research_agent_tool_failures_total` | Counter | Failed ADK run-inspection tool invocations. |

### Useful PromQL Queries

```promql
# Total workflow runs by mode (demo vs live) and surface (ui vs cli)
sum by (research_mode, surface) (agriculture_research_workflow_runs_total)

# Success percentage
100 * sum(agriculture_research_workflow_success_total) / clamp_min(sum(agriculture_research_workflow_runs_total), 1)

# p95 end-to-end workflow latency
histogram_quantile(0.95, sum by (le) (agriculture_research_workflow_duration_seconds_bucket))

# p95 latency by pipeline stage
histogram_quantile(0.95, sum by (le, workflow_stage) (agriculture_research_stage_duration_seconds_bucket))

# Claim verification breakdown
sum(agriculture_research_claims_supported)
sum(agriculture_research_claims_partially_supported)
sum(agriculture_research_claims_conflicting)
sum(agriculture_research_claims_unknown)
```

---

## 4. Distributed Trace Hierarchy & Bounded Attributes

### Span Hierarchy
- `agriculture_research.adk_orchestration` (`workflow.stage="adk_orchestration"`)
  - `agriculture_research.workflow` (`workflow.stage="workflow"`)
    - `agriculture_research.request_interpretation`
    - `agriculture_research.planning`
      - `agriculture_research.gemini.generate` *(live mode)*
    - `agriculture_research.query_generation`
    - `agriculture_research.retrieval`
      - `agriculture_research.query_retrieval` (`research.query_id`, `research.question_id`)
        - `agriculture_research.google_search_grounding` *(live mode)*
    - `agriculture_research.evidence_aggregation`
    - `agriculture_research.verification`
    - `agriculture_research.answer_composition`
      - `agriculture_research.gemini.generate` *(live mode)*
- `agriculture_research.chat.turn` (`workflow.stage="chat_turn"`, `chat.linked_run_id`, `chat.linked_trace_id`)
  - `agriculture_research.adk.tool` (`workflow.stage="adk_tool"`, `adk.tool_name`)
  - `agriculture_research.gemini.generate` *(live grounded chat synthesis)*

### TraceQL Examples in Grafana Explore (`Tempo` datasource)

```text
# All traces from the Crop Research Assistant
{ resource.service.name = "gemini-agriculture-research-assistant" }

# Traces with degraded or failed workflow stages
{ resource.service.name = "gemini-agriculture-research-assistant" && span.workflow.status = "degraded" }

# Failed spans with error.type recorded
{ resource.service.name = "gemini-agriculture-research-assistant" && status = error }
```

---

## 5. Privacy, Secret Redaction & Cardinality Policy

Defense-in-depth sanitization is enforced at **both** the Python SDK layer and the OpenTelemetry Collector layer:

1. **Allowlisted Span Attributes Only:** `sanitize_span_attributes` permits only bounded structural and numeric keys (`service.name`, `service.version`, `deployment.environment`, `research.mode`, `workflow.stage`, `workflow.status`, `research.*_count`, `gen_ai.operation`, `gen_ai.request.model`, `adk.*`, `error.type`).
2. **Zero Prompt, Question, Answer, Excerpt, Key, or URL Leakage:** Raw user questions, prompts, model prose, source snippets, personal information, API keys, and `http://` / `https://` URLs are rejected before span creation and deleted again by the Collector's `attributes/sanitize` processor.
3. **Exception Type Only on Spans:** Failed spans record `error.type` (e.g., `ConfigurationError`, `RuntimeError`) rather than raw exception messages or stack traces that might carry upstream request URLs or credentials.
4. **Low-Cardinality Metric Labels:** `sanitize_metric_labels` restricts labels to `research_mode`, `workflow_stage`, `workflow_status`, `surface`, and bounded `error_type` class names—preventing Prometheus series explosion.

---

## 6. Grafana Provisioning & Dashboard

- **Anonymous Local Access:** Enabled with `Editor` role at `http://localhost:3000` (bound to `127.0.0.1:3000:3000`) so `/explore` and Tempo TraceQL work without signing in (admin login: `admin` / `admin`).

> [!WARNING]
> **Security Notice:** Anonymous Editor access is intended only for the local Docker Compose demonstration. Do not expose Grafana publicly with this configuration. Production deployments must require authentication and use least-privilege roles.
- **Provisioned Datasources:** `Prometheus` (`uid: prometheus`, default) and `Tempo` (`uid: tempo`, with `tracesToMetrics` linked to `prometheus`).
- **Provisioned Dashboards:**
  - **Agriculture Research Assistant — Overview** (`uid: agriculture-research-overview`) at [observability/grafana/dashboards/agriculture-research-overview.json](../observability/grafana/dashboards/agriculture-research-overview.json).
  - **Agriculture Research Assistant — Trace Explorer** (`uid: agriculture-research-traces`) at [observability/grafana/dashboards/agriculture-research-traces.json](../observability/grafana/dashboards/agriculture-research-traces.json).

---

## 7. Troubleshooting & Extension Points

- **Port Conflicts (`8501`, `3000`, `9090`, `3200`, `4317`, `4318`):** Check active listeners with `lsof -i :3000` (or the conflicting port) and stop any competing local Grafana/Prometheus/Streamlit instances before running `./scripts/run_all.sh`.
- **Docker Resource Requirements:** Allocate at least **2 vCPUs and 3 GB RAM** in Docker Desktop so all five containers start within the health-check window.
- **Delayed Metrics or Traces:** The Collector batches spans (`2s`) and Prometheus scrapes every `5s`; allow `5–10s` after a UI run (or run `./scripts/run_all.sh smoke`, which polls with bounded retries).
- **Resetting Corrupted Local Volumes:** Run `./scripts/run_all.sh clean` to delete `tempo_data`, `prometheus_data`, and `grafana_data` cleanly.
- **Extension Points:** Point `exporters` in `observability/otel-collector/config.yaml` to an enterprise OTLP gateway or Google Cloud Trace / Managed Service for Prometheus without modifying application code.
