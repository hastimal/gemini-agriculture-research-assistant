# Google ADK Dev UI Guide (`crop_research_agent`)

The **Google ADK Dev UI** (`adk web`) runs alongside the Streamlit application, Grafana, Prometheus, Tempo, and OpenTelemetry Collector when you start the stack with `./scripts/run_all.sh demo` or `./scripts/run_all.sh live`.

> [!WARNING]
> **Security Notice:** The ADK Dev UI is a development and debugging interface. It is bound to localhost (`127.0.0.1:8000:8000`) and must not be exposed publicly or used as a production user interface.

---

## 1. Streamlit Research Agent vs. Google ADK Dev UI

| Feature | Streamlit **5. Research Agent** | **Google ADK Dev UI** (`http://localhost:8000`) |
| :--- | :--- | :--- |
| **Audience** | End-users, researchers, extension educators | Developers, prompt/tool engineers, evaluators |
| **Capabilities** | Clean grounded Q&A, suggested prompts, `[SRCx]` citations | Live **Event** inspector, **State** inspector, **Tool** call/result payloads, **Eval** runner |
| **Shared Context** | Exports completed runs atomically to `/data/runs` | Reads latest or `selected_run_id` run from `/data/runs` |

---

## 2. Quickstart & Navigation

```bash
./scripts/run_all.sh demo   # Offline demo mode (no API key required)
./scripts/run_all.sh live   # Live Gemini mode (reads GEMINI_API_KEY from env or .env)
```

1. Open **http://localhost:8000** (or click **🤖 Open ADK Dev UI** in the Streamlit header).
2. In the **Agent** dropdown, select **`crop_research_agent`**.
3. Create or switch sessions in the **Sessions** panel (persisted in SQLite at `/data/adk/sessions.db`).
4. Inspect bounded run metadata in the **State** tab (`selected_run_id`, `selected_trace_id`, `source_count`, `supported_claim_count`, `conversation_turn_count`, etc.).
5. Inspect **Events** and expandable **Tool Calls / Tool Results** for every turn.

---

## 3. Shared Research-Run Context & Demo vs. Live Mode

- Whenever a workflow completes in Streamlit, `SharedRunStore` writes a validated, secret-free `SharedRunSnapshot` to `/data/runs/<run_id>.json` and updates `/data/runs/latest.json` atomically.
- `crop_research_agent` loads `latest.json` by default, switches runs via `list_available_runs` / `select_research_run`, and falls back to deterministic demo fixtures when no exported run exists.
- Normal chat turns **never** perform silent web searches.

---

## 4. Evaluations (`Eval` Tab)

1. Open the **Eval** tab in ADK Dev UI.
2. Load `agents/crop_research_agent/eval/irrigation_research.evalset.json` (10 starter cases).
3. You can also click **Add current session to Eval set** to save real debugging sessions as regression cases.
4. Run evaluations and inspect **Tool Trajectory** and **Response Quality** scores.

---

## 5. Persistence, Resetting Sessions & Troubleshooting

- `./scripts/run_all.sh stop` preserves SQLite sessions, artifacts, and shared runs.
- `./scripts/run_all.sh clean` removes all containers and permanently deletes `adk_data`, `shared_runs_data`, `tempo_data`, `prometheus_data`, and `grafana_data`.
- **Troubleshooting:** If port `8000` is in use, check `lsof -i :8000`. If live model turns fail, verify `GEMINI_API_KEY` is set and valid.
