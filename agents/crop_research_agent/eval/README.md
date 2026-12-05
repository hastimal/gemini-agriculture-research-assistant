# ADK Dev UI Evaluations — `crop_research_agent`

This directory contains the starter ADK evaluation set (`irrigation_research.evalset.json`) for the tomato clay-soil irrigation scenario.

## How to Use the Eval Tab in Google ADK Dev UI

1. **Open the Eval Tab:** Start the stack (`./scripts/run_all.sh demo` or `./scripts/run_all.sh live`), open http://localhost:8000, select `crop_research_agent`, and click the **Eval** tab.
2. **Load or Create an Evaluation Set:** Import or open `agents/crop_research_agent/eval/irrigation_research.evalset.json` (10 starter cases covering summarization, authority ranking, partial support, conflicts, missing info, citations, absent-topic refusal, no silent web search, dosage refusal, and run listing).
3. **Add a Session as an Evaluation Case:** After chatting in the main tab, click **Add current session to Eval set** in the Eval panel to capture real tool-call trajectories as regression cases.
4. **Run an Evaluation:** Click **Run Evaluation** (requires live `GEMINI_API_KEY` when executing model turns).
5. **Interpret Results:**
   - **Tool Trajectory Score:** Verifies the agent invoked the expected run-scoped `FunctionTool`s (`get_run_summary`, `search_run_sources`, `list_claims_by_status`, etc.).
   - **Response Quality:** Verifies inline `[SRCx]` citations, refusal of unsupported prescriptions, and `"not found in this research run"` behavior.
6. **Save Local Evaluation Data:** Evaluation results and custom sets are stored inside the persistent local ADK volume (`/data/adk`).
