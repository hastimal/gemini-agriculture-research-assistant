# Visual Assets & Reproducible UI Screenshots

- `crop-research-architecture.svg`: High-resolution vector diagram of the 7-stage evidence-grounded crop research workflow embedded in `README.md`.

## Capturing Fresh Streamlit UI Screenshots

To capture reproducible screenshots of the **Crop Research Journey** interface in deterministic offline Demo Mode (no API key required):

1. Start the application in headless mode:
   ```bash
   uv run python scripts/run_app.py --port 8501 --headless
   ```
2. Open `http://localhost:8501` in your browser at `1440x900` viewport resolution.
3. Click **🔬 Run Crop Research Journey** with the default tomato drought scenario loaded.
4. Save screenshots under `assets/screenshots/` (for example `assets/screenshots/crop-research-journey-demo.png`).
