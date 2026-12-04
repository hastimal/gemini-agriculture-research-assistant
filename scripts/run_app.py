#!/usr/bin/env python3
"""Launch the Streamlit Crop Research Journey application."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for launching the Streamlit UI."""
    parser = argparse.ArgumentParser(
        description="Start the Gemini Agriculture Research Assistant Streamlit web interface."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Port to serve Streamlit on (default: 8501).",
    )
    parser.add_argument(
        "--address",
        default="127.0.0.1",
        help="Bind address for Streamlit (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run Streamlit in headless mode without opening a browser window.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute `streamlit run` against `src/agriculture_research/app.py`."""
    args = build_parser().parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    app_path = repo_root / "src" / "agriculture_research" / "app.py"

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        f"--server.port={args.port}",
        f"--server.address={args.address}",
    ]
    if args.headless:
        cmd.append("--server.headless=true")

    completed = subprocess.run(cmd, cwd=str(repo_root), check=False)
    return completed.returncode


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(override=False)
    raise SystemExit(main())
