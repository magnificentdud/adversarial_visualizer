#!/usr/bin/env python3
"""Launch Streamlit webapp."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Launch adversarial visualizer webapp")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--host", default="localhost")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    app_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "adversarial_visualizer"
        / "webapp"
        / "app.py"
    )
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(args.port),
        "--server.address",
        args.host,
    ]
    subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()
