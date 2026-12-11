"""
One-command local launcher for FiberPulse.

Usage:
    python run.py
"""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    app_path = Path(__file__).resolve().parent / "app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.headless=true",
    ]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
