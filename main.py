"""Convenience entrypoint for running the Talent Market Scout Agent from the repo root.

Usage:
    python main.py --role "Data Analyst" --location "Bangalore, India"
    python main.py --role "Engineer" --location "Texas"
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from talent_scout.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
