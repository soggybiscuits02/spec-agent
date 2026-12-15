"""Run the suite from a pre-commit-managed Python environment."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from pytest import main as pytest_main  # noqa: E402

raise SystemExit(pytest_main(["-q"]))
