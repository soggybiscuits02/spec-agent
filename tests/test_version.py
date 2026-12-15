from __future__ import annotations

import re
from pathlib import Path

from spec_agent import __version__


def test_package_and_project_metadata_versions_match():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    project = re.search(r'(?m)^version\s*=\s*"([^"]+)"\s*$', text)
    assert project is not None
    assert __version__ == project.group(1) == "0.4.0"
