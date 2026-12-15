from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_ci_junit_report_emits_failure_annotation(tmp_path):
    report = tmp_path / "pytest.xml"
    report.write_text(
        '<testsuite tests="1" failures="1"><testcase classname="sample" name="test_bad">'
        '<failure message="assertion">expected true</failure></testcase></testsuite>',
        encoding="utf-8",
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "report_pytest_junit.py"
    result = subprocess.run(
        [sys.executable, str(script), str(report)], text=True, capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    assert "sample::test_bad" in result.stdout
    assert "expected true" in result.stdout


def test_ci_junit_report_handles_missing_xml(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "report_pytest_junit.py"
    result = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "missing.xml")],
        text=True, capture_output=True, check=False,
    )
    assert result.returncode == 1
    assert "JUnit report missing" in result.stdout
