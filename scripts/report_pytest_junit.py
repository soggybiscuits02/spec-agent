"""Print concise GitHub Actions annotations from pytest JUnit XML."""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def _escape(value: str) -> str:
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def main(path: str) -> int:
    xml_path = Path(path)
    if not xml_path.is_file():
        print(f"::error title=pytest diagnostics::JUnit report missing: {xml_path}")
        return 1
    root = ET.parse(xml_path).getroot()
    cases = root.findall(".//testcase")
    failures = []
    for case in cases:
        problem = case.find("failure")
        if problem is None:
            problem = case.find("error")
        if problem is None:
            continue
        detail = " ".join((problem.get("message", "") + " " + (problem.text or "")).split())
        failures.append(f"{case.get('classname', '')}::{case.get('name', '')}: {detail[:700]}")
    count = sum(1 for _ in root.findall(".//testcase"))
    if failures:
        for failure in failures:
            print(f"::error title=pytest failure::{_escape(failure)}")
        print(f"::error title=pytest summary::{len(failures)} failing/error cases among {count} reported")
        # The pytest step already carries the failing exit status; this helper
        # only enriches the run with annotations and must not mask later steps.
        return 0
    print(f"::notice title=pytest summary::{count} testcase records; no JUnit failures recorded")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: report_pytest_junit.py REPORT.xml")
    raise SystemExit(main(sys.argv[1]))
