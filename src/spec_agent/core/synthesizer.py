"""Experimental counterfactual test-summary candidates.

Only summaries are synthesized; the prior failure candidate is retained as
observed. Callers must explicitly opt in, provide a stable suite key and
workspace digest, and apply the strict clean-pass canonicalizer. This module
makes no claim that a matching summary implies prompt equivalence for arbitrary
model/tool transcripts.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from collections.abc import Callable
from typing import Literal

from spec_agent.tools.canonicalize import (
    _ENVELOPE,
    _JSON_EXIT_KEYS,
    _JSON_STDOUT_KEYS,
    _object_without_duplicates,
    canonicalize_clean_pass_summary,
)


@dataclass(frozen=True)
class TestSummary:
    framework: Literal["pytest", "unittest", "cargo"]
    total: int
    passed: int
    failed: int
    summary: str
    workspace_digest: str
    raw_output: str
    pass_candidate: str


@dataclass(frozen=True)
class SummaryCandidates:
    framework: Literal["pytest", "unittest", "cargo"]
    total: int
    predicted_pass_summary: str
    previous_failure_summary: str
    previous_failure_output: str
    representation: Literal["summary_only"] = "summary_only"


_PYTEST = re.compile(
    r"^\s*(?P<failed>\d+) failed, (?P<passed>\d+) passed"
    r"(?: in [0-9]+(?:\.[0-9]+)?s)?\s*$"
)
_UNITTEST_RAN = re.compile(r"^Ran (?P<total>\d+) tests? in [0-9]+(?:\.[0-9]+)?s\s*$")
_UNITTEST_FAILED = re.compile(r"^FAILED \(failures=(?P<failed>[1-9]\d*)\)\s*$")
_CARGO_FAILED = re.compile(
    r"^test result: FAILED\. (?P<passed>\d+) passed; (?P<failed>[1-9]\d*) failed; "
    r"0 ignored; 0 measured; 0 filtered out; finished in [0-9]+(?:\.[0-9]+)?s\s*$"
)


def _unwrap_failure_output(
    output: str,
) -> tuple[str, Callable[[str], str]] | None:
    """Return runner stdout and a wrapper that builds a candidate observation."""
    envelope = _ENVELOPE.fullmatch(output)
    if envelope is not None:
        code, stdout, _stderr = envelope.groups()
        if int(code) == 0:
            return None
        return stdout, lambda summary: f"exit_code: 0\nstdout:\n{summary}\nstderr:\n"
    if output.lstrip().startswith("{"):
        try:
            payload = json.loads(output, object_pairs_hook=_object_without_duplicates)
        except (json.JSONDecodeError, ValueError):
            return None
        if isinstance(payload, dict):
            exit_keys = [key for key in _JSON_EXIT_KEYS if key in payload]
            output_keys = [key for key in _JSON_STDOUT_KEYS if key in payload]
            allowed = set(exit_keys + output_keys + (["stderr"] if "stderr" in payload else []))
            if (
                len(exit_keys) == len(output_keys) == 1
                and set(payload) == allowed
                and type(payload[exit_keys[0]]) is int
                and payload[exit_keys[0]] != 0
                and isinstance(payload[output_keys[0]], str)
                and ("stderr" not in payload or isinstance(payload["stderr"], str))
            ):
                exit_key, output_key = exit_keys[0], output_keys[0]

                def format_json(summary: str) -> str:
                    candidate = dict(payload)
                    candidate[exit_key] = 0
                    candidate[output_key] = summary
                    if "stderr" in candidate:
                        candidate["stderr"] = ""
                    return json.dumps(
                        candidate, sort_keys=True, separators=(",", ":"),
                        ensure_ascii=False, allow_nan=False,
                    )

                return payload[output_key], format_json
        return None
    return output, lambda summary: summary


def parse_failing_test_summary(
    output: str,
) -> tuple[str, int, int, int, str, str] | None:
    """Parse narrow failure footers and retain the original observation.

    Unsupported statuses (skips, errors, xfail, reruns, filtered tests, cargo
    ignored/measured tests, etc.) abstain rather than guessing total tests.
    """
    if not isinstance(output, str):
        return None
    extracted = _unwrap_failure_output(output)
    if extracted is None:
        return None
    stdout, wrapper = extracted
    lines = stdout.splitlines()
    for line in reversed(lines):
        match = _PYTEST.fullmatch(line)
        if match:
            failed, passed = int(match["failed"]), int(match["passed"])
            if failed < 1:
                return None
            total = failed + passed
            summary = f"{failed} failed, {passed} passed"
            pass_output = wrapper(f"{total} passed")
            return "pytest", total, passed, failed, summary, pass_output

    ran_index = next(
        (i for i in range(len(lines) - 1, -1, -1) if _UNITTEST_RAN.fullmatch(lines[i])),
        None,
    )
    if ran_index is not None:
        ran = _UNITTEST_RAN.fullmatch(lines[ran_index])
        assert ran is not None
        total = int(ran["total"])
        status = next((line for line in lines[ran_index + 1 :] if line.strip()), "")
        failed = _UNITTEST_FAILED.fullmatch(status)
        if failed and 1 <= int(failed["failed"]) <= total:
            count = int(failed["failed"])
            summary = f"Ran {total} tests; FAILED (failures={count})"
            pass_output = wrapper(f"Ran {total} tests\n\nOK")
            return "unittest", total, total - count, count, summary, pass_output

    for line in reversed(lines):
        cargo = _CARGO_FAILED.fullmatch(line)
        if cargo:
            passed, failed = int(cargo["passed"]), int(cargo["failed"])
            total = passed + failed
            summary = (
                f"test result: FAILED. {passed} passed; {failed} failed; "
                "0 ignored; 0 measured; 0 filtered out"
            )
            pass_output = wrapper(
                f"test result: ok. {total} passed; 0 failed; 0 ignored; "
                "0 measured; 0 filtered out"
            )
            return "cargo", total, passed, failed, summary, pass_output
    return None


def parse_passing_test_summary(output: str, framework: str) -> str | None:
    """Project clean recognized passing output for the local demo/test harness."""
    if framework not in {"pytest", "unittest", "cargo"}:
        return None
    projected = canonicalize_clean_pass_summary(output)
    return projected if projected != output else None


class CounterfactualStateSynthesizer:
    """Bounded prior-failure store, cold-digest-only and opt-in by its caller.

    A caller supplies a stable suite key across source edits, plus opaque
    workspace digests. Candidates are available only when the current digest
    differs from the observed failure's digest. A successful or unrecognized
    run clears that suite's prior failure, avoiding stale failure reuse.
    """

    def __init__(
        self, *, max_suites: int = 256, max_failure_bytes: int = 64 * 1024
    ) -> None:
        if type(max_suites) is not int or max_suites < 1:
            raise ValueError("max_suites must be a positive integer")
        if type(max_failure_bytes) is not int or max_failure_bytes < 1:
            raise ValueError("max_failure_bytes must be a positive integer")
        self.max_suites = max_suites
        self.max_failure_bytes = max_failure_bytes
        self._failures: dict[str, TestSummary] = {}

    def observe(self, suite_key: str, output: str, workspace_digest: str) -> bool:
        if not isinstance(suite_key, str) or not suite_key:
            raise ValueError("suite_key must be a non-empty string")
        if not isinstance(workspace_digest, str) or not workspace_digest:
            raise ValueError("workspace_digest must be a non-empty string")
        if len(output.encode("utf-8", errors="replace")) > self.max_failure_bytes:
            self._failures.pop(suite_key, None)
            return False
        parsed = parse_failing_test_summary(output)
        if parsed is None:
            self._failures.pop(suite_key, None)
            return False
        framework, total, passed, failed, summary, pass_candidate = parsed
        self._failures.pop(suite_key, None)
        self._failures[suite_key] = TestSummary(
            framework, total, passed, failed, summary, workspace_digest,
            output, pass_candidate,
        )
        while len(self._failures) > self.max_suites:
            self._failures.pop(next(iter(self._failures)))
        return True

    def predict(
        self, suite_key: str, workspace_digest: str
    ) -> tuple[SummaryCandidates, ...]:
        if not isinstance(workspace_digest, str) or not workspace_digest:
            return ()
        previous = self._failures.get(suite_key)
        if previous is None or previous.workspace_digest == workspace_digest:
            return ()
        return (
            SummaryCandidates(
                previous.framework,
                previous.total,
                previous.pass_candidate,
                previous.summary,
                previous.raw_output,
            ),
        )

    def clear(self, suite_key: str | None = None) -> None:
        if suite_key is None:
            self._failures.clear()
        else:
            self._failures.pop(suite_key, None)
