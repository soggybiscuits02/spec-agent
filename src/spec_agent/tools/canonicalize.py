"""Conservative canonicalization for successful pytest output.

Only the volatile duration on a recognized passing summary is removed. The
helper supports the repository's subprocess envelope, plain multiline output,
and opt-in structured JSON tool envelopes with an explicit zero exit code.
Failure output and unknown shapes are returned unchanged.
"""

from __future__ import annotations

import json
import re
from typing import Any

_ENVELOPE = re.compile(
    r"\Aexit_code: (-?\d+)\nstdout:\n(.*)\nstderr:\n(.*)\Z", re.DOTALL
)
_STATUS = r"(?:passed|failed|errors?|skipped|xfailed|xpassed|warnings?)"
_SUMMARY = re.compile(
    rf"^(?P<leading>\s*)(?P<counts>\d+\s+{_STATUS}(?:,\s*\d+\s+{_STATUS})*)"
    rf"(?P<duration>\s+in\s+\d+(?:\.\d+)?s)?(?P<trailing>\s*)$",
    re.IGNORECASE,
)
_COUNT = re.compile(rf"(\d+)\s+({_STATUS})", re.IGNORECASE)
_FAILURE_STATUSES = {"failed", "error", "errors", "xpassed"}
_EXIT_HEADER = re.compile(
    r"^\s*(?:exit\s*code|exit_code|returncode)\s*[:=]\s*(-?\d+)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_FAILURE_LINE = re.compile(r"^\s*(?:FAILED\b|ERROR\b|ERRORS\b)", re.IGNORECASE | re.MULTILINE)
_JSON_STDOUT_KEYS = ("output", "stdout", "result", "content")
_JSON_EXIT_KEYS = ("exit_code", "returncode")


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _envelope(output: str) -> tuple[int, str, str] | None:
    match = _ENVELOPE.fullmatch(output)
    if match is None:
        return None
    return int(match.group(1)), match.group(2), match.group(3)


def _counts_from_summary(line: str) -> dict[str, int] | None:
    match = _SUMMARY.fullmatch(line)
    if match is None:
        return None
    counts: dict[str, int] = {}
    for count, status in _COUNT.findall(match.group("counts")):
        status = status.lower()
        counts[status] = counts.get(status, 0) + int(count)
    return counts or None


def pytest_outcome_counts(output: str) -> dict[str, int] | None:
    """Return counts from the final recognized summary in a subprocess envelope."""
    envelope = _envelope(output)
    if envelope is None:
        return None
    _exit_code, stdout, _stderr = envelope
    for line in reversed(stdout.splitlines()):
        counts = _counts_from_summary(line)
        if counts is not None:
            return counts
    return None


def _canonicalize_plain_pytest_output(output: str) -> str:
    # Any explicit nonzero command status or obvious failure line makes the
    # entire output opaque. This deliberately prefers false negatives over
    # normalizing diagnostics that may affect a corrective model turn.
    exit_codes = [int(value) for value in _EXIT_HEADER.findall(output)]
    if any(code != 0 for code in exit_codes) or _FAILURE_LINE.search(output):
        return output

    lines = output.splitlines(keepends=True)
    summary_index: int | None = None
    summary_match: re.Match[str] | None = None
    for index in range(len(lines) - 1, -1, -1):
        content = lines[index].rstrip("\r\n")
        if not content.strip():
            continue
        match = _SUMMARY.fullmatch(content)
        if match is not None:
            summary_index = index
            summary_match = match
        break
    if summary_index is None or summary_match is None:
        return output
    counts = _counts_from_summary(summary_match.group(0))
    if not counts or any(counts.get(status, 0) for status in _FAILURE_STATUSES):
        return output
    duration = summary_match.group("duration")
    if not duration:
        return output

    original = lines[summary_index]
    ending = ""
    content = original
    if content.endswith("\r\n"):
        content, ending = content[:-2], "\r\n"
    elif content.endswith(("\n", "\r")):
        content, ending = content[:-1], content[-1]
    content = (
        summary_match.group("leading")
        + summary_match.group("counts")
        + summary_match.group("trailing")
    )
    lines[summary_index] = content + ending
    return "".join(lines)


def _canonicalize_json_envelope(output: str) -> str | None:
    if not output.lstrip().startswith("{"):
        return None
    try:
        payload = json.loads(output, object_pairs_hook=_object_without_duplicates)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    exit_values = [payload[key] for key in _JSON_EXIT_KEYS if key in payload]
    if not exit_values or any(type(value) is not int or value != 0 for value in exit_values):
        return None
    stdout_values = [key for key in _JSON_STDOUT_KEYS if key in payload]
    if len(stdout_values) != 1:
        return None
    key = stdout_values[0]
    inner = payload[key]
    if not isinstance(inner, str):
        return None
    normalized = canonicalize_pytest_output(inner)
    if normalized == inner:
        return output
    payload[key] = normalized
    try:
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        )
    except (TypeError, ValueError):
        return output


def canonicalize_pytest_output(output: str) -> str:
    """Remove only a successful pytest summary's volatile duration.

    Accepted forms are this project's ``exit_code/stdout/stderr`` envelope,
    plain multiline stdout, or a JSON object with exactly one recognized
    stdout string field and an explicit zero ``exit_code`` or ``returncode``.
    JSON envelopes are re-serialized deterministically only when their inner
    output changes. Nonzero exit headers, failure/error lines, unrecognized
    summaries, malformed JSON, and unknown shapes are unchanged.
    """
    if not isinstance(output, str):
        return output

    envelope = _envelope(output)
    if envelope is not None:
        exit_code, stdout, stderr = envelope
        if exit_code != 0:
            return output
        normalized_stdout = _canonicalize_plain_pytest_output(stdout)
        if normalized_stdout == stdout:
            return output
        return f"exit_code: {exit_code}\nstdout:\n{normalized_stdout}\nstderr:\n{stderr}"

    json_result = _canonicalize_json_envelope(output)
    if json_result is not None:
        return json_result
    return _canonicalize_plain_pytest_output(output)
