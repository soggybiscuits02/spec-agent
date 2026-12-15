"""Conservative canonicalizers for successful test-runner summaries.

Each projection is deliberately narrow: it requires an explicit zero exit
status (or the repository's subprocess envelope), a recognized success footer,
and no warning/failure diagnostics. Unknown output is returned byte-for-byte.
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
_WARNING_LINE = re.compile(r"^\s*(?:WARNING|WARN|RESOURCEWARNING|DEPRECATIONWARNING)\b", re.IGNORECASE | re.MULTILINE)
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
            summary_index, summary_match = index, match
        break
    if summary_index is None or summary_match is None:
        return output
    counts = _counts_from_summary(summary_match.group(0))
    if not counts or any(counts.get(status, 0) for status in _FAILURE_STATUSES):
        return output
    if not summary_match.group("duration"):
        return output
    original = lines[summary_index]
    ending = ""
    content = original
    if content.endswith("\r\n"):
        content, ending = content[:-2], "\r\n"
    elif content.endswith(("\n", "\r")):
        content, ending = content[:-1], content[-1]
    lines[summary_index] = (
        summary_match.group("leading") + summary_match.group("counts")
        + summary_match.group("trailing") + ending
    )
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
    exits = [payload[key] for key in _JSON_EXIT_KEYS if key in payload]
    if not exits or any(type(value) is not int or value != 0 for value in exits):
        return None
    fields = [key for key in _JSON_STDOUT_KEYS if key in payload]
    if len(fields) != 1 or not isinstance(payload[fields[0]], str):
        return None
    key, inner = fields[0], payload[fields[0]]
    normalized = canonicalize_pytest_output(inner)
    if normalized == inner:
        return output
    payload[key] = normalized
    try:
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return output


def canonicalize_pytest_output(output: str) -> str:
    """Remove only a successful pytest summary's volatile duration."""
    if not isinstance(output, str):
        return output
    envelope = _envelope(output)
    if envelope is not None:
        exit_code, stdout, stderr = envelope
        if exit_code != 0:
            return output
        normalized = _canonicalize_plain_pytest_output(stdout)
        if normalized == stdout:
            return output
        return f"exit_code: {exit_code}\nstdout:\n{normalized}\nstderr:\n{stderr}"
    json_result = _canonicalize_json_envelope(output)
    if json_result is not None:
        return json_result
    return _canonicalize_plain_pytest_output(output)


def _successful_stdout(output: str) -> tuple[str, str] | None:
    """Return (stdout, rewrapper) only when an explicit zero status is known."""
    envelope = _envelope(output)
    if envelope is not None:
        code, stdout, stderr = envelope
        if code != 0 or stderr:
            return None
        return stdout, lambda normalized: f"exit_code: 0\nstdout:\n{normalized}\nstderr:\n"
    headers = [int(value) for value in _EXIT_HEADER.findall(output)]
    if not headers or any(code != 0 for code in headers):
        return None
    # Plain explicit status headers are kept in place; only the recognized
    # runner footer is projected.
    return output, lambda normalized: _replace_stdout_region(output, normalized)


def _replace_stdout_region(original: str, normalized: str) -> str:
    # In plain output the canonicalizer is expected to preserve header lines;
    # this callback is replaced by a focused line substitution below.
    old_lines = original.splitlines(keepends=True)
    new_lines = normalized.splitlines(keepends=True)
    if len(old_lines) != len(new_lines):
        return original
    return "".join(new_lines)


def _has_warning_or_failure(text: str) -> bool:
    return bool(_WARNING_LINE.search(text) or _FAILURE_LINE.search(text))


def canonicalize_unittest_output(output: str) -> str:
    """Normalize only ``unittest``'s successful ``Ran ... in ...`` footer.

    An explicit zero exit status is mandatory. Warnings, failure markers,
    nonzero status, missing ``OK`` footer, and unrecognized output are opaque.
    """
    if not isinstance(output, str):
        return output
    successful = _successful_stdout(output)
    if successful is None:
        return output
    stdout, rewrap = successful
    if _has_warning_or_failure(stdout):
        return output
    lines = stdout.splitlines(keepends=True)
    footer = re.compile(r"^(Ran\s+\d+\s+tests?\s+in\s+)(\d+(?:\.\d+)?s)(\s*)$")
    indices = [i for i, line in enumerate(lines) if line.rstrip("\r\n") == "OK" or line.rstrip("\r\n").startswith("OK (")]
    if not indices or not lines:
        return output
    last = len(lines) - 1
    while last >= 0 and not lines[last].strip():
        last -= 1
    if last != indices[-1]:
        return output
    summary_index = last - 1
    while summary_index >= 0 and not lines[summary_index].strip():
        summary_index -= 1
    if summary_index < 0:
        return output
    summary = lines[summary_index].rstrip("\r\n")
    match = footer.fullmatch(summary)
    if match is None:
        return output
    ending = lines[summary_index][len(summary):]
    lines[summary_index] = match.group(1) + "<duration>" + match.group(3) + ending
    normalized = "".join(lines)
    return rewrap(normalized)


def canonicalize_cargo_test_output(output: str) -> str:
    """Normalize only a successful Cargo test result's elapsed duration."""
    if not isinstance(output, str):
        return output
    successful = _successful_stdout(output)
    if successful is None:
        return output
    stdout, rewrap = successful
    if _has_warning_or_failure(stdout) or _has_warning_or_failure(output):
        return output
    lines = stdout.splitlines(keepends=True)
    summary = re.compile(
        r"^(test result: ok\.\s+\d+ passed;\s+0 failed;\s+\d+ ignored;\s+\d+ measured;\s+\d+ filtered out);\s+finished in (\d+(?:\.\d+)?s)(\s*)$"
    )
    matches = [index for index, line in enumerate(lines) if summary.fullmatch(line.rstrip("\r\n"))]
    if not matches:
        return output
    index = matches[-1]
    raw_line = lines[index]
    content = raw_line.rstrip("\r\n")
    match = summary.fullmatch(content)
    assert match is not None
    ending = raw_line[len(content):]
    lines[index] = match.group(1) + " finished in <duration>" + match.group(3) + ending
    return rewrap("".join(lines))


_CLEAN_PYTEST_SUMMARY = re.compile(
    r"^=+\s*(?P<count_wrapped>\d+) passed in \d+(?:\.\d+)?s\s*=+$|"
    r"^\s*(?P<count_plain>\d+) passed in \d+(?:\.\d+)?s\s*$"
)
_PYTEST_PROGRESS = re.compile(r"^(?P<dots>\.+)\s*(?:\[\s*100%\])?$")
_PYTEST_FILE_PROGRESS = re.compile(
    r"^[\w./\\-]+\.py\s+(?P<dots>\.+)\s+\[\s*100%\]$"
)
_PYTEST_COLLECTION = re.compile(r"^collected (?P<count>\d+) items?$")
_PYTEST_BANNERS = (
    # This cosmetic heading contains no environment or configuration values.
    re.compile(r"^=+ test session starts =+$"),
    re.compile(r"^=+ [\d]+ passed in [\d.]+s =+$"),
)
_UNITTEST_PLAIN_SUMMARY = re.compile(
    r"^Ran (?P<count>\d+) tests? in \d+(?:\.\d+)?s$"
)
_CARGO_RUNNING = re.compile(r"^running (?P<count>\d+) tests?$")
_CARGO_TEST_OK = re.compile(r"^test [\w:./-]+ \.\.\. ok$")
_CARGO_CLEAN_SUMMARY = re.compile(
    r"^test result: ok\. (?P<count>\d+) passed; 0 failed; 0 ignored; "
    r"0 measured; 0 filtered out; finished in \d+(?:\.\d+)?s$"
)


def _clean_pytest_pass(stdout: str) -> str | None:
    lines = stdout.splitlines()
    significant = [(index, line.rstrip("\r")) for index, line in enumerate(lines) if line.strip()]
    if not significant:
        return None
    summary_index, summary_line = significant[-1]
    match = _CLEAN_PYTEST_SUMMARY.fullmatch(summary_line)
    if match is None:
        return None
    count = int(match.group("count_wrapped") or match.group("count_plain"))
    if count < 1:
        return None
    seen_collected: int | None = None
    progress_dots = 0
    for _, line in significant[:-1]:
        collection = _PYTEST_COLLECTION.fullmatch(line)
        if collection:
            if seen_collected is not None:
                return None
            seen_collected = int(collection.group("count"))
            continue
        progress = _PYTEST_PROGRESS.fullmatch(line) or _PYTEST_FILE_PROGRESS.fullmatch(line)
        if progress:
            progress_dots += len(progress.group("dots"))
            continue
        if any(pattern.fullmatch(line) for pattern in _PYTEST_BANNERS):
            continue
        return None
    if seen_collected is not None and seen_collected != count:
        return None
    if progress_dots and progress_dots != count:
        return None
    if seen_collected is not None and progress_dots and seen_collected != progress_dots:
        return None
    # Blank lines are permitted only as runner separators; every nonblank line
    # above the summary has already passed the strict allowlist.
    return f"{count} passed"


def _clean_unittest_pass(stdout: str) -> str | None:
    lines = [line.rstrip("\r") for line in stdout.splitlines()]
    nonblank = [(index, line) for index, line in enumerate(lines) if line.strip()]
    if len(nonblank) < 2 or nonblank[-1][1] != "OK":
        return None
    ran_index, ran_line = nonblank[-2]
    ran = _UNITTEST_PLAIN_SUMMARY.fullmatch(ran_line)
    if ran is None:
        return None
    count = int(ran.group("count"))
    if count < 1:
        return None
    for _, line in nonblank[:-2]:
        if line == "." * count or (line and set(line) == {"-"} and len(line) >= 10):
            continue
        return None
    return f"Ran {count} tests\n\nOK"


def _clean_cargo_pass(stdout: str) -> str | None:
    lines = [line.rstrip("\r") for line in stdout.splitlines()]
    nonblank = [(index, line) for index, line in enumerate(lines) if line.strip()]
    if not nonblank:
        return None
    summary_match = _CARGO_CLEAN_SUMMARY.fullmatch(nonblank[-1][1])
    if summary_match is None:
        return None
    count = int(summary_match.group("count"))
    if count < 1:
        return None
    running_counts = [
        int(match.group("count"))
        for _, line in nonblank[:-1]
        if (match := _CARGO_RUNNING.fullmatch(line)) and match.group("count") is not None
    ]
    if len(running_counts) > 1 or (running_counts and running_counts[0] != count):
        return None
    for _, line in nonblank[:-1]:
        if _CARGO_RUNNING.fullmatch(line) or _CARGO_TEST_OK.fullmatch(line):
            continue
        return None
    if sum(bool(_CARGO_TEST_OK.fullmatch(line)) for _, line in nonblank[:-1]) not in (0, count):
        return None
    return (
        f"test result: ok. {count} passed; 0 failed; 0 ignored; "
        "0 measured; 0 filtered out"
    )


def _clean_pass_summary(stdout: str) -> str | None:
    for parser in (_clean_pytest_pass, _clean_unittest_pass, _clean_cargo_pass):
        result = parser(stdout)
        if result is not None:
            return result
    return None


def canonicalize_clean_pass_summary(output: str) -> str:
    """Project only clean, recognized successful test output to a summary.

    Unknown lines, diagnostics, warnings, stderr, skipped/failed outcomes, and
    nonzero exit envelopes are returned unchanged. Plain runner stdout is
    accepted only when its final success footer and every preceding nonblank
    line match the narrow recognized boilerplate grammar below. JSON envelopes
    must contain an explicit zero exit status and no fields beyond status,
    output, and optional empty stderr.
    """
    if not isinstance(output, str):
        return output
    envelope = _envelope(output)
    if envelope is not None:
        exit_code, stdout, stderr = envelope
        if exit_code != 0 or stderr:
            return output
        summary = _clean_pass_summary(stdout)
        if summary is None:
            return output
        return f"exit_code: 0\nstdout:\n{summary}\nstderr:\n"

    if output.lstrip().startswith("{"):
        try:
            payload = json.loads(output, object_pairs_hook=_object_without_duplicates)
        except (json.JSONDecodeError, ValueError):
            return output
        if not isinstance(payload, dict):
            return output
        exit_keys = [key for key in _JSON_EXIT_KEYS if key in payload]
        output_keys = [key for key in _JSON_STDOUT_KEYS if key in payload]
        allowed = set(exit_keys + output_keys + (["stderr"] if "stderr" in payload else []))
        if (
            len(exit_keys) != 1
            or len(output_keys) != 1
            or set(payload) != allowed
            or type(payload[exit_keys[0]]) is not int
            or payload[exit_keys[0]] != 0
            or not isinstance(payload[output_keys[0]], str)
            or ("stderr" in payload and payload["stderr"] != "")
        ):
            return output
        summary = _clean_pass_summary(payload[output_keys[0]])
        if summary is None:
            return output
        payload[output_keys[0]] = summary
        try:
            return json.dumps(
                payload, sort_keys=True, separators=(",", ":"),
                ensure_ascii=False, allow_nan=False,
            )
        except (TypeError, ValueError):
            return output

    summary = _clean_pass_summary(output)
    return summary if summary is not None else output
