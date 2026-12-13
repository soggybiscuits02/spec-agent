"""Conservative, opt-in canonicalization for successful pytest output.

Only a recognized pytest summary's trailing duration is removed, and only on
successful runs. Failure output is returned byte-for-byte unchanged so
assertions and tracebacks remain available to a corrective continuation.
"""

from __future__ import annotations

import re

_ENVELOPE = re.compile(
    r"\Aexit_code: (-?\d+)\nstdout:\n(.*)\nstderr:\n(.*)\Z", re.DOTALL
)
_STATUS = r"(?:passed|failed|errors?|skipped|xfailed|xpassed|warnings?)"
_SUMMARY = re.compile(
    rf"^(?P<leading>\s*)(?P<counts>\d+\s+{_STATUS}(?:,\s*\d+\s+{_STATUS})*)"
    rf"(?P<duration>\s+in\s+\d+(?:\.\d+)?s)?(?P<trailing>\s*)$"
)
_COUNT = re.compile(rf"(\d+)\s+({_STATUS})")
_FAILURE_STATUSES = {"failed", "error", "errors", "xpassed"}


def _envelope(output: str) -> tuple[int, str, str] | None:
    match = _ENVELOPE.fullmatch(output)
    if match is None:
        return None
    return int(match.group(1)), match.group(2), match.group(3)


def pytest_outcome_counts(output: str) -> dict[str, int] | None:
    """Return counts from the final recognized pytest summary, if present."""
    envelope = _envelope(output)
    if envelope is None:
        return None
    _exit_code, stdout, _stderr = envelope
    for line in reversed(stdout.splitlines()):
        match = _SUMMARY.fullmatch(line)
        if match is None:
            continue
        counts: dict[str, int] = {}
        for count, status in _COUNT.findall(match.group("counts")):
            counts[status] = counts.get(status, 0) + int(count)
        return counts or None
    return None


def canonicalize_pytest_output(output: str) -> str:
    """Normalize only the duration on a successful pytest summary line.

    The subprocess envelope, all other stdout/stderr, warnings, and failure
    traces are retained. Nonzero exit codes, malformed envelopes, unrecognized
    summaries, or summaries containing failure/xpass counts are unchanged.
    """
    envelope = _envelope(output)
    if envelope is None:
        return output
    exit_code, stdout, stderr = envelope
    if exit_code != 0:
        return output

    counts = pytest_outcome_counts(output)
    if not counts or any(counts.get(status, 0) for status in _FAILURE_STATUSES):
        return output

    changed = False
    normalized_lines: list[str] = []
    for line in stdout.splitlines(keepends=True):
        ending = ""
        content = line
        if content.endswith("\r\n"):
            content, ending = content[:-2], "\r\n"
        elif content.endswith(("\n", "\r")):
            content, ending = content[:-1], content[-1]
        match = _SUMMARY.fullmatch(content)
        if match is not None and match.group("duration"):
            content = (
                match.group("leading")
                + match.group("counts")
                + match.group("trailing")
            )
            changed = True
        normalized_lines.append(content + ending)

    if not changed:
        return output
    normalized_stdout = "".join(normalized_lines)
    return f"exit_code: {exit_code}\nstdout:\n{normalized_stdout}\nstderr:\n{stderr}"
