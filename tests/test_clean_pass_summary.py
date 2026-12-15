from __future__ import annotations

import json

import pytest

from spec_agent.tools.canonicalize import canonicalize_clean_pass_summary


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (".....                                                                    [100%]\n5 passed in 0.03s\n", "5 passed"),
        (
            "============================= test session starts ==============================\n"
            "platform linux -- Python 3.12.1, pytest-8.0.0\n"
            "rootdir: /work/repo\ncollected 2 items\n\n"
            "tests/test_x.py ..                                                        [100%]\n"
            "============================== 2 passed in 0.01s ===============================\n",
            "============================= test session starts ==============================\n"
            "platform linux -- Python 3.12.1, pytest-8.0.0\n"
            "rootdir: /work/repo\ncollected 2 items\n\n"
            "tests/test_x.py ..                                                        [100%]\n"
            "============================== 2 passed in 0.01s ===============================\n",
        ),
        (
            ".....\n----------------------------------------------------------------------\n"
            "Ran 5 tests in 0.001s\n\nOK\n",
            "Ran 5 tests\n\nOK",
        ),
        (
            "running 2 tests\ntest a ... ok\ntest b ... ok\n"
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; "
            "0 filtered out; finished in 0.01s\n",
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out",
        ),
        (
            "exit_code: 0\nstdout:\n..... [100%]\n5 passed in 0.03s\nstderr:\n",
            "exit_code: 0\nstdout:\n5 passed\nstderr:\n",
        ),
    ],
)
def test_clean_pass_summary_projects_recognized_runner_boilerplate(raw, expected):
    assert canonicalize_clean_pass_summary(raw) == expected


def test_clean_pass_summary_supports_strict_json_envelope():
    raw = json.dumps({
        "exit_code": 0,
        "output": "..... [100%]\n5 passed in 0.03s\n",
    })
    projected = canonicalize_clean_pass_summary(raw)
    assert json.loads(projected) == {"exit_code": 0, "output": "5 passed"}


@pytest.mark.parametrize(
    "raw",
    [
        "..... [100%]\n5 passed in 0.03s\n\n=== warnings summary ===\nwarning: deprecated",
        "..... [100%]\n5 passed in 0.03s\nCAPTURED STDOUT: unexpected print",
        "..... [100%]\n5 passed in 0.03s\nplugin diagnostic: changed environment",
        "....s [100%]\n4 passed, 1 skipped in 0.03s\n",
        "F.... [100%]\n1 failed, 4 passed in 0.03s\n",
        "exit_code: 0\nstdout:\n..... [100%]\n5 passed in 0.03s\nstderr:\nwarning: diagnostic",
        "exit_code: 1\nstdout:\n..... [100%]\n5 passed in 0.03s\nstderr:\n",
        json.dumps({"exit_code": 0, "output": "..... [100%]\n5 passed in 0.03s", "elapsed": 0.03}),
    ],
)
def test_nonclean_or_ambiguous_output_is_returned_unchanged(raw):
    assert canonicalize_clean_pass_summary(raw) == raw
