from __future__ import annotations

from spec_agent.tools.canonicalize import (
    canonicalize_cargo_test_output,
    canonicalize_unittest_output,
)


def _envelope(stdout: str, *, code: int = 0, stderr: str = "") -> str:
    return f"exit_code: {code}\nstdout:\n{stdout}\nstderr:\n{stderr}"


def test_unittest_canonicalizer_requires_success_and_only_removes_duration():
    one = _envelope("Ran 2 tests in 0.123s\n\nOK\n")
    two = _envelope("Ran 2 tests in 8.9s\n\nOK\n")
    assert canonicalize_unittest_output(one) == canonicalize_unittest_output(two)
    assert "Ran 2 tests in <duration>" in canonicalize_unittest_output(one)

    failure = _envelope("Ran 2 tests in 0.123s\n\nFAILED (failures=1)\n")
    nonzero = _envelope("Ran 2 tests in 0.123s\n\nOK\n", code=1)
    warning = _envelope("warning: noisy\nRan 2 tests in 0.123s\n\nOK\n")
    assert canonicalize_unittest_output(failure) == failure
    assert canonicalize_unittest_output(nonzero) == nonzero
    assert canonicalize_unittest_output(warning) == warning
    unknown = _envelope("Ran 2 tests; elapsed: 0.123\n\nOK\n")
    assert canonicalize_unittest_output(unknown) == unknown


def test_cargo_canonicalizer_is_pass_only_and_requires_zero_exit():
    first = _envelope(
        "running 2 tests\ntest a ... ok\ntest b ... ok\n"
        "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.12s\n"
    )
    second = _envelope(
        "running 2 tests\ntest a ... ok\ntest b ... ok\n"
        "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 9s\n"
    )
    assert canonicalize_cargo_test_output(first) == canonicalize_cargo_test_output(second)
    assert "finished in <duration>" in canonicalize_cargo_test_output(first)

    failed_stdout = "test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.2s\n"
    failed = _envelope(failed_stdout)
    nonzero = _envelope(first.split("stdout:\n", 1)[1].split("\nstderr:\n", 1)[0], code=2)
    warning = _envelope("warning: build script emitted warning\n" + first.split("stdout:\n", 1)[1].split("\nstderr:\n", 1)[0])
    unknown = _envelope("test result: ok. 2 passed; finished in 0.2s\n")
    assert canonicalize_cargo_test_output(failed) == failed
    assert canonicalize_cargo_test_output(nonzero) == nonzero
    assert canonicalize_cargo_test_output(warning) == warning
    assert canonicalize_cargo_test_output(unknown) == unknown
