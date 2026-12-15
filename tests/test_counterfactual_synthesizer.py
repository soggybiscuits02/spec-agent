from __future__ import annotations

import json
import pytest
import pytest

from spec_agent.core.synthesizer import (
    CounterfactualStateSynthesizer,
    parse_failing_test_summary,
    parse_passing_test_summary,
)
from spec_agent.tools.canonicalize import canonicalize_clean_pass_summary


@pytest.mark.parametrize(
    ("output", "framework", "total", "failure_summary", "pass_summary"),
    [
        (
            "FAILED tests/test_auth.py::test_token - AssertionError\n"
            "1 failed, 4 passed in 0.31s\n",
            "pytest", 5, "1 failed, 4 passed", "5 passed",
        ),
        (
            "Ran 5 tests in 0.31s\n\nFAILED (failures=1)\n",
            "unittest", 5, "Ran 5 tests; FAILED (failures=1)", "Ran 5 tests\n\nOK",
        ),
        (
            "test result: FAILED. 4 passed; 1 failed; 0 ignored; 0 measured; "
            "0 filtered out; finished in 0.31s\n",
            "cargo", 5,
            "test result: FAILED. 4 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out",
            "test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out",
        ),
    ],
)
def test_synthesizes_only_narrow_counterfactual_summary_forms(
    output, framework, total, failure_summary, pass_summary
):
    parsed = parse_failing_test_summary(output)
    assert parsed is not None
    assert parsed[0] == framework
    assert parsed[1] == total
    assert parsed[4] == failure_summary
    assert canonicalize_clean_pass_summary(parsed[5]) == pass_summary

    model = CounterfactualStateSynthesizer()
    assert model.predict("repo/test-suite", "D1") == ()
    assert model.observe("repo/test-suite", output, "D1")
    assert model.predict("repo/test-suite", "D1") == ()
    candidates = model.predict("repo/test-suite", "D2")
    assert len(candidates) == 1
    assert candidates[0].total == total
    assert canonicalize_clean_pass_summary(candidates[0].predicted_pass_summary) == pass_summary
    assert candidates[0].previous_failure_summary == failure_summary
    assert candidates[0].representation == "summary_only"


@pytest.mark.parametrize(
    "output",
    [
        "2 failed, 18 passed, 1 skipped in 0.27s",  # inventory is not conserved
        "1 failed, 4 passed, 1 xfailed in 0.10s",
        "2 errors, 3 passed in 0.10s",
        "test result: FAILED. 4 passed; 1 failed; 1 ignored; 0 measured; "
        "0 filtered out; finished in 0.31s",
        "Ran 5 tests in 0.31s\n\nFAILED (failures=1, errors=1)",
        "not a recognized runner footer",
    ],
)
def test_abstains_on_ambiguous_or_unsupported_summaries(output):
    assert parse_failing_test_summary(output) is None


def test_passing_summary_comparison_ignores_only_runtime():
    assert parse_passing_test_summary(".....\n5 passed in 0.31s\n", "pytest") == "5 passed"
    assert parse_passing_test_summary(
        "test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; "
        "0 filtered out; finished in 0.31s",
        "cargo",
    ) is not None


def test_prior_failure_is_cold_digest_only_and_cleared_after_new_observation():
    model = CounterfactualStateSynthesizer(max_suites=1)
    failure = "1 failed, 4 passed in 0.01s"
    assert model.observe("suite-a", failure, "D1")
    assert model.observe("suite-b", failure, "D1")
    assert model.predict("suite-a", "D2") == ()
    assert model.predict("suite-b", "D1") == ()
    assert model.predict("suite-b", "D2")
    # A successful or unrecognized run prevents stale D1 failure reuse.
    assert not model.observe("suite-b", "5 passed in 0.01s", "D2")
    assert model.predict("suite-b", "D3") == ()
    model.clear("suite-b")
    assert model.predict("suite-b", "D2") == ()
    with pytest.raises(ValueError, match="suite_key"):
        model.observe("", failure, "D1")


def test_engine_uses_opt_in_counterfactual_only_on_clean_pass_and_falls_back_on_warning():
    import asyncio

    from spec_agent.core.engine import SpeculativeAgentEngine

    async def run(actual_after_edit: str):
        digest = {"value": "D1"}
        seen_tool_outputs = []

        async def target(history):
            if history and history[-1]["role"] == "tool":
                seen_tool_outputs.append(history[-1]["content"])
                return {"content": "completed"}
            return {"tool": "pytest", "args": {"args": ["-q"]}}

        class ColdModel:
            async def __call__(self, _call, _history):
                raise LookupError("cold workspace")

            async def predict_outcomes(self, _call, _history, _top_k):
                return []

            def observe(self, _call, _output):
                pass

        engine = SpeculativeAgentEngine(
            target,
            ColdModel(),
            clean_pass_summary=True,
            enable_counterfactual_synthesis=True,
            counterfactual_transition_confidence=0.8,
            max_speculative_branches=2,
            workspace_digest_provider=lambda _call: digest["value"],
        )
        async def failing_tool(_call):
            return "FAILED tests/test_x.py::test_x - AssertionError\n1 failed, 4 passed in 0.01s\n"

        initial = [{"role": "user", "content": "verify"}]
        await engine.execute_step_sequential(initial, failing_tool)
        digest["value"] = "D2"

        async def edited_tool(_call):
            return actual_after_edit

        result, _, verified = await engine.execute_step_speculative(initial, edited_tool)
        return result, verified, seen_tool_outputs

    clean, clean_verified, clean_contexts = asyncio.run(
        run(".....                                                                    [100%]\n5 passed in 0.03s\n")
    )
    assert clean_verified is True
    assert clean[-2]["content"] == "5 passed"
    assert "5 passed" in clean_contexts

    warning = (
        "..... [100%]\n5 passed in 0.03s\n\n"
        "=============================== warnings summary ===============================\n"
        "warning: plugin diagnostic\n"
    )
    fallback, warning_verified, warning_contexts = asyncio.run(run(warning))
    assert warning_verified is False
    assert fallback[-2]["content"] == warning
    assert warning in warning_contexts


def test_synthesized_candidates_preserve_supported_envelope_shapes():
    model = CounterfactualStateSynthesizer()
    text_envelope = (
        "exit_code: 1\nstdout:\n1 failed, 4 passed in 0.1s\nstderr:\n"
    )
    assert model.observe("text-suite", text_envelope, "D1")
    text_candidate = model.predict("text-suite", "D2")[0]
    assert text_candidate.predicted_pass_summary == (
        "exit_code: 0\nstdout:\n5 passed\nstderr:\n"
    )
    assert canonicalize_clean_pass_summary(text_candidate.predicted_pass_summary) == (
        "exit_code: 0\nstdout:\n5 passed\nstderr:\n"
    )

    json_envelope = '{"exit_code":1,"output":"1 failed, 4 passed in 0.1s"}'
    assert model.observe("json-suite", json_envelope, "D1")
    json_candidate = model.predict("json-suite", "D2")[0]
    assert json.loads(json_candidate.predicted_pass_summary) == {
        "exit_code": 0, "output": "5 passed"
    }
    assert canonicalize_clean_pass_summary(json_candidate.predicted_pass_summary) == (
        json_candidate.predicted_pass_summary
    )


def test_controller_emits_pass_first_and_caps_counterfactual_branch_count():
    from spec_agent.core.controller import TurnSpeculationController

    model = CounterfactualStateSynthesizer()
    assert model.observe("suite", "1 failed, 4 passed in 0.1s", "D1")
    candidate = model.predict("suite", "D2")
    one = TurnSpeculationController.counterfactual_predictions(
        candidate, transition_confidence=0.8, max_branches=1
    )
    two = TurnSpeculationController.counterfactual_predictions(
        candidate, transition_confidence=0.8, max_branches=2
    )
    assert [item.output for item in one] == ["5 passed"]
    assert [item.output for item in two] == ["5 passed", "1 failed, 4 passed in 0.1s"]
    assert [item.probability for item in two] == pytest.approx([0.8, 0.2])
