from __future__ import annotations

import asyncio

from spec_agent.core.engine import SpeculativeAgentEngine
from spec_agent.core.prediction import OutcomePrediction


def test_multi_branch_speculation_commits_matching_branch_and_cancels_loser():
    async def run() -> None:
        started = {"pass": asyncio.Event(), "fail": asyncio.Event()}
        cancelled = asyncio.Event()

        async def target(history):
            if not history or history[-1].get("role") != "tool":
                return {"tool": "tests", "args": {}}
            observation = history[-1]["content"]
            started[observation].set()
            if observation == "pass":
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.set()
                    raise
            return {"content": f"continued from {observation}"}

        class WorldModel:
            async def __call__(self, _call, _history):
                return "pass"

            async def predict_outcomes(self, _call, _history, top_k):
                assert top_k == 2
                return [
                    OutcomePrediction("pass", 0.55),
                    OutcomePrediction("fail", 0.40),
                ]

        async def real_tool(_call):
            await asyncio.gather(*(event.wait() for event in started.values()))
            return "fail"

        engine = SpeculativeAgentEngine(target, WorldModel(), max_speculative_branches=2)
        history, _elapsed, verified = await engine.execute_step_speculative([], real_tool)

        assert verified is True
        assert cancelled.is_set()
        assert history[-2]["content"] == "fail"
        assert history[-1]["content"] == "continued from fail"

    asyncio.run(run())


def test_speculative_branch_width_has_hard_runtime_cap():
    import pytest
    from spec_agent.core.engine import MAX_SPECULATIVE_BRANCHES

    async def target(_history):
        return {"tool": "noop", "args": {}}

    async def world(_call, _history):
        return "out"

    with pytest.raises(ValueError, match="between 1"):
        SpeculativeAgentEngine(
            target, world, max_speculative_branches=MAX_SPECULATIVE_BRANCHES + 1
        )


def test_bayesian_outcomes_use_dirichlet_posterior_and_invalidate_file_mutations(tmp_path):
    from spec_agent.core.bayesian import BayesianOutcomeModel, WorkspaceFingerprint
    from spec_agent.core.engine import ToolCall

    source = tmp_path / "input.txt"
    source.write_text("one")
    fingerprint = WorkspaceFingerprint(tmp_path, lambda _call: ["input.txt"])
    model = BayesianOutcomeModel(fingerprint, alpha=1.0)
    call = ToolCall("inspect", {"path": "input.txt"})

    async def run():
        assert await model.predict_outcomes(call, [], top_k=2) == []
        model.observe(call, "pass")
        model.observe(call, "pass")
        model.observe(call, "fail")
        outcomes = await model.predict_outcomes(call, [], top_k=2)
        assert outcomes[0].output == "pass"
        assert outcomes[0].probability == 3 / 6
        assert outcomes[0].posterior_variance == 1 / 28
        assert outcomes[0].posterior_concentration == 6
        assert outcomes[1].output == "fail"
        assert outcomes[1].probability == 2 / 6

        source.write_text("changed")
        # A changed dependency evicts the old contextual counts and abstains.
        assert await model.predict_outcomes(call, [], top_k=2) == []

    asyncio.run(run())


def test_bayesian_predictor_learns_only_from_real_engine_observations(tmp_path):
    from spec_agent.core.bayesian import BayesianOutcomeModel
    from spec_agent.core.engine import ToolCall

    call = ToolCall("inspect", {"path": "x"})
    predictor = BayesianOutcomeModel(lambda _call: "stable-workspace")

    async def target(history):
        if history and history[-1].get("role") == "tool":
            return {"content": f"observed {history[-1]['content']}"}
        return {"tool": call.name, "args": call.arguments}

    async def tool(_call):
        return "real-output"

    async def run():
        engine = SpeculativeAgentEngine(target, predictor)
        _first, _elapsed, first_verified = await engine.execute_step_speculative([], tool)
        assert first_verified is False
        assert await predictor.predict_outcomes(call, [], top_k=1)
        _second, _elapsed, second_verified = await engine.execute_step_speculative([], tool)
        assert second_verified is True

    asyncio.run(run())


def test_workspace_fingerprint_rejects_paths_outside_root(tmp_path):
    from spec_agent.core.bayesian import WorkspaceFingerprint
    from spec_agent.core.engine import ToolCall

    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("do not read")
    fingerprint = WorkspaceFingerprint(root, lambda _call: [outside])
    assert fingerprint(ToolCall("inspect", {})) is None
