from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from spec_agent.core.engine import ToolCall
from spec_agent.models.local_vllm import OpenAICompatibleWorldModel


class FakeCompletions:
    def __init__(self, content: str):
        self.content = content

    async def create(self, **_request):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))]
        )


def test_openai_compatible_world_model_parses_bounded_outcome_tree():
    async def run():
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=FakeCompletions(
                    '{"outcomes":[{"output":"pass","probability":0.6},'
                    '{"output":"fail","probability":0.2}]}'
                )
            )
        )
        model = OpenAICompatibleWorldModel(client, "small")
        outcomes = await model.predict_outcomes(ToolCall("tests", {}), [], 2)
        assert [(row.output, row.probability) for row in outcomes] == [
            ("pass", 0.6), ("fail", 0.2)
        ]
        assert model.usage_records[-1]["phase"] == "prediction_tree"

    asyncio.run(run())


def test_openai_compatible_world_model_rejects_invalid_tree_payloads():
    async def run():
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=FakeCompletions('{"outcomes":[{"output":"pass"}]}')
            )
        )
        model = OpenAICompatibleWorldModel(client, "small")
        with pytest.raises(ValueError, match="invalid outcome tree"):
            await model.predict_outcomes(ToolCall("tests", {}), [], 1)

    asyncio.run(run())
