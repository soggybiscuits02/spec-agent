from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from spec_agent.proxy import OpenAIChatCompletionsProxy
from spec_agent.proxy_buffer import BufferAborted, InFlightSSEBuffer
from spec_agent.proxy_formats import ANTHROPIC_FORMAT, OPENAI_FORMAT
from spec_agent.proxy_turn import AnthropicMessagesResponseObserver, canonical_digest


AUTH = [("Authorization", "Bearer unit-test")]
PREFIX = [
    {"role": "user", "content": "run one tool"},
    {"role": "assistant", "content": None, "tool_calls": [{
        "id": "call-one", "type": "function",
        "function": {"name": "lookup", "arguments": "{}"},
    }]},
]


def _pending(adapter, call_id: str, auth_fingerprint: str, prefix=PREFIX):
    return SimpleNamespace(
        auth_fingerprint=auth_fingerprint,
        adapter=adapter,
        tool_call_id=call_id,
        prefix_fingerprint=canonical_digest(prefix),
    )


def test_session_rewrite_lru_is_bounded_and_rewrites_only_matching_history():
    proxy = OpenAIChatCompletionsProxy(
        "http://127.0.0.1:1/v1", max_session_rewrites=1,
    )
    auth_fingerprint = proxy.coordinator._auth_fingerprint(AUTH)
    proxy.coordinator.remember_session_rewrite(
        _pending(OPENAI_FORMAT, "old-id", auth_fingerprint), "old canonical"
    )
    proxy.coordinator.remember_session_rewrite(
        _pending(OPENAI_FORMAT, "new-id", auth_fingerprint), "new canonical"
    )

    old_request = {"messages": PREFIX + [{"role": "tool", "tool_call_id": "old-id", "content": "raw"}]}
    new_request = {"messages": PREFIX + [{"role": "tool", "tool_call_id": "new-id", "content": "raw"}]}
    assert proxy.coordinator.rewrite_session_history(old_request, AUTH, OPENAI_FORMAT) == 0
    assert old_request["messages"][-1]["content"] == "raw"
    assert proxy.coordinator.rewrite_session_history(new_request, AUTH, OPENAI_FORMAT) == 1
    assert new_request["messages"][-1]["content"] == "new canonical"
    assert proxy.coordinator.summary()["session_rewrites"] == 1


def test_session_rewrite_requires_auth_prefix_protocol_and_tool_call_id():
    proxy = OpenAIChatCompletionsProxy("http://127.0.0.1:1/v1")
    auth_fingerprint = proxy.coordinator._auth_fingerprint(AUTH)
    proxy.coordinator.remember_session_rewrite(
        _pending(OPENAI_FORMAT, "call-one", auth_fingerprint), "canonical"
    )
    wrong_prefix = [{"role": "user", "content": "different"}] + PREFIX[1:]
    request = {"messages": wrong_prefix + [{
        "role": "tool", "tool_call_id": "call-one", "content": "raw",
    }]}
    assert proxy.coordinator.rewrite_session_history(request, AUTH, OPENAI_FORMAT) == 0
    request["messages"] = PREFIX + [{"role": "tool", "tool_call_id": "call-one", "content": "raw"}]
    assert proxy.coordinator.rewrite_session_history(
        request, [("Authorization", "Bearer another")], OPENAI_FORMAT
    ) == 0
    assert proxy.coordinator.rewrite_session_history(request, AUTH, ANTHROPIC_FORMAT) == 0
    assert proxy.coordinator.rewrite_session_history(request, AUTH, OPENAI_FORMAT) == 1


def test_cross_auth_pending_lane_is_never_taken_even_with_colliding_tool_call_id():
    proxy = OpenAIChatCompletionsProxy("http://127.0.0.1:1/v1")
    credential_a = [("Authorization", "Bearer client-A")]
    credential_b = [("Authorization", "Bearer client-B")]
    pending_request = {"messages": PREFIX, "stream": False}
    pending = SimpleNamespace(
        auth_fingerprint=proxy.coordinator._auth_fingerprint(credential_a),
        adapter=OPENAI_FORMAT,
        tool_call_id="call-one",
        tool_call_ids=("call-one",),
        request_body=pending_request,
    )
    proxy.coordinator._pending[1] = pending
    followup = {
        "messages": PREFIX + [{"role": "tool", "tool_call_id": "call-one", "content": "secret result"}],
        "stream": False,
    }

    assert proxy.coordinator.take_pending(followup, credential_b, OPENAI_FORMAT) is None
    assert 1 in proxy.coordinator._pending
    assert proxy.coordinator.take_pending(followup, credential_a, OPENAI_FORMAT) is pending


def test_anthropic_nonstream_observer_accepts_single_and_parallel_tool_uses():
    observer = AnthropicMessagesResponseObserver(stream_requested=False)
    response = {
        "type": "message", "role": "assistant", "model": "test",
        "content": [{"type": "tool_use", "id": "tool-1", "name": "lookup", "input": {"x": 1}}],
        "stop_reason": "tool_use", "stop_sequence": None,
    }
    observer.feed(json.dumps(response).encode())
    turn = observer.finish("application/json")
    assert turn is not None
    assert turn.tool_call_id == "tool-1"
    assert turn.call.name == "lookup"
    assert turn.call.arguments == {"x": 1}

    response["content"].append({"type": "tool_use", "id": "tool-2", "name": "other", "input": {}})
    parallel = AnthropicMessagesResponseObserver(stream_requested=False)
    parallel.feed(json.dumps(response).encode())
    batch = parallel.finish("application/json")
    assert batch is not None
    assert batch.tool_call_ids == ("tool-1", "tool-2")


def test_anthropic_observer_rejects_unknown_or_incomplete_sse_shapes():
    observer = AnthropicMessagesResponseObserver(stream_requested=True)
    observer.feed(
        b'event: message_start\ndata: {"message":{"role":"assistant"}}\n\n'
        b'event: content_block_start\ndata: {"index":0,"content_block":{"type":"server_tool_use","id":"x"}}\n\n'
        b'event: message_delta\ndata: {"delta":{"stop_reason":"tool_use"}}\n\n'
        b'event: message_stop\ndata: {}\n\n'
    )
    assert observer.finish("text/event-stream") is None


def test_proxy_protocol_allowlist_routes_only_selected_adapter():
    proxy = OpenAIChatCompletionsProxy(
        "http://127.0.0.1:1/v1", enabled_protocols={"openai"},
    )
    route = proxy._upstream_route("/v1/chat/completions")
    assert route is not None and route[0] == "/v1/chat/completions"
    assert route[1].name == "openai"
    assert proxy._upstream_route("/v1/messages") is None


def test_proxy_rejects_invalid_prefetch_ttl():
    with pytest.raises(ValueError, match="prefetch_ttl_ms"):
        OpenAIChatCompletionsProxy("http://127.0.0.1:1/v1", prefetch_ttl_ms=0)


@pytest.mark.asyncio
async def test_buffer_abort_releases_queued_memory_and_wakes_reader():
    buffer = InFlightSSEBuffer(max_buffer_bytes=16)
    await buffer.feed(b"partial")
    assert buffer.queued_bytes == 7
    await buffer.abort("test expiry")
    assert buffer.queued_bytes == 0
    with pytest.raises(BufferAborted):
        async for _chunk in buffer.iter_chunks():
            pass


def test_anthropic_adapter_builds_and_normalizes_tool_result_messages():
    base = {"messages": PREFIX[:1]}
    turn = SimpleNamespace(tool_call_id="tool-1")
    assistant = {"role": "assistant", "content": [{
        "type": "tool_use", "id": "tool-1", "name": "lookup", "input": {"x": 1},
    }]}
    candidate = ANTHROPIC_FORMAT.candidate_body(base, [*PREFIX[:1], assistant], turn, "predicted")
    assert candidate["messages"][-1] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "tool-1", "content": "predicted"}],
    }
    actual = {"messages": [*candidate["messages"][:-1], {
        "role": "user", "content": [{"type": "tool_result", "tool_use_id": "tool-1", "content": "raw"}],
    }]}
    normalized = ANTHROPIC_FORMAT.normalized_tool_result_request(actual, "tool-1", lambda _value: "predicted")
    assert normalized is not None
    assert normalized["messages"][-1]["content"][0]["content"] == "predicted"
