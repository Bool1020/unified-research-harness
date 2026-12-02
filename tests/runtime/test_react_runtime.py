from __future__ import annotations

import json

from fake_provider import FakeProvider, raw_response
from unified_harness import EpisodeInput, MemoryEventRecorder, RuntimeConfig, Tool, ToolRegistry, run_episode
from unified_harness.runtime.config import ContextPolicy, RetryPolicy
from unified_harness.schemas.episode import EpisodeStatus
from unified_harness.runtime.model_adapter import normalize_responses_response


def config(**kwargs):
    return RuntimeConfig(model="fake", retry=RetryPolicy(max_attempts=1, initial_backoff_seconds=0), **kwargs)


def test_final_answer_preserves_exact_request_and_reasoning():
    provider = FakeProvider([raw_response(
        {"role": "assistant", "content": "done", "reasoning_content": "think"}, reasoning_tokens=4
    )])
    recorder = MemoryEventRecorder()
    result = run_episode(EpisodeInput("one", "question"), config(), ToolRegistry(), recorder, provider)

    assert result.status == EpisodeStatus.SUCCEEDED
    call = next(e for e in recorder.events if e["event_type"] == "llm_call")
    assert call["request"] == provider.requests[0]
    assert call["response"]["reasoning_content"] == "think"
    assert call["reasoning_tokens"] == 4
    assert call["usage"]["reasoning_tokens"] == 4
    assert result.usage["reasoning_tokens"] == 4
    assert call["runtime_config_hash"] == result.runtime_config_hash


def test_parallel_structured_calls_are_paired_and_replayed():
    calls = [
        {"id": "a", "type": "function", "function": {"name": "echo", "arguments": '{"value":"x"}'}},
        {"id": "b", "type": "function", "function": {"name": "echo", "arguments": '{"value":"y"}'}},
    ]
    provider = FakeProvider([
        raw_response({"role": "assistant", "content": None, "reasoning_content": "need tools", "tool_calls": calls}, "tool_calls"),
        raw_response({"role": "assistant", "content": "xy", "tool_calls": []}),
    ])
    registry = ToolRegistry([Tool("echo", "echo", {"type": "object"}, lambda value: {"echo": value})])
    recorder = MemoryEventRecorder()
    result = run_episode(EpisodeInput("two", "combine"), config(), registry, recorder, provider)

    assert result.status == EpisodeStatus.SUCCEEDED
    tool_messages = [m for m in provider.requests[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["a", "b"]
    assert [json.loads(m["content"])["echo"] for m in tool_messages] == ["x", "y"]
    finished = [e for e in recorder.events if e["event_type"] == "tool_finished"]
    assert [e["message"] for e in finished] == tool_messages


def test_text_tool_fallback_is_rejected_not_parsed():
    provider = FakeProvider([raw_response({"role": "assistant", "content": '<tool_call>{"name":"x"}</tool_call>'})])
    recorder = MemoryEventRecorder()
    result = run_episode(EpisodeInput("fallback", "q"), config(), ToolRegistry(), recorder, provider)
    assert result.status == EpisodeStatus.REJECTED
    assert any(e["event_type"] == "native_fc_rejected" for e in recorder.events)
    assert not any(e["event_type"] == "tool_started" for e in recorder.events)


def test_duplicate_tool_ids_fail_explicitly():
    call = {"id": "dup", "type": "function", "function": {"name": "echo", "arguments": "{}"}}
    provider = FakeProvider([raw_response({"role": "assistant", "content": None, "tool_calls": [call, call]}, "tool_calls")])
    recorder = MemoryEventRecorder()
    result = run_episode(EpisodeInput("dup", "q"), config(), ToolRegistry(), recorder, provider)
    assert result.status == EpisodeStatus.FAILED
    assert "duplicate tool_call_id" in result.error


def test_compaction_records_real_summary_boundary():
    def call(identifier):
        return {"id": identifier, "type": "function", "function": {"name": "echo", "arguments": '{"value":"x"}'}}
    provider = FakeProvider([
        raw_response({"role": "assistant", "content": None, "tool_calls": [call("a")]}, "tool_calls"),
        raw_response({"role": "assistant", "content": None, "tool_calls": [call("b")]}, "tool_calls"),
        raw_response({"role": "assistant", "content": "memory", "tool_calls": []}),
        raw_response({"role": "assistant", "content": "done", "tool_calls": []}),
    ])
    policy = ContextPolicy(max_input_tokens=100, compact_trigger_tokens=1, recent_messages=1, summary_max_tokens=20)
    registry = ToolRegistry([Tool("echo", "echo", {"type": "object"}, lambda value: value)])
    recorder = MemoryEventRecorder()
    result = run_episode(EpisodeInput("compact", "q"), config(context=policy), registry, recorder, provider)
    assert result.status == EpisodeStatus.SUCCEEDED
    revision = next(e for e in recorder.events if e["event_type"] == "context_revision" and e["status"] == "ok")
    assert revision["summary_request"] == provider.requests[2]
    assert revision["pre_messages"] != revision["post_messages"]
    assert result.context_revision == 1


def test_provider_wire_request_is_recorded_separately():
    class ResponsesFake:
        def complete(self, request_payload, *, timeout=None):
            response = normalize_responses_response({
                "id": "resp_1",
                "status": "completed",
                "output": [{"type": "message", "role": "assistant", "content": [
                    {"type": "output_text", "text": "done"}
                ]}],
                "usage": {"input_tokens": 3, "output_tokens": 5, "total_tokens": 8,
                          "output_tokens_details": {"reasoning_tokens": 2}},
            })
            response.request_payload = {"model": "fake", "input": [{"role": "user", "content": "question"}]}
            return response

    recorder = MemoryEventRecorder()
    result = run_episode(EpisodeInput("wire", "question"), config(api_protocol="responses"),
                         ToolRegistry(), recorder, ResponsesFake())
    call = next(e for e in recorder.events if e["event_type"] == "llm_call")
    assert call["request"]["messages"][1]["content"] == "question"
    assert call["provider_request"]["input"][0]["content"] == "question"
    assert call["reasoning_tokens"] == 2
    assert result.usage["reasoning_tokens"] == 2
