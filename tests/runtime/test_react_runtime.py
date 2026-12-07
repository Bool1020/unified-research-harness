from __future__ import annotations

import json

from fake_provider import FakeProvider, raw_response
from unified_harness import CompactionModelConfig, EpisodeInput, MemoryEventRecorder, RuntimeConfig, Tool, ToolRegistry, run_episode
from unified_harness.runtime.config import ContextPolicy, RetryPolicy
from unified_harness.schemas.episode import EpisodeStatus
from unified_harness.runtime.model_adapter import normalize_responses_response
from unified_harness.runtime.react_runtime import FINALIZATION_PROMPT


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
    assert revision["trigger_source"] == "api_usage_input_plus_output"
    assert revision["trigger_measured_tokens"] == (
        revision["trigger_input_tokens"] + revision["trigger_output_tokens"]
    )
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


def test_last_turn_disables_tools_and_forces_a_final_answer():
    tool_call = {
        "id": "search-1",
        "type": "function",
        "function": {"name": "echo", "arguments": '{"value":"evidence"}'},
    }
    provider = FakeProvider([
        raw_response({"role": "assistant", "content": None, "tool_calls": [tool_call]}, "tool_calls"),
        raw_response({"role": "assistant", "content": "grounded final", "tool_calls": []}),
    ])
    recorder = MemoryEventRecorder()
    registry = ToolRegistry([Tool("echo", "echo", {"type": "object"}, lambda value: value)])

    result = run_episode(EpisodeInput("forced-final", "research"), config(max_turns=2), registry, recorder, provider)

    assert result.status == EpisodeStatus.SUCCEEDED
    assert result.final_response == "grounded final"
    assert "tools" not in provider.requests[1]
    assert "tool_choice" not in provider.requests[1]
    assert "parallel_tool_calls" not in provider.requests[1]
    assert provider.requests[1]["messages"][-1] == {"role": "user", "content": FINALIZATION_PROMPT}
    assert any(event["event_type"] == "finalization_started" for event in recorder.events)
    assert not any(event["event_type"] == "budget_exhausted" for event in recorder.events)


def test_compaction_and_empty_tool_registry_omit_tool_fields():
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
    result = run_episode(
        EpisodeInput("compact-vllm", "q"),
        config(context=policy, extra_body={"tool_choice": "auto", "parallel_tool_calls": True}),
        registry,
        recorder,
        provider,
    )
    assert result.status == EpisodeStatus.SUCCEEDED
    summary_req = provider.requests[2]
    assert "tools" not in summary_req
    assert "tool_choice" not in summary_req
    assert "parallel_tool_calls" not in summary_req

    # 空 ToolRegistry 与 extra_body 中混入的工具字段也应一并省略
    no_tool_provider = FakeProvider([raw_response({"role": "assistant", "content": "plain"})])
    no_tool_result = run_episode(
        EpisodeInput("no-tools", "q"),
        config(extra_body={"tools": [], "tool_choice": "none", "parallel_tool_calls": False}),
        ToolRegistry(),
        MemoryEventRecorder(),
        no_tool_provider,
    )
    assert no_tool_result.status == EpisodeStatus.SUCCEEDED
    assert "tools" not in no_tool_provider.requests[0]
    assert "tool_choice" not in no_tool_provider.requests[0]
    assert "parallel_tool_calls" not in no_tool_provider.requests[0]


def test_provider_tool_call_during_forced_finalization_fails_explicitly():
    tool_call = {
        "id": "bad-final-call",
        "type": "function",
        "function": {"name": "echo", "arguments": '{"value":"x"}'},
    }
    provider = FakeProvider([
        raw_response({"role": "assistant", "content": None, "tool_calls": [tool_call]}, "tool_calls"),
    ])
    result = run_episode(
        EpisodeInput("bad-final", "q"),
        config(max_turns=1),
        ToolRegistry([Tool("echo", "echo", {"type": "object"}, lambda value: value)]),
        MemoryEventRecorder(),
        provider,
    )

    assert result.status == EpisodeStatus.FAILED
    assert "forced finalization" in str(result.error)


def test_decoupled_compaction_uses_independent_provider_and_model():
    def call(identifier):
        return {"id": identifier, "type": "function", "function": {"name": "echo", "arguments": '{"value":"x"}'}}

    eval_provider = FakeProvider([
        raw_response({"role": "assistant", "content": None, "tool_calls": [call("a")]}, "tool_calls"),
        raw_response({"role": "assistant", "content": None, "tool_calls": [call("b")]}, "tool_calls"),
        raw_response({"role": "assistant", "content": "done", "tool_calls": []}),
    ])
    compaction_provider = FakeProvider([
        raw_response({"role": "assistant", "content": "compact summary", "tool_calls": []}),
    ])
    policy = ContextPolicy(
        max_input_tokens=100,
        compact_trigger_tokens=1,
        recent_messages=1,
        summary_max_tokens=20,
        compaction_model=CompactionModelConfig(
            model="dedicated-summarizer",
            endpoint="https://summarizer.test/v1",
            extra_body={"enable_thinking": False},
        ),
    )
    registry = ToolRegistry([Tool("echo", "echo", {"type": "object"}, lambda value: value)])
    recorder = MemoryEventRecorder()
    result = run_episode(
        EpisodeInput("decoupled-compact", "q"),
        config(context=policy),
        registry,
        recorder,
        eval_provider,
        compaction_provider=compaction_provider,
    )

    assert result.status == EpisodeStatus.SUCCEEDED
    assert len(eval_provider.requests) == 3
    assert len(compaction_provider.requests) == 1
    assert compaction_provider.requests[0]["model"] == "dedicated-summarizer"
    assert compaction_provider.requests[0]["enable_thinking"] is False
    revision = next(e for e in recorder.events if e["event_type"] == "context_revision" and e["status"] == "ok")
    assert revision["compaction_model"] == "dedicated-summarizer"


def test_time_budget_reserve_triggers_forced_finalization_before_hard_kill(monkeypatch):
    # 模拟时间流逝：第 1 轮正常，第 2 轮进入末尾 120s 预留窗口，应自动切入强制收尾而非直接超时失败
    clock = iter([1000.0, 1005.0, 1006.0, 1007.0, 1008.0, 2700.0, 2700.0, 2701.0])
    last_time = [1000.0]

    def fake_monotonic():
        try:
            last_time[0] = next(clock)
        except StopIteration:
            pass
        return last_time[0]

    monkeypatch.setattr("unified_harness.runtime.react_runtime.time.monotonic", fake_monotonic)
    tool_call = {
        "id": "t1",
        "type": "function",
        "function": {"name": "echo", "arguments": '{"value":"evidence"}'},
    }
    provider = FakeProvider([
        raw_response({"role": "assistant", "content": None, "tool_calls": [tool_call]}, "tool_calls"),
        raw_response({"role": "assistant", "content": "timely final answer", "tool_calls": []}),
    ])
    recorder = MemoryEventRecorder()
    registry = ToolRegistry([Tool("echo", "echo", {"type": "object"}, lambda value: value)])
    cfg = config(max_turns=10, time_budget_seconds=1800.0, finalization_reserve_seconds=120.0)

    result = run_episode(EpisodeInput("time-finalize", "q"), cfg, registry, recorder, provider)

    assert result.status == EpisodeStatus.SUCCEEDED
    assert result.final_response == "timely final answer"
    final_event = next(e for e in recorder.events if e["event_type"] == "finalization_started")
    assert final_event["reason"] == "time_budget"
    assert final_event["remaining_time_seconds"] <= 120.0
    assert not any(e["event_type"] == "budget_exhausted" for e in recorder.events)
