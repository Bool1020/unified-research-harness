from __future__ import annotations

import json

import pytest

from fake_provider import FakeProvider, raw_response
from unified_harness import (
    CompactionModelConfig, EpisodeInput, JsonlEventRecorder, MemoryEventRecorder,
    RuntimeConfig, Tool, ToolRegistry, load_trajectories, run_episode,
)
from unified_harness.benchmarks.base import BenchmarkRecord, evaluate
from unified_harness.benchmarks.llm_judge import load_saved_response_records
from unified_harness.exporters import export_step_samples, validate_episode
from unified_harness.production import BatchRunner, Manifest
from unified_harness.runtime.config import ContextPolicy, RetryPolicy
from unified_harness.schemas.episode import EpisodeStatus
from unified_harness.runtime.model_adapter import ProviderError, normalize_responses_response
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
    traj = recorder.events[0]
    step = traj["steps"][0]
    seg_msgs = traj["segments"][0]["messages"]
    assert seg_msgs[: step["input_msg_end"]] == provider.requests[0]["messages"]
    assert seg_msgs[step["response_msg_idx"]]["reasoning_content"] == "think"
    assert step["reasoning_tokens"] == 4
    assert step["usage"]["reasoning_tokens"] == 4
    assert result.usage["reasoning_tokens"] == 4
    assert traj["runtime_config_hash"] == result.runtime_config_hash
    assert "request" not in step and "provider_request" not in step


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
    persisted_tools = [m for m in recorder.events[0]["segments"][0]["messages"] if m["role"] == "tool"]
    assert persisted_tools == tool_messages


def test_tool_call_budget_can_be_disabled_at_runtime():
    calls = [
        {
            "id": f"call-{index}",
            "type": "function",
            "function": {"name": "echo", "arguments": json.dumps({"value": index})},
        }
        for index in range(65)
    ]
    provider = FakeProvider([
        raw_response({"role": "assistant", "content": None, "tool_calls": calls}, "tool_calls"),
        raw_response({"role": "assistant", "content": "done", "tool_calls": []}),
    ])
    registry = ToolRegistry([Tool("echo", "echo", {"type": "object"}, lambda value: value)])
    recorder = MemoryEventRecorder()

    result = run_episode(
        EpisodeInput("unlimited-tools", "q"),
        config(max_turns=3, max_tool_calls=None),
        registry,
        recorder,
        provider,
    )

    assert result.status == EpisodeStatus.SUCCEEDED
    assert result.tool_calls == 65
    assert sum(m["role"] == "tool" for m in recorder.events[0]["segments"][0]["messages"]) == 65
    assert not any(
        event["event_type"] == "budget_exhausted" and event.get("budget") == "tool_calls"
        for event in recorder.events[0]["other_events"]
    )


def test_text_tool_fallback_is_rejected_not_parsed():
    provider = FakeProvider([raw_response({"role": "assistant", "content": '<tool_call>{"name":"x"}</tool_call>'})])
    recorder = MemoryEventRecorder()
    result = run_episode(EpisodeInput("fallback", "q"), config(), ToolRegistry(), recorder, provider)
    assert result.status == EpisodeStatus.REJECTED
    traj = recorder.events[0]
    assert any(e["event_type"] == "native_fc_rejected" for e in traj["other_events"])
    assert not any(m["role"] == "tool" for m in traj["segments"][0]["messages"])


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
    traj = recorder.events[0]
    assert len(traj["segments"]) == 2
    revision = traj["segments"][1]["compaction"]
    assert revision["status"] == "ok"
    assert traj["segments"][0]["messages"] != traj["segments"][1]["messages"][: revision["post_msg_end"]]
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
            response.request_payload = {
                "model": "fake",
                "reasoning": {"effort": "high"},
                "input": [{"role": "user", "content": "question"}],
            }
            return response

    recorder = MemoryEventRecorder()
    result = run_episode(EpisodeInput("wire", "question"), config(api_protocol="responses"),
                         ToolRegistry(), recorder, ResponsesFake())
    traj = recorder.events[0]
    step = traj["steps"][0]
    # 精简轨迹去重：不再重复落盘 request / provider_request / canonical_messages，仅保留 reasoning 等差异参数
    assert "request" not in step and "provider_request" not in step and "canonical_messages" not in step
    assert traj["segments"][0]["messages"][1]["content"] == "question"
    assert step["request_params"]["reasoning"] == {"effort": "high"}
    assert step["reasoning_tokens"] == 2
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
    assert any(event["event_type"] == "finalization_started" for event in recorder.events[0]["other_events"])
    assert not any(event["event_type"] == "budget_exhausted" for event in recorder.events[0]["other_events"])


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
    revision = recorder.events[0]["segments"][1]["compaction"]
    assert revision["status"] == "ok"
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
    final_event = next(e for e in recorder.events[0]["other_events"] if e["event_type"] == "finalization_started")
    assert final_event["reason"] == "time_budget"
    assert final_event["remaining_time_seconds"] <= 120.0
    assert not any(e["event_type"] == "budget_exhausted" for e in recorder.events[0]["other_events"])


def test_jsonl_recorder_persists_single_compact_line_and_deduplicates_rerun(tmp_path):
    # 同一 episode 失败后重跑成功时，JSONL 原地去重仅保留 1 条最终轨迹
    path = tmp_path / "trajectories.jsonl"
    recorder = JsonlEventRecorder(path, fsync=False)
    ep = EpisodeInput("ep-1", "question")
    run_episode(ep, config(), ToolRegistry(), recorder, FakeProvider([ProviderError("boom", retryable=False)]))
    assert len(path.read_text(encoding="utf-8").strip().split("\n")) == 1
    assert load_trajectories(path)[0]["status"] == "failed"

    run_episode(ep, config(), ToolRegistry(), recorder, FakeProvider([raw_response({"role": "assistant", "content": "ok"})]))
    lines = path.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1
    saved = json.loads(lines[0])
    assert saved["schema_version"] == "compact-trajectory-v1"
    assert saved["status"] == "succeeded"


def test_resume_from_compact_trajectory_across_compaction_produces_full_valid_trajectory():
    # 跨上下文压缩摘要的半程失败轨迹续跑后，产出从头到尾闭合的单一精简轨迹
    def call(cid):
        return {"id": cid, "type": "function", "function": {"name": "echo", "arguments": '{"value":"x"}'}}

    policy = ContextPolicy(max_input_tokens=100, compact_trigger_tokens=1, recent_messages=1, summary_max_tokens=20)
    registry = ToolRegistry([Tool("echo", "echo", {"type": "object"}, lambda value: value)])
    recorder = MemoryEventRecorder()
    ep = EpisodeInput("resume-compact", "q")

    first = run_episode(
        ep, config(context=policy), registry, recorder,
        FakeProvider([
            raw_response({"role": "assistant", "content": None, "tool_calls": [call("a")]}, "tool_calls"),
            raw_response({"role": "assistant", "content": None, "tool_calls": [call("b")]}, "tool_calls"),
            raw_response({"role": "assistant", "content": "summary memory", "tool_calls": []}),
            ProviderError("network drop", retryable=False),
        ]),
    )
    assert first.status == EpisodeStatus.FAILED

    resumed = run_episode(
        ep, config(context=policy), registry, recorder,
        FakeProvider([raw_response({"role": "assistant", "content": "final after resume", "tool_calls": []})]),
        resume_state=recorder.events[0],
    )
    assert resumed.status == EpisodeStatus.SUCCEEDED
    assert resumed.turns == 3 and resumed.tool_calls == 2 and resumed.context_revision == 1
    traj = recorder.events[0]
    assert traj["resumed"]["resumed_turns"] == 2
    assert len(traj["segments"]) == 2
    assert validate_episode(traj).valid_for_step
    steps, rejected = export_step_samples(traj)
    assert rejected is None and len(steps) == 4
    assert [s["call_kind"] for s in steps] == ["agent", "agent", "compaction", "agent"]
    assert steps[2]["assistant"]["content"] == "summary memory"
    assert resumed.usage["total_tokens"] == first.usage["total_tokens"] + 15


def test_evaluate_and_batch_runner_resume_and_offline_judge_from_compact_trajectories(tmp_path):
    # 验证 evaluate(--resume)、BatchRunner 重试续跑与离线重评直接读取精简轨迹
    call1 = {"id": "t1", "type": "function", "function": {"name": "echo", "arguments": '{"value":"v1"}'}}
    registry = ToolRegistry([Tool("echo", "echo", {"type": "object"}, lambda value: value)])
    traj_path = tmp_path / "eval_trajectories.jsonl"
    rec = JsonlEventRecorder(traj_path, fsync=False)
    ep1, ep2 = EpisodeInput("e1", "q1"), EpisodeInput("e2", "q2")
    run_episode(ep1, config(), registry, rec, FakeProvider([raw_response({"role": "assistant", "content": "a1"})]))
    run_episode(
        ep2, config(), registry, rec,
        FakeProvider([
            raw_response({"role": "assistant", "content": None, "tool_calls": [call1]}, "tool_calls"),
            ProviderError("drop", retryable=False),
        ]),
    )

    class DummyAdapter:
        name = "dummy"
        def load(self, p): return []
        def judge(self, res, ref): return {"score": float(res.final_response == ref), "matched": res.final_response == ref}

    resume_provider = FakeProvider([raw_response({"role": "assistant", "content": "a2"})])
    report = evaluate(
        DummyAdapter(), [BenchmarkRecord(ep1, "a1"), BenchmarkRecord(ep2, "a2")],
        config=config(), tools=registry, recorder=rec, provider=resume_provider, resume=True,
    )
    assert report.score == 1.0 and len(resume_provider.requests) == 1
    assert any(m.get("role") == "tool" and m.get("tool_call_id") == "t1" for m in resume_provider.requests[0]["messages"])

    saved = load_saved_response_records([traj_path])
    assert {r["episode_id"]: r["answer"] for r in saved} == {"e1": "a1", "e2": "a2"}

    batch_rec = JsonlEventRecorder(tmp_path / "batch.jsonl", fsync=False)
    batch_provider = FakeProvider([
        raw_response({"role": "assistant", "content": None, "tool_calls": [call1]}, "tool_calls"),
        ProviderError("drop", retryable=False),
        raw_response({"role": "assistant", "content": "batch-ok"}),
    ])
    counts = BatchRunner(
        config=config(), tools_factory=lambda: registry, provider_factory=lambda: batch_provider,
        recorder=batch_rec, manifest=Manifest(tmp_path / "m.sqlite"), workers=1, max_attempts=2,
    ).run([EpisodeInput("b1", "qb")])
    assert counts.get("succeeded") == 1
    saved_batch = list(batch_rec.trajectories().values())[0]
    assert saved_batch["terminal"]["turns"] == 2
    assert saved_batch["resumed"]["resumed_turns"] == 1


def test_unlimited_defaults_pass_none_model_timeout_and_keep_tool_timeout(monkeypatch):
    # 默认 max_tool_calls/time_budget_seconds/model_timeout_seconds 均为 None，工具仍受 120s 超时约束
    clock = iter([1000.0, 50000.0, 90000.0, 120000.0])
    last_time = [1000.0]

    def fake_monotonic():
        try:
            last_time[0] = next(clock)
        except StopIteration:
            pass
        return last_time[0]

    monkeypatch.setattr("unified_harness.runtime.react_runtime.time.monotonic", fake_monotonic)
    observed_tool_timeouts = []

    def echo(value: str, _timeout: float | None = None):
        observed_tool_timeouts.append(_timeout)
        return {"echo": value}

    calls = [
        {"id": f"c{i}", "type": "function", "function": {"name": "echo", "arguments": json.dumps({"value": str(i)})}}
        for i in range(4)
    ]
    provider = FakeProvider([
        raw_response({"role": "assistant", "content": None, "tool_calls": [calls[0], calls[1]]}, "tool_calls"),
        raw_response({"role": "assistant", "content": None, "tool_calls": [calls[2], calls[3]]}, "tool_calls"),
        raw_response({"role": "assistant", "content": "done", "tool_calls": []}),
    ])
    registry = ToolRegistry([Tool("echo", "echo", {"type": "object"}, echo)])
    recorder = MemoryEventRecorder()
    result = run_episode(EpisodeInput("unlimited-defaults", "q"), config(), registry, recorder, provider)

    assert result.status == EpisodeStatus.SUCCEEDED
    assert result.final_response == "done"
    assert result.tool_calls == 4
    assert provider.timeouts == [None, None, None]
    assert observed_tool_timeouts == [120.0, 120.0, 120.0, 120.0]
    assert not any(e["event_type"] == "finalization_started" for e in recorder.events[0]["other_events"])


def test_saved_context_artifact_from_compact_forced_answer():
    from unified_harness.guidance.saved_context import build_saved_context_artifact

    rec = MemoryEventRecorder()
    registry = ToolRegistry([Tool("echo", "echo", {"type": "object"}, lambda: "evidence")])
    call = {"id": "one", "type": "function", "function": {"name": "echo", "arguments": "{}"}}
    result = run_episode(EpisodeInput("a", "question"), config(max_turns=2), registry, rec, FakeProvider([
        raw_response({"role": "assistant", "tool_calls": [call]}, "tool_calls"),
        raw_response({"role": "assistant", "content": "forced answer"}, output_tokens=50),
    ]))
    assert result.status == EpisodeStatus.SUCCEEDED
    artifact = build_saved_context_artifact(rec.events)
    assert artifact["copied_turns"] == artifact["copied_tool_calls"] == 1
    assert artifact["copied_usage"]["total_tokens"] == 15
    assert artifact["copied_last_output_tokens"] == 5
    assert [m["role"] for m in artifact["resume_messages"]] == ["assistant", "tool"]


def test_legacy_log_cannot_be_overwritten(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text('{"episode_id":"a","event_type":"episode_started"}\n')
    original = path.read_bytes()
    with pytest.raises(ValueError, match="read-only"):
        JsonlEventRecorder(path)
    assert path.read_bytes() == original


def test_resume_rejects_reused_id_with_changed_query():
    rec = MemoryEventRecorder()
    run_episode(EpisodeInput("same", "old"), config(), ToolRegistry(), rec,
                FakeProvider([raw_response({"role": "assistant", "content": "old answer"})]))
    with pytest.raises(ValueError, match="query mismatch"):
        evaluate(None, [BenchmarkRecord(EpisodeInput("same", "new"), "ref")],
                 config=config(), tools=ToolRegistry(), recorder=rec, provider=FakeProvider([]), resume=True)
