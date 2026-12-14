from __future__ import annotations

from fake_provider import FakeProvider, raw_response
from unified_harness import EpisodeInput, MemoryEventRecorder, RuntimeConfig, Tool, ToolRegistry, run_episode
from unified_harness.exporters import export_episode_samples, export_step_samples, validate_episode
from unified_harness.runtime.config import RetryPolicy


def trajectory():
    call = {"id": "c1", "type": "function", "function": {"name": "echo", "arguments": '{"value":1}'}}
    provider = FakeProvider([
        raw_response({"role": "assistant", "content": None, "reasoning_content": "r1", "tool_calls": [call]}, "tool_calls"),
        raw_response({"role": "assistant", "content": "one", "reasoning_content": "r2", "tool_calls": []}),
    ])
    config = RuntimeConfig(model="fake", retry=RetryPolicy(max_attempts=1))
    recorder = MemoryEventRecorder()
    run_episode(EpisodeInput("export", "q"), config,
                ToolRegistry([Tool("echo", "echo", {"type": "object"}, lambda value: value)]),
                recorder, provider)
    return recorder.events


def test_step_and_episode_export_keep_structured_labels():
    events = trajectory()
    steps, rejected = export_step_samples(events)
    episodes, episode_rejected = export_episode_samples(events)
    assert rejected is None and episode_rejected is None
    assert len(steps) == 2 and len(episodes) == 1
    assert steps[0]["assistant"]["reasoning_content"] == "r1"
    assert steps[0]["assistant"]["tool_calls"][0]["id"] == "c1"
    assert [m["role"] for m in episodes[0]["messages"]] == ["system", "user", "assistant", "tool", "assistant"]


def test_corrupt_tool_pair_is_rejected():
    traj = trajectory()[0]
    traj["segments"][0]["messages"] = [m for m in traj["segments"][0]["messages"] if m["role"] != "tool"]
    traj["terminal"]["result_msg_end"] = len(traj["segments"][0]["messages"])
    validation = validate_episode(traj)
    assert not validation.valid_for_step
    assert "TOOL_PAIRING" in validation.reason_codes


def test_episode_export_preserves_runtime_finalization_message():
    call = {"id": "c1", "type": "function", "function": {"name": "echo", "arguments": '{"value":1}'}}
    provider = FakeProvider([
        raw_response({"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls"),
        raw_response({"role": "assistant", "content": "final", "tool_calls": []}),
    ])
    config = RuntimeConfig(model="fake", max_turns=2, retry=RetryPolicy(max_attempts=1))
    recorder = MemoryEventRecorder()
    run_episode(
        EpisodeInput("forced-export", "q"),
        config,
        ToolRegistry([Tool("echo", "echo", {"type": "object"}, lambda value: value)]),
        recorder,
        provider,
    )

    episodes, rejected = export_episode_samples(recorder.events)
    steps, step_rejected = export_step_samples(recorder.events)

    assert rejected is None
    assert step_rejected is None
    assert len(steps) == 2
    assert steps[1]["tools"] == []
    assert steps[1]["tool_choice"] == "none"
    assert [message["role"] for message in episodes[0]["messages"]] == [
        "system", "user", "assistant", "tool", "user", "assistant"
    ]


def test_step_export_includes_only_successful_compaction_calls():
    base = {
        "episode_id": "compact-export",
        "runtime_config_hash": "h",
    }
    request = {
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "system", "content": "summarize"},
            {"role": "user", "content": "older history"},
        ],
    }
    events = [
        {**base, "sequence": 1, "event_type": "episode_started"},
        {
            **base,
            "sequence": 2,
            "event_type": "llm_call",
            "call_kind": "compaction",
            "accepted": True,
            "request": request,
            "response": {"role": "assistant", "content": "faithful memory"},
            "finish_reason": "stop",
        },
        {
            **base,
            "sequence": 3,
            "event_type": "llm_call",
            "call_kind": "compaction",
            "accepted": True,
            "request": request,
            "response": {"role": "assistant", "content": "truncated"},
            "finish_reason": "length",
        },
        {
            **base,
            "sequence": 4,
            "event_type": "episode_finished",
            "status": "succeeded",
            "result": {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "q"},
                    {"role": "assistant", "content": "answer"},
                ]
            },
        },
    ]

    steps, rejected = export_step_samples(events)

    assert rejected is None
    assert len(steps) == 1
    assert steps[0]["call_kind"] == "compaction"
    assert steps[0]["training_eligible"] is True
    assert steps[0]["assistant"]["content"] == "faithful memory"
