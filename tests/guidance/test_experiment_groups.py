from __future__ import annotations

import json

from fake_provider import FakeProvider, raw_response
from unified_harness.exporters import export_episode_samples, export_step_samples, validate_episode
from unified_harness.guidance.config import ExperimentConfig, GuidanceCallConfig
from unified_harness.guidance.policies import TeacherPrefixOnlyPolicy, TrajectoryFunnelPolicy
from unified_harness.guidance.teacher_prefix import build_teacher_artifact
from unified_harness.runtime import MemoryEventRecorder, RuntimeConfig, Tool, ToolRegistry, run_episode
from unified_harness.runtime.config import RetryPolicy
from unified_harness.schemas.episode import EpisodeInput, EpisodeStatus


def runtime_config(**kwargs):
    return RuntimeConfig(
        model="executor", retry=RetryPolicy(max_attempts=1, initial_backoff_seconds=0), **kwargs,
    )


def guidance_config():
    return GuidanceCallConfig(
        model="guide", endpoint="https://example.invalid/v1",
        retry=RetryPolicy(max_attempts=1, initial_backoff_seconds=0),
    )


def artifact(prefix=True):
    call = {"id": "teacher-1", "type": "function", "function": {"name": "echo", "arguments": '{"value":"seed"}'}}
    return {
        "schema_version": "teacher-prefix-v1", "episode_id": "sample", "query": "research this",
        "tool_registry_version": "v1", "expected_effort": "high", "teacher_complete": True,
        "prefix_messages": ([
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "teacher-1", "content": "teacher evidence"},
        ] if prefix else []),
        "leading_reasoning_free_rounds": 1 if prefix else 0,
        "boundary_response_id": "resp-boundary", "copied_response_ids": ["resp-prefix"] if prefix else [],
        "teacher_rounds": [{"tool_actions": [{"name": "echo", "arguments": '{"value":"private"}'}]}],
        "requirements": [{"id": 1, "text": "research this"}],
    }


def contract():
    return {
        "briefs": [{
            "requirement_id": 1, "evidence_state": "uncovered", "next_operation": "broad_discovery",
            "source_class": "best_available", "candidate_policy": "hold", "parallel_group": 0, "priority": 1,
        }],
        "funnel_mode": "reconnaissance", "task_type": "open_research",
        "completion_rule": "continue_until_covered", "covered_requirement_ids": [],
        "decisive_requirement_ids": [1], "caveat_requirement_ids": [],
        "trajectory_divergence": 0.2, "dependency_risk": 0.1,
    }


def guard(*, accept=True, dependency="low"):
    score = 4 if accept else 1
    return {
        "meta_leak": False, "answer_transfer": False, "controller_echo": False,
        "task_decomposition": score, "evidence_gap_articulation": score,
        "tool_bundle_explanation": score, "canonical_evidence_use": score,
        "concrete_decision_autonomy": score, "trajectory_alignment": score,
        "redundant_tool_calls": 0, "planning_dependency": dependency,
        "accept_for_training": accept, "evidence_quote": "independent", "explanation": "ok",
    }


def json_response(value):
    return raw_response({"role": "assistant", "content": json.dumps(value), "tool_calls": []})


def test_teacher_builder_stops_at_plain_or_encrypted_reasoning_boundary():
    call1 = {"id": "a", "type": "function", "function": {"name": "echo", "arguments": "{}"}}
    call2 = {"id": "b", "type": "function", "function": {"name": "echo", "arguments": "{}"}}
    traj = {
        "schema_version": "compact-trajectory-v1",
        "episode_id": "sample",
        "runtime_config_hash": "h",
        "status": "succeeded",
        "started": {"sequence": 1, "context_revision": 0, "episode": {"id": "sample", "query": "q", "metadata": {}}},
        "segments": [{
            "context_revision": 0,
            "compaction": None,
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "q"},
                {"role": "assistant", "tool_calls": [call1]},
                {"role": "tool", "tool_call_id": "a", "content": "x"},
                {"role": "assistant", "tool_calls": [call2], "response_items": [{"type": "reasoning", "encrypted_content": "opaque"}]},
                {"role": "tool", "tool_call_id": "b", "content": "y"},
            ],
        }],
        "steps": [
            {"sequence": 1, "call_kind": "agent", "accepted": True, "segment_idx": 0, "input_msg_end": 2, "response_msg_idx": 2, "response_id": "plain", "usage": {}},
            {"sequence": 2, "call_kind": "agent", "accepted": True, "segment_idx": 0, "input_msg_end": 4, "response_msg_idx": 4, "response_id": "encrypted", "usage": {"reasoning_tokens": 0}},
        ],
        "other_events": [],
        "terminal": {"status": "succeeded"},
    }
    built = build_teacher_artifact(traj, expected_effort="high", tool_registry_version="v1")
    assert built["leading_reasoning_free_rounds"] == 1
    assert built["boundary_response_id"] == "encrypted"
    assert [message["role"] for message in built["prefix_messages"]] == ["assistant", "tool"]


def test_group2_prefix_continuation_validates_and_exports():
    experiment = ExperimentConfig(
        method="teacher_prefix_only", artifact_root="/unused", expected_effort="high",
        tool_registry_version="v1",
    )
    policy = TeacherPrefixOnlyPolicy(artifact(), experiment)
    recorder = MemoryEventRecorder()
    result = run_episode(
        EpisodeInput("sample", "research this"), runtime_config(), ToolRegistry(), recorder,
        FakeProvider([raw_response({"role": "assistant", "content": "answer", "tool_calls": []})]), policy,
    )
    assert result.status == EpisodeStatus.SUCCEEDED, result.error
    assert result.turns == 2 and result.tool_calls == 1
    assert validate_episode(recorder.events).valid_for_episode
    steps, _ = export_step_samples(recorder.events)
    episodes, _ = export_episode_samples(recorder.events)
    assert steps[0]["experiment_method"] == "teacher_prefix_only"
    assert steps[0]["canonical_messages"][2]["tool_calls"][0]["id"] == "teacher-1"
    assert episodes[0]["training_eligible"] is True


def test_group3_rejects_first_candidate_executes_second_and_exports_transient_reminder():
    experiment = ExperimentConfig(
        method="trajectory_funnel_teacher_prefix", artifact_root="/unused",
        expected_effort="high", tool_registry_version="v1", max_guided_candidates=3,
        controller=guidance_config(), guard=guidance_config(),
    )
    controller = FakeProvider([json_response(contract()), json_response({**contract(), "completion_rule": "answer_now", "covered_requirement_ids": [1]})])
    guard_provider = FakeProvider([json_response(guard(accept=False)), json_response(guard()), json_response(guard())])
    bad_call = {"id": "bad", "type": "function", "function": {"name": "echo", "arguments": '{"value":"bad"}'}}
    good_call = {"id": "good", "type": "function", "function": {"name": "echo", "arguments": '{"value":"good"}'}}
    executor = FakeProvider([
        raw_response({"role": "assistant", "content": None, "reasoning_content": "weak", "tool_calls": [bad_call]}),
        raw_response({"role": "assistant", "content": None, "reasoning_content": "independent plan", "tool_calls": [good_call]}),
        raw_response({"role": "assistant", "content": "final", "reasoning_content": "synthesis", "tool_calls": []}),
    ])
    executed = []
    registry = ToolRegistry([Tool("echo", "echo", {"type": "object"}, lambda value: executed.append(value) or value)])
    policy = TrajectoryFunnelPolicy(artifact(prefix=False), experiment, controller, guard_provider)
    recorder = MemoryEventRecorder()
    result = run_episode(EpisodeInput("sample", "research this"), runtime_config(), registry, recorder, executor, policy)

    assert result.status == EpisodeStatus.SUCCEEDED
    assert executed == ["good"]
    assert not any(message.get("role") == "system" and "具体查询" in str(message.get("content")) for message in result.messages[2:])
    rejected = [st for st in recorder.events[0]["steps"] if st.get("candidate_attempt") == 1]
    assert rejected[0]["accepted"] is False
    assert validate_episode(recorder.events).valid_for_episode
    steps, _ = export_step_samples(recorder.events)
    episodes, _ = export_episode_samples(recorder.events)
    assert steps[0]["transient_messages"] and steps[0]["training_eligible"] is True
    assert episodes[0]["replay_faithful"] is False
    assert len(episodes[0]["guided_turns"]) == 2


def test_group3_best_safe_low_quality_candidate_is_exported_but_not_training_eligible():
    experiment = ExperimentConfig(
        method="trajectory_funnel_teacher_prefix", artifact_root="/unused",
        max_guided_candidates=3, controller=guidance_config(), guard=guidance_config(),
    )
    controller = FakeProvider([json_response(contract())])
    guard_provider = FakeProvider([json_response(guard(accept=False)) for _ in range(3)])
    calls = [
        {"id": f"candidate-{index}", "type": "function", "function": {
            "name": "echo", "arguments": json.dumps({"value": str(index)}),
        }} for index in range(3)
    ]
    executor = FakeProvider([
        raw_response({"role": "assistant", "content": None, "reasoning_content": f"plan {index}", "tool_calls": [call]})
        for index, call in enumerate(calls)
    ] + [raw_response({"role": "assistant", "content": "forced final", "tool_calls": []})])
    executed = []
    registry = ToolRegistry([Tool("echo", "echo", {"type": "object"}, lambda value: executed.append(value) or value)])
    policy = TrajectoryFunnelPolicy(artifact(prefix=False), experiment, controller, guard_provider)
    recorder = MemoryEventRecorder()
    result = run_episode(
        EpisodeInput("sample", "research this"), runtime_config(max_turns=2),
        registry, recorder, executor, policy,
    )
    assert result.status == EpisodeStatus.SUCCEEDED
    assert executed == ["0"]
    steps, _ = export_step_samples(recorder.events)
    assert steps[0]["training_eligible"] is False
    assert steps[0]["quality_warning"] is True


def test_group3_all_unsafe_candidates_trigger_permanent_baseline_fallback():
    experiment = ExperimentConfig(
        method="trajectory_funnel_teacher_prefix", artifact_root="/unused",
        max_guided_candidates=3, controller=guidance_config(), guard=guidance_config(),
    )
    controller = FakeProvider([json_response(contract())])
    guard_provider = FakeProvider([json_response(guard(accept=False, dependency="high")) for _ in range(3)])
    guided = [
        raw_response({"role": "assistant", "content": None, "reasoning_content": "dependent", "tool_calls": [{
            "id": f"unsafe-{index}", "type": "function",
            "function": {"name": "echo", "arguments": json.dumps({"value": "unsafe"})},
        }]}) for index in range(3)
    ]
    baseline_call = {"id": "baseline", "type": "function", "function": {"name": "echo", "arguments": '{"value":"baseline"}'}}
    executor = FakeProvider(guided + [
        raw_response({"role": "assistant", "content": None, "reasoning_content": "own plan", "tool_calls": [baseline_call]}),
        raw_response({"role": "assistant", "content": "baseline final", "reasoning_content": "own synthesis", "tool_calls": []}),
    ])
    executed = []
    registry = ToolRegistry([Tool("echo", "echo", {"type": "object"}, lambda value: executed.append(value) or value)])
    policy = TrajectoryFunnelPolicy(artifact(prefix=False), experiment, controller, guard_provider)
    recorder = MemoryEventRecorder()
    result = run_episode(EpisodeInput("sample", "research this"), runtime_config(max_turns=3), registry, recorder, executor, policy)
    assert result.status == EpisodeStatus.SUCCEEDED, result.error
    assert executed == ["baseline"]
    assert len(controller.requests) == 1 and len(guard_provider.requests) == 3
    traj = recorder.events[0]
    fallback = next(event for event in traj["other_events"] if event["event_type"] == "guidance_fallback")
    assert fallback["audit"]["permanent"] is True
    accepted = [st for st in traj["steps"] if st.get("accepted")]
    assert accepted[0]["fallback_baseline"] is True
    assert accepted[1]["transient_messages"] == []
