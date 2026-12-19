from __future__ import annotations

import json
import pytest

from fake_provider import FakeProvider, raw_response
from unified_harness.exporters import export_episode_samples, export_step_samples, validate_episode
from unified_harness.guidance.config import ExperimentConfig, GuidanceCallConfig
from unified_harness.guidance.policies import SavedContextResumePolicy, TeacherPrefixOnlyPolicy, TrajectoryFunnelPolicy
from unified_harness.guidance.saved_context import build_saved_context_artifact
from unified_harness.guidance.teacher_prefix import build_teacher_artifact
from unified_harness.guidance.teacher_continuation import TeacherContinuation
from unified_harness.runtime.policy import RuntimeSnapshot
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
        "expected_effort": "high", "teacher_complete": True,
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


def guard(*, accept=True, dependency="none"):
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
    built = build_teacher_artifact(traj, expected_effort="high")
    assert built["leading_reasoning_free_rounds"] == 1
    assert built["boundary_response_id"] == "encrypted"
    assert [message["role"] for message in built["prefix_messages"]] == ["assistant", "tool"]


def test_group2_prefix_continuation_validates_and_exports():
    experiment = ExperimentConfig(
        method="teacher_prefix_only", artifact_root="/unused", expected_effort="high",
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


def test_saved_context_resume_removes_forced_final_and_preserves_cumulative_accounting():
    tool_call = {
        "id": "saved-tool", "type": "function",
        "function": {"name": "echo", "arguments": '{"value":"saved"}'},
    }
    forced_prompt = (
        "This is the final model turn. Do not call tools. Using only the evidence already collected, "
        "produce the best possible final answer now. Follow the original requested output format, "
        "and state any remaining uncertainty explicitly."
    )
    saved_messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "research this"},
        {"role": "user", "content": "Runtime memory summary from earlier turns.\n\nGoal\nContinue."},
        {"role": "assistant", "content": None, "tool_calls": [tool_call]},
        {"role": "tool", "tool_call_id": "saved-tool", "content": "saved evidence"},
        {"role": "user", "content": forced_prompt},
        {"role": "assistant", "content": "forced answer", "tool_calls": []},
    ]
    events = [
        {"event_type": "episode_started", "episode_id": "sample", "sequence": 1,
         "runtime_config_hash": "old", "episode": {"id": "sample", "query": "research this", "metadata": {}}},
        {"event_type": "finalization_started", "episode_id": "sample", "sequence": 2,
         "reason": "turn_budget", "turns_used": 31, "tool_calls_used": 10, "context_revision": 1},
        {"event_type": "llm_call", "episode_id": "sample", "sequence": 3, "call_kind": "agent",
         "accepted": True, "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
                                      "reasoning_tokens": 5}},
        {"event_type": "episode_finished", "episode_id": "sample", "sequence": 4, "status": "succeeded",
         "result": {"messages": saved_messages, "turns": 32, "tool_calls": 10, "context_revision": 1,
                    "usage": {"input_tokens": 1100, "output_tokens": 220, "total_tokens": 1320,
                              "reasoning_tokens": 55}}},
    ]
    built = build_saved_context_artifact(events, expected_effort="high", tool_registry_version="v1")
    assert built["copied_turns"] == 31
    assert built["copied_usage"] == {
        "input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200, "reasoning_tokens": 50,
    }
    assert [message["role"] for message in built["resume_messages"]] == ["user", "assistant", "tool"]
    assert all(message.get("content") != forced_prompt for message in built["resume_messages"])

    experiment = ExperimentConfig(
        method="saved_context_resume", artifact_root="/unused", expected_effort="high",
    )
    policy = SavedContextResumePolicy(built, experiment)
    recorder = MemoryEventRecorder()
    config = runtime_config(system_prompt="system", max_turns=50)
    result = run_episode(
        EpisodeInput("sample", "research this"), config, ToolRegistry(), recorder,
        FakeProvider([raw_response(
            {"role": "assistant", "content": "continued answer", "tool_calls": []},
            input_tokens=50, output_tokens=10, reasoning_tokens=2,
        )]), policy,
    )
    assert result.status == EpisodeStatus.SUCCEEDED
    assert result.final_response == "continued answer"
    assert result.turns == 32 and result.tool_calls == 10 and result.context_revision == 1
    assert result.usage == {
        "input_tokens": 1050, "output_tokens": 210, "total_tokens": 1260, "reasoning_tokens": 52,
    }
    bootstrap = next(event for event in recorder.events[0]["other_events"] if event["event_type"] == "policy_bootstrap")
    assert bootstrap["validation_mode"] == "saved_context_resume"
    assert bootstrap["audit"]["forced_final_removed"] is True


def test_saved_context_resume_can_retry_failed_final_answer_without_losing_usage():
    forced_prompt = (
        "This is the final model turn. Do not call tools. Using only the evidence already collected, "
        "produce the best possible final answer now. Follow the original requested output format, "
        "and state any remaining uncertainty explicitly."
    )
    saved_messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "research this"},
        {"role": "assistant", "content": "evidence gathered", "tool_calls": []},
        {"role": "user", "content": forced_prompt},
    ]
    events = [
        {"event_type": "episode_started", "episode_id": "sample", "sequence": 1,
         "runtime_config_hash": "old", "episode": {"id": "sample", "query": "research this", "metadata": {}}},
        {"event_type": "finalization_started", "episode_id": "sample", "sequence": 2,
         "reason": "turn_budget", "turns_used": 49, "tool_calls_used": 10, "context_revision": 1},
        {"event_type": "episode_failed", "episode_id": "sample", "sequence": 3, "status": "failed",
         "result": {"messages": saved_messages, "turns": 49, "tool_calls": 10, "context_revision": 1,
                    "usage": {"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200,
                              "reasoning_tokens": 50}}},
    ]
    built = build_saved_context_artifact(events, expected_effort="high", tool_registry_version="v1")
    assert built["copied_turns"] == 49
    assert built["copied_usage"] == {
        "input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200, "reasoning_tokens": 50,
    }
    assert built["resume_messages"] == [{"role": "assistant", "content": "evidence gathered", "tool_calls": []}]
    assert built["source_terminal_event"] == "episode_failed"


def test_saved_context_resume_can_continue_from_complete_tool_boundary_after_provider_failure():
    tool_call = {
        "id": "saved-tool", "type": "function",
        "function": {"name": "echo", "arguments": '{"value":"saved"}'},
    }
    events = [
        {"event_type": "episode_started", "episode_id": "sample", "sequence": 1,
         "runtime_config_hash": "old", "episode": {"id": "sample", "query": "research this", "metadata": {}}},
        {"event_type": "llm_call", "episode_id": "sample", "sequence": 2,
         "call_kind": "agent", "accepted": True,
         "usage": {"input_tokens": 112267, "output_tokens": 136, "total_tokens": 112403,
                   "reasoning_tokens": 102}},
        {"event_type": "episode_failed", "episode_id": "sample", "sequence": 3, "status": "failed",
         "result": {
             "messages": [
                 {"role": "system", "content": "system"},
                 {"role": "user", "content": "research this"},
                 {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                 {"role": "tool", "tool_call_id": "saved-tool", "content": "saved evidence"},
             ],
             "turns": 34, "tool_calls": 72, "context_revision": 1,
             "usage": {"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200,
                       "reasoning_tokens": 50},
         }},
    ]
    built = build_saved_context_artifact(events, expected_effort="high", tool_registry_version="v1")
    assert built["copied_turns"] == 34
    assert built["copied_tool_calls"] == 72
    assert built["copied_usage"]["total_tokens"] == 1200
    assert built["copied_last_input_tokens"] == 112267
    assert built["copied_last_output_tokens"] == 136
    assert built["forced_final_removed"] is False
    assert [message["role"] for message in built["resume_messages"]] == ["assistant", "tool"]


def test_group3_rejects_first_candidate_executes_second_and_exports_transient_reminder():
    experiment = ExperimentConfig(
        method="trajectory_funnel_teacher_prefix", artifact_root="/unused",
        expected_effort="high", max_guided_candidates=3,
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


def _guided_config(**kwargs):
    return ExperimentConfig(
        method="trajectory_funnel_teacher_prefix", artifact_root="/unused",
        controller=guidance_config(), guard=guidance_config(), **kwargs,
    )


def _snapshot(n):
    return RuntimeSnapshot(EpisodeInput("sample", "research this"), [
        {"role": "user", "content": "executor-only evidence"},
    ], n, n, {}, [])


@pytest.mark.parametrize("visibility, rounds", [("next_turn", 2), ("full_trajectory", 4)])
def test_hint_visibility(visibility, rounds):
    teacher = artifact(prefix=False)
    teacher["teacher_rounds"] = [
        {"tool_actions": [{"name": "echo", "arguments": f"private-{i}"}]} for i in range(1, 5)
    ]
    controller = FakeProvider([json_response(contract())])
    policy = TrajectoryFunnelPolicy(teacher, _guided_config(teacher_visibility=visibility), controller, FakeProvider([]))
    plan = policy.prepare_turn(_snapshot(1))
    prompt = controller.requests[0]["messages"][-1]["content"]
    assert "executor-only evidence" in prompt
    assert [i for i in range(1, 5) if f"private-{i}" in prompt] == list(range(1, rounds + 1))
    assert "private-" not in str(plan.transient_messages)


@pytest.mark.parametrize("violation", [
    {}, {"meta_leak": True}, {"answer_transfer": True}, {"controller_echo": True},
    {"planning_dependency": "low"}, {"planning_dependency": "high"},
])
def test_empty_reasoning_guard_still_checks_leak_and_dependency(violation):
    judgment = {**guard(), "tool_bundle_explanation": 0, **violation}
    reviewer = FakeProvider([json_response(judgment)])
    policy = TrajectoryFunnelPolicy(artifact(), _guided_config(), FakeProvider([json_response(contract())]), reviewer)
    snap = _snapshot(1)
    candidate = {"role": "assistant", "reasoning_content": "", "tool_calls": [
        {"id": "t1", "function": {"name": "echo", "arguments": "{}"}},
    ], "response_items": [{"type": "reasoning", "encrypted_content": "opaque-test"}]}
    assessment = policy.assess_candidate(snap, policy.prepare_turn(snap), candidate, 1)
    assert assessment.safe == assessment.training_eligible == assessment.accept_immediately == (not violation)
    assert "opaque-test" not in str(reviewer.requests)


def _tool_response(cid, value):
    return raw_response({"role": "assistant", "tool_calls": [{
        "type": "function", "id": cid, "function": {"name": "echo", "arguments": json.dumps({"value": value})},
    }]}, "tool_calls")


def test_teacher_extends_on_demand_and_restores_private_checkpoint(tmp_path):
    teacher = artifact()
    teacher["teacher_rounds"] = [
        {"assistant": teacher["prefix_messages"][0], "tool_messages": teacher["prefix_messages"][1:],
         "tool_actions": [{"name": "echo", "arguments": "seed"}]},
        {"assistant": {"role": "assistant", "content": "hidden final"}, "terminal": True, "tool_actions": []},
    ]
    cfg = _guided_config(teacher_runtime=runtime_config(), teacher_visibility="next_turn")
    executions = []
    tools = ToolRegistry([Tool("echo", "echo", {"type": "object"}, lambda value: executions.append(value) or "private result")])
    provider = FakeProvider([_tool_response("t2", "private second"), _tool_response("t3", "private third")])
    checkpoint = tmp_path / "teacher.json"

    def continuation():
        return TeacherContinuation(teacher, cfg.teacher_runtime, tools, checkpoint=checkpoint, provider=provider)

    controller = FakeProvider([json_response(contract()), json_response(contract())])
    policy = TrajectoryFunnelPolicy(teacher, cfg, controller, FakeProvider([json_response(guard())]),
                                    continuation=continuation())
    recorder = MemoryEventRecorder()
    executor = FakeProvider([raw_response({"role": "assistant", "content": "independent answer"})])
    result = run_episode(_snapshot(1).episode, runtime_config(), ToolRegistry(), recorder, executor, policy)
    assert result.status == EpisodeStatus.SUCCEEDED
    assert result.tool_calls == 1 and result.turns == 2 and result.usage["total_tokens"] == 15
    assert "hidden final" not in str(provider.requests)
    assert "teacher evidence" in str(provider.requests)
    assert "private second" in str(controller.requests)
    assert "private result" not in str(controller.requests)
    assert "private second" not in str(executor.requests) + str(recorder.events)
    audit = recorder.events[0]["steps"][0]["turn_plan_audit"]["teacher"]
    assert audit["source"] == "continued" and audit["usage"]["total_tokens"] == 15

    resumed = continuation()
    resumed.advance(_snapshot(1))
    assert len(provider.requests) == 1
    resumed.advance(_snapshot(2))
    assert executions == ["private second", "private third"]
    assert "private result" in str(provider.requests[1]) and "executor-only evidence" not in str(provider.requests)
    assert len(resumed.rounds) == 3
    assert len(teacher["teacher_rounds"]) == 2


def test_teacher_terminal_without_tools_falls_back_without_disclosing_answer():
    teacher = artifact(prefix=False)
    teacher["teacher_rounds"] = []
    cfg = _guided_config(teacher_runtime=runtime_config(), teacher_visibility="next_turn")
    provider = FakeProvider([raw_response({"role": "assistant", "content": "secret final"})])
    tools = ToolRegistry([Tool("echo", "echo", {"type": "object"}, lambda: "unused")])
    continuation = TeacherContinuation(teacher, cfg.teacher_runtime, tools, provider=provider)
    controller = FakeProvider([])
    policy = TrajectoryFunnelPolicy(teacher, cfg, controller, FakeProvider([]), continuation=continuation)
    plan = policy.prepare_turn(_snapshot(0))
    assert plan.force_fallback and "secret final" not in plan.fallback_reason
    assert not controller.requests
