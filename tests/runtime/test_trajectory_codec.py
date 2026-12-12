from __future__ import annotations

import json
from pathlib import Path

from fake_provider import FakeProvider, raw_response
from unified_harness import (
    COMPACT_TRAJECTORY_SCHEMA_VERSION,
    ContextPolicy,
    EpisodeInput,
    JsonlEventRecorder,
    MemoryEventRecorder,
    RuntimeConfig,
    Tool,
    ToolRegistry,
    compact_episode_events,
    expand_compact_trajectory,
    extract_resume_state,
    is_compact_trajectory,
    run_episode,
)
from unified_harness.benchmarks import BenchmarkRecord, evaluate, load_saved_response_records
from unified_harness.exporters import export_episode_samples, export_step_samples, group_events, load_events, validate_episode
from unified_harness.guidance.teacher_prefix import build_teacher_artifact
from unified_harness.production import BatchRunner, Manifest
from unified_harness.runtime.config import RetryPolicy
from unified_harness.runtime.model_adapter import ProviderError
from unified_harness.runtime.policy import CandidateAssessment, NoGuidancePolicy, TurnPlan


def _echo_tools() -> ToolRegistry:
    return ToolRegistry([Tool("echo", "echo payload", {"type": "object"}, lambda value: {"echoed": value})])


def test_jsonl_recorder_persists_cleaned_compact_schema_and_is_compatible_everywhere(tmp_path: Path):
    """验证落盘直接为清洗后的 compact-trajectory-v1，无滚动重复与三份请求冗余，且全链路下游直接兼容。"""
    calls = [
        {"id": f"c{i}", "type": "function", "function": {"name": "echo", "arguments": json.dumps({"value": "x" * 200})}}
        for i in range(1, 4)
    ]
    responses = [
        raw_response({"role": "assistant", "content": None, "reasoning_content": "", "tool_calls": [calls[0]]}, "tool_calls"),
        raw_response({"role": "assistant", "content": None, "reasoning_content": "r2", "tool_calls": [calls[1]]}, "tool_calls"),
        raw_response({"role": "assistant", "content": None, "reasoning_content": "r3", "tool_calls": [calls[2]]}, "tool_calls"),
        raw_response({"role": "assistant", "content": "final-answer", "reasoning_content": "r4", "tool_calls": []}),
    ]

    config = RuntimeConfig(model="fake", retry=RetryPolicy(max_attempts=1), extra_body={"reasoning": {"effort": "high"}})
    traj_path = tmp_path / "trajectories.jsonl"
    rec = JsonlEventRecorder(traj_path)
    mem = MemoryEventRecorder()

    res_disk = run_episode(EpisodeInput("ep-1", "question-1"), config, _echo_tools(), rec, FakeProvider(list(responses)))
    res_mem = run_episode(EpisodeInput("ep-1", "question-1"), config, _echo_tools(), mem, FakeProvider(list(responses)))
    assert res_disk.status.value == "succeeded" and res_mem.status.value == "succeeded"

    raw_lines = [line for line in traj_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(raw_lines) == 1
    saved_obj = json.loads(raw_lines[0])
    assert is_compact_trajectory(saved_obj)
    assert saved_obj["schema_version"] == COMPACT_TRAJECTORY_SCHEMA_VERSION
    assert "provider_request" not in raw_lines[0]
    assert "canonical_messages" not in raw_lines[0]

    # 1. load_events / group_events / validate_episode / SFT exporters 兼容（含直接传入 compact dict）
    disk_events = load_events(traj_path)
    assert validate_episode(disk_events) == validate_episode(mem.events)
    assert validate_episode(saved_obj).valid_for_episode

    d_steps, d_srej = export_step_samples(disk_events)
    m_steps, m_srej = export_step_samples(mem.events)
    direct_steps, _ = export_step_samples(saved_obj)
    assert d_srej is None and m_srej is None
    assert d_steps == m_steps == direct_steps

    d_eps, d_erej = export_episode_samples(disk_events)
    m_eps, m_erej = export_episode_samples(mem.events)
    direct_eps, _ = export_episode_samples(saved_obj)
    assert d_erej is None and m_erej is None
    assert d_eps == m_eps == direct_eps

    # 2. build_teacher_artifact 兼容
    art_from_compact = build_teacher_artifact(saved_obj, expected_effort="high")
    art_from_mem = build_teacher_artifact(mem.events, expected_effort="high")
    assert art_from_compact == art_from_mem

    # 3. 离线重评 load_saved_response_records 兼容直接读取紧凑轨迹文件
    saved_responses = load_saved_response_records([traj_path])
    assert len(saved_responses) == 1
    assert saved_responses[0]["episode_id"] == "ep-1"
    assert saved_responses[0]["answer"] == "final-answer"


def test_compact_prunes_api_errors_and_deduplicates_overwritten_reruns(tmp_path: Path):
    """验证落盘自动剔除 API 重试/请求错误事件，且同一 episode 失败重跑后自动覆盖旧失败记录。"""
    call = {"id": "c1", "type": "function", "function": {"name": "echo", "arguments": '{"value": 1}'}}
    config = RuntimeConfig(model="fake", retry=RetryPolicy(max_attempts=3, initial_backoff_seconds=0.0, max_backoff_seconds=0.0))
    path = tmp_path / "rerun.jsonl"
    rec = JsonlEventRecorder(path)

    # 第一次彻底失败（402 不可重试）
    res1 = run_episode(
        EpisodeInput("ep-rerun", "q"),
        config,
        _echo_tools(),
        rec,
        FakeProvider([ProviderError("billing 402", retryable=False, status_code=402)]),
    )
    assert res1.status.value == "failed"

    # 第二次包含瞬时 429/502 重试后最终成功
    res2 = run_episode(
        EpisodeInput("ep-rerun", "q"),
        config,
        _echo_tools(),
        rec,
        FakeProvider([
            ProviderError("429", retryable=True, status_code=429),
            raw_response({"role": "assistant", "content": None, "reasoning_content": "r1", "tool_calls": [call]}, "tool_calls"),
            ProviderError("502", retryable=True, status_code=502),
            raw_response({"role": "assistant", "content": "recovered", "reasoning_content": "r2", "tool_calls": []}),
        ]),
    )
    assert res2.status.value == "succeeded"

    # 文件中仅保留最终成功的 1 条轨迹，且无任何 retry/error 事件残留
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["status"] == "succeeded"

    events = load_events(path)
    assert not any(e["event_type"] == "retry" for e in events)
    assert not any(e["event_type"] == "llm_call" and e.get("error") for e in events)
    assert [e["sequence"] for e in events] == list(range(1, len(events) + 1))
    assert validate_episode(events).valid_for_episode


def test_mid_trajectory_resume_stitches_full_compact_trajectory_across_compaction(tmp_path: Path):
    """验证从包含上下文压缩的未完成紧凑轨迹断点续跑（即使放宽配置改变了 hash），落盘自动拼合为完整轨迹。"""
    c1 = {"id": "c1", "type": "function", "function": {"name": "echo", "arguments": '{"value":"a"}'}}
    c2 = {"id": "c2", "type": "function", "function": {"name": "echo", "arguments": '{"value":"b"}'}}
    c3 = {"id": "c3", "type": "function", "function": {"name": "echo", "arguments": '{"value":"c"}'}}

    path = tmp_path / "continue.jsonl"
    rec = JsonlEventRecorder(path)
    cfg1 = RuntimeConfig(
        model="fake",
        max_turns=4,
        retry=RetryPolicy(max_attempts=1),
        context=ContextPolicy(max_input_tokens=2000, compact_trigger_tokens=1200, recent_messages=2),
    )

    # 第一阶段：完成 2 轮工具调用并触发压缩，在第 3 轮请求时遭遇不可重试断开
    stage1_provider = FakeProvider([
        raw_response({"role": "assistant", "content": None, "tool_calls": [c1]}, "tool_calls", input_tokens=100, output_tokens=50),
        raw_response({"role": "assistant", "content": None, "tool_calls": [c2]}, "tool_calls", input_tokens=900, output_tokens=400),
        # 触发压缩的摘要响应
        raw_response({"role": "assistant", "content": "Compacted summary of turns 1-2.", "tool_calls": []}),
        # 压缩后第 3 轮调用失败
        ProviderError("upstream disconnect", retryable=False, status_code=500),
    ])
    res1 = run_episode(EpisodeInput("ep-cont", "q"), cfg1, _echo_tools(), rec, stage1_provider)
    assert res1.status.value == "failed"

    saved_partial = rec.trajectory_for("ep-cont")
    assert saved_partial is not None and saved_partial["status"] == "failed"
    rstate = extract_resume_state(saved_partial)
    assert rstate is not None
    assert rstate["turns"] == 2
    assert rstate["tool_count"] == 2
    assert rstate["revision"] == 1
    assert rstate["seen_tool_ids"] == ["c1", "c2"]

    # 第二阶段：使用放宽 max_turns=6 的新配置，直接传入紧凑轨迹记录（或 resume_state）续跑完剩余轮次
    cfg2 = RuntimeConfig(
        model="fake",
        max_turns=6,
        retry=RetryPolicy(max_attempts=1),
        context=ContextPolicy(max_input_tokens=2000, compact_trigger_tokens=1200, recent_messages=2),
    )
    assert cfg1.config_hash != cfg2.config_hash

    stage2_provider = FakeProvider([
        raw_response({"role": "assistant", "content": None, "tool_calls": [c3]}, "tool_calls", input_tokens=200, output_tokens=50),
        raw_response({"role": "assistant", "content": "continued final answer", "tool_calls": []}),
    ])
    res2 = run_episode(
        EpisodeInput("ep-cont", "q"),
        cfg2,
        _echo_tools(),
        rec,
        stage2_provider,
        resume_state=saved_partial,
    )
    assert res2.status.value == "succeeded"
    assert res2.turns == 4
    assert res2.tool_calls == 3

    # 落盘文件自动覆盖旧截断记录，仅保留 1 条拼合了压缩前（rev 0）与压缩后（rev 1）全部 4 步的完整轨迹
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    final_traj = lines[0]
    assert final_traj["status"] == "succeeded"
    assert len(final_traj["segments"]) == 2
    assert final_traj["resumed"]["resumed_turns"] == 2

    grouped = group_events(load_events(path))
    validation = validate_episode(grouped["ep-cont"])
    assert validation.valid_for_step
    steps, rej = export_step_samples(grouped["ep-cont"])
    assert rej is None
    # 完整包含续跑前的 2 步 + 续跑后的 2 步 = 共 4 步 SFT 训练样本
    assert len(steps) == 4


def test_evaluate_and_batch_runner_resume_directly_from_compact_trajectories(tmp_path: Path):
    """验证 evaluate(..., resume=True) 与 BatchRunner 可直接依据当前紧凑轨迹文件跳过成功项并断点续跑失败项。"""

    class DummyAdapter:
        name = "browsecomp"

        def load(self, path):
            return []

        def judge(self, result, reference):
            matched = result.final_response == reference
            return {"score": float(matched), "matched": matched}

    c1 = {"id": "c1", "type": "function", "function": {"name": "echo", "arguments": '{"value":"step1"}'}}
    cfg = RuntimeConfig(model="fake", retry=RetryPolicy(max_attempts=1))
    traj_path = tmp_path / "eval_trajectories.jsonl"

    records = [
        BenchmarkRecord(EpisodeInput("q1", "query 1"), "ans-1"),
        BenchmarkRecord(EpisodeInput("q2", "query 2"), "ans-2"),
    ]

    # 第一次评测：q1 直接成功；q2 完成 1 轮工具后中途失败
    providers_round1 = {
        "q1": FakeProvider([raw_response({"role": "assistant", "content": "ans-1", "tool_calls": []})]),
        "q2": FakeProvider([
            raw_response({"role": "assistant", "content": None, "tool_calls": [c1]}, "tool_calls"),
            ProviderError("network drop", retryable=False, status_code=502),
        ]),
    }

    class RoutingProvider:
        def __init__(self, table):
            self.table = table
            self.called_queries: list[str] = []

        def complete(self, request_payload, *, timeout=None):
            user_q = request_payload["messages"][1]["content"]
            qid = "q1" if "query 1" in user_q else "q2"
            self.called_queries.append(qid)
            return self.table[qid].complete(request_payload, timeout=timeout)

    rp1 = RoutingProvider(providers_round1)
    rep1 = evaluate(
        DummyAdapter(),
        records,
        config=cfg,
        tools=_echo_tools(),
        recorder=JsonlEventRecorder(traj_path),
        provider=rp1,
    )
    assert rep1.succeeded == 1

    # 第二次评测开启 resume=True（不传 samples_output，纯靠当前紧凑轨迹文件恢复）：
    # q1 应完全跳过模型调用，q2 应带着第 1 轮工具结果直接续跑第 2 轮完成
    q2_resume_provider = FakeProvider([raw_response({"role": "assistant", "content": "ans-2", "tool_calls": []})])
    rp2 = RoutingProvider({"q2": q2_resume_provider})
    rep2 = evaluate(
        DummyAdapter(),
        records,
        config=cfg,
        tools=_echo_tools(),
        recorder=JsonlEventRecorder(traj_path),
        provider=rp2,
        resume=True,
    )
    assert rep2.succeeded == 2
    assert rep2.score == 1.0
    assert rp2.called_queries == ["q2"]
    # 验证 q2 续跑请求中已携带第一阶段完成的 tool 消息
    assert any(m["role"] == "tool" and m["tool_call_id"] == "c1" for m in q2_resume_provider.requests[0]["messages"])

    # 验证 BatchRunner 失败重试同样利用紧凑轨迹断点接续
    batch_traj = tmp_path / "batch_trajectories.jsonl"
    manifest = Manifest(tmp_path / "manifest.sqlite3")
    flaky_provider = FakeProvider([
        raw_response({"role": "assistant", "content": None, "tool_calls": [c1]}, "tool_calls"),
        ProviderError("drop", retryable=False, status_code=500),
        raw_response({"role": "assistant", "content": "batch-done", "tool_calls": []}),
    ])
    runner = BatchRunner(
        config=cfg,
        tools_factory=_echo_tools,
        provider_factory=lambda: flaky_provider,
        recorder=JsonlEventRecorder(batch_traj),
        manifest=manifest,
        workers=1,
        max_attempts=2,
    )
    counts = runner.run([EpisodeInput("b1", "batch query")])
    assert counts == {"succeeded": 1}
    b_events = load_events(batch_traj)
    b_steps, b_rej = export_step_samples(b_events)
    assert b_rej is None and len(b_steps) == 2


def test_compact_preserves_guidance_rejected_candidates(tmp_path: Path):
    """验证清洗仅剔除带 error 的报错请求，完整保留 guidance 策略故意拒绝的无报错候选。"""

    class RejectFirstPolicy(NoGuidancePolicy):
        def prepare_turn(self, snapshot):
            return TurnPlan(max_candidates=2)

        def assess_candidate(self, snapshot, plan, candidate, candidate_attempt):
            if candidate_attempt == 1:
                return CandidateAssessment(safe=False, training_eligible=False, accept_immediately=False, audit={"rejected": True})
            return CandidateAssessment(safe=True, training_eligible=True, accept_immediately=True, audit={"accepted": True})

    provider = FakeProvider([
        raw_response({"role": "assistant", "content": "bad", "tool_calls": []}),
        raw_response({"role": "assistant", "content": "good", "tool_calls": []}),
    ])
    cfg = RuntimeConfig(model="fake", retry=RetryPolicy(max_attempts=1))
    path = tmp_path / "guided.jsonl"
    rec = JsonlEventRecorder(path)

    res = run_episode(EpisodeInput("ep-guided", "q"), cfg, _echo_tools(), rec, provider, policy=RejectFirstPolicy())
    assert res.status.value == "succeeded"

    events = load_events(path)
    llm_calls = [e for e in events if e["event_type"] == "llm_call"]
    assert len(llm_calls) == 2
    assert llm_calls[0]["accepted"] is False and llm_calls[1]["accepted"] is True
    assert validate_episode(events).valid_for_episode
