from __future__ import annotations

import json
from pathlib import Path
import threading
import time

from fake_provider import FakeProvider, raw_response
from unified_harness import EpisodeInput, MemoryEventRecorder, RuntimeConfig, ToolRegistry
from unified_harness.benchmarks import (
    BenchmarkRecord,
    BrowseCompAdapter,
    DeepSearchQAAdapter,
    LLMJudgeConfig,
    WideSearchAdapter,
    XBenchSearchAdapter,
    build_official_judge,
    evaluate,
    grade_saved_responses,
    load_saved_response_records,
)
from unified_harness.runtime.config import RetryPolicy
from unified_harness.runtime.model_adapter import normalize_provider_response
from unified_harness.schemas.episode import EpisodeResult, EpisodeStatus


def _judge_cfg() -> LLMJudgeConfig:
    return LLMJudgeConfig(
        model="fake-judge",
        endpoint="https://judge.example/v1",
        retry=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0, max_backoff_seconds=0.0),
    )


def _text_resp(text: str):
    return raw_response({"role": "assistant", "content": text, "tool_calls": []})


def test_browsecomp_official_llm_judge_semantic_match_and_empty_short_circuit():
    provider = FakeProvider([
        _text_resp(
            "extracted_final_answer: Eiffel Tower\n"
            "reasoning: Semantically identical to the reference.\n"
            "correct: yes\n"
            "confidence: 85%"
        ),
        _text_resp(
            "extracted_final_answer: Louvre\n"
            "reasoning: Different landmark.\n"
            "correct: no\n"
            "confidence: 40%"
        ),
    ])
    judge, client = build_official_judge("browsecomp", _judge_cfg(), provider=provider)
    adapter = BrowseCompAdapter(judge=judge)

    ok_result = EpisodeResult(
        episode_id="bc-1",
        status=EpisodeStatus.SUCCEEDED,
        runtime_config_hash="h",
        final_response="Explanation: Located in Paris.\nExact Answer: The Eiffel Tower\nConfidence: 85%",
        messages=[],
        metadata={"raw_query": "Which iron lattice tower is in Paris?"},
    )
    j1 = adapter.judge(ok_result, "Eiffel Tower")
    assert j1["score"] == 1.0
    assert j1["matched"] is True
    assert j1["extracted_final_answer"] == "Eiffel Tower"
    assert j1["confidence"] == 85.0
    assert j1["protocol"] == "openai-simple-evals-llm-judge"

    wrong_result = EpisodeResult(
        episode_id="bc-2",
        status=EpisodeStatus.SUCCEEDED,
        runtime_config_hash="h",
        final_response="Exact Answer: Louvre\nConfidence: 40%",
        messages=[],
        metadata={"raw_query": "Which iron lattice tower is in Paris?"},
    )
    j2 = adapter.judge(wrong_result, "Eiffel Tower")
    assert j2["score"] == 0.0
    assert j2["matched"] is False
    assert j2["confidence"] == 40.0

    # 空回答直接判 0 分，不浪费 Judge API 调用
    empty_result = EpisodeResult(
        episode_id="bc-3",
        status=EpisodeStatus.FAILED,
        runtime_config_hash="h",
        final_response="",
        messages=[],
    )
    j3 = adapter.judge(empty_result, "Eiffel Tower")
    assert j3["score"] == 0.0
    assert client.accounting.calls == 2


def test_deepsearchqa_official_llm_judge_set_and_single_metrics():
    provider = FakeProvider([
        _text_resp(
            '```json\n{"reasoning":"all matched","item_verdicts":['
            '{"index":0,"expected":"Alpha","matched":true,"evidence":"Alpha"},'
            '{"index":1,"expected":"Beta","matched":true,"evidence":"Beta"}'
            '],"extraneous_answers":[]}\n```'
        ),
        _text_resp(
            '```json\n{"reasoning":"extra item","item_verdicts":['
            '{"index":0,"expected":"Alpha","matched":true,"evidence":"Alpha"},'
            '{"index":1,"expected":"Beta","matched":true,"evidence":"Beta"}'
            '],"extraneous_answers":["Gamma"]}\n```'
        ),
        _text_resp(
            '```json\n{"reasoning":"partial","item_verdicts":['
            '{"index":0,"expected":"Alpha","matched":true,"evidence":"Alpha"},'
            '{"index":1,"expected":"Beta","matched":false,"evidence":""}'
            '],"extraneous_answers":[]}\n```'
        ),
    ])
    judge, client = build_official_judge("deepsearchqa", _judge_cfg(), provider=provider)
    adapter = DeepSearchQAAdapter(judge=judge)

    def make_res(eid: str, ans: str) -> EpisodeResult:
        return EpisodeResult(
            episode_id=eid,
            status=EpisodeStatus.SUCCEEDED,
            runtime_config_hash="h",
            final_response=ans,
            messages=[],
            metadata={"raw_query": "List items", "answer_type": "Set Answer"},
        )

    full = adapter.judge(make_res("d1", "Alpha and Beta"), ["Alpha", "Beta"])
    assert full["score"] == 1.0
    assert full["fully_correct"] is True
    assert full["category"] == "Fully Correct"
    assert full["precision"] == 1.0 and full["recall"] == 1.0 and full["f1"] == 1.0

    extra = adapter.judge(make_res("d2", "Alpha, Beta, Gamma"), ["Alpha", "Beta"])
    assert extra["score"] == 0.0
    assert extra["category"] == "Correct with Extraneous Answers"
    assert extra["recall"] == 1.0
    assert abs(extra["precision"] - (2 / 3)) < 1e-6

    partial = adapter.judge(make_res("d3", "Only Alpha"), ["Alpha", "Beta"])
    assert partial["score"] == 0.0
    assert partial["category"] == "Partially Correct"
    assert partial["precision"] == 1.0 and partial["recall"] == 0.5
    assert abs(partial["f1"] - (2 / 3)) < 1e-6
    assert client.accounting.calls == 3


def test_producer_consumer_pipeline_persists_immediately_and_overlaps_sampling_with_judging(tmp_path):
    """Verify sample #0 is persisted and judged BEFORE sample #1 finishes sampling."""
    samples_path = tmp_path / "run.samples.jsonl"
    judgments_path = tmp_path / "run.judgments.jsonl"
    sample0_judged = threading.Event()
    saw_sample0_on_disk_during_judge = {"ok": False}

    class StagedProvider:
        def complete(self, request_payload, *, timeout=None):
            user_prompt = request_payload["messages"][-1]["content"]
            if "Q1" in user_prompt:
                # 若非异步流水线（需等全量采样完再判分），此处会超时失败
                assert sample0_judged.wait(timeout=3.0), "Sample #0 was not judged while Sample #1 was sampling!"
                return normalize_provider_response(_text_resp("ans-1"))
            return normalize_provider_response(_text_resp("ans-0"))

    def streaming_judge(result: EpisodeResult, reference):
        if result.episode_id == "ep-0":
            # 确认采样完一条已落盘，再唤醒下一条采样
            lines = [json.loads(line) for line in samples_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            saw_sample0_on_disk_during_judge["ok"] = any(row["episode_id"] == "ep-0" for row in lines)
            sample0_judged.set()
        matched = result.final_response == reference
        return {"score": float(matched), "matched": matched}

    adapter = DeepSearchQAAdapter(judge=streaming_judge)
    records = [
        BenchmarkRecord(EpisodeInput("ep-0", "Q0"), "ans-0"),
        BenchmarkRecord(EpisodeInput("ep-1", "Q1"), "ans-1"),
    ]
    cfg = RuntimeConfig(model="fake", retry=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0))

    report = evaluate(
        adapter,
        records,
        config=cfg,
        tools_factory=ToolRegistry,
        recorder=MemoryEventRecorder(),
        provider_factory=StagedProvider,
        sample_workers=2,
        judge_workers=2,
        samples_output=samples_path,
        judgments_output=judgments_path,
    )

    assert saw_sample0_on_disk_during_judge["ok"] is True
    assert report.total == 2
    assert report.score == 1.0
    # 并发乱序完成仍应保持输入确定性顺序
    assert [row["episode_id"] for row in report.records] == ["ep-0", "ep-1"]
    persisted_samples = load_saved_response_records([samples_path])
    persisted_judgments = load_saved_response_records([judgments_path])
    assert len(persisted_samples) == 2
    assert len(persisted_judgments) == 2


def test_widesearch_online_pipeline_and_concurrent_offline_regrade_with_resume(tmp_path):
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    for eid, name in (("ws-1", "Alpha"), ("ws-2", "Beta")):
        (gold_dir / f"{eid}.csv").write_text(f"Name,Value\n{name},10\n", encoding="utf-8")

    evaluation_spec = {
        "unique_columns": ["name"],
        "required": ["name", "value"],
        "eval_pipeline": {
            "name": {"preprocess": ["norm_str"], "metric": ["exact_match"]},
            "value": {"preprocess": ["norm_str"], "metric": ["exact_match"]},
        },
    }
    dataset_path = tmp_path / "widesearch.jsonl"
    dataset_rows = [
        {"instance_id": "ws-1", "query": "Table Alpha", "evaluation": json.dumps(evaluation_spec), "language": "en"},
        {"instance_id": "ws-2", "query": "Table Beta", "evaluation": json.dumps(evaluation_spec), "language": "en"},
    ]
    dataset_path.write_text("\n".join(json.dumps(r) for r in dataset_rows) + "\n", encoding="utf-8")

    class TableAgentProvider:
        def complete(self, request_payload, *, timeout=None):
            prompt = request_payload["messages"][-1]["content"]
            name = "Alpha" if "Alpha" in prompt else "Beta"
            return normalize_provider_response(_text_resp(f"```markdown\n| Name | Value |\n|---|---|\n| {name} | 10 |\n```"))

    class IdentityAlignProvider:
        def complete(self, request_payload, *, timeout=None):
            time.sleep(0.01)
            prompt = request_payload["messages"][-1]["content"]
            name = "Alpha" if "Alpha" in prompt else "Beta"
            return normalize_provider_response(_text_resp(f'```json\n{{"{name}": "{name}"}}\n```'))

    online_judge, online_client = build_official_judge(
        "widesearch", _judge_cfg(), gold_dir=gold_dir, provider=IdentityAlignProvider()
    )
    adapter = WideSearchAdapter(judge=online_judge)
    samples_path = tmp_path / "ws.samples.jsonl"
    cfg = RuntimeConfig(model="fake", retry=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0))

    online_report = evaluate(
        adapter,
        adapter.load(dataset_path),
        config=cfg,
        tools_factory=ToolRegistry,
        recorder=MemoryEventRecorder(),
        provider_factory=TableAgentProvider,
        sample_workers=2,
        judge_workers=2,
        samples_output=samples_path,
        judge_model="fake-judge",
        judge_config_hash=_judge_cfg().config_hash,
        judge_accounting=online_client.accounting,
    )

    assert online_report.score == 1.0
    assert online_report.summary["f1_by_row"] == 1.0
    assert online_client.accounting.calls == 2

    # 离线重评：直接读取落盘的 .samples.jsonl，并发判分并验证断点续评不重复调用 Judge
    checkpoint_path = tmp_path / "regrade.checkpoint.jsonl"
    offline_judge, offline_client = build_official_judge(
        "widesearch", _judge_cfg(), gold_dir=gold_dir, provider=IdentityAlignProvider()
    )
    dataset_map = {rec.episode.id: rec for rec in WideSearchAdapter().load(dataset_path)}
    saved = load_saved_response_records([samples_path])

    first_regrade = grade_saved_responses(
        "widesearch",
        dataset_records=dataset_map,
        response_records=saved,
        judge=offline_judge,
        judge_model="fake-judge",
        judge_config_hash=_judge_cfg().config_hash,
        judge_accounting=offline_client.accounting,
        judge_workers=2,
        incremental_output=checkpoint_path,
        resume=True,
    )
    assert first_regrade["summary"]["score"] == 1.0
    assert offline_client.accounting.calls == 2

    # 再次 resume 重跑，应完全命中 checkpoint，新增 0 次 Judge 调用
    second_regrade = grade_saved_responses(
        "widesearch",
        dataset_records=dataset_map,
        response_records=saved,
        judge=offline_judge,
        judge_model="fake-judge",
        judge_config_hash=_judge_cfg().config_hash,
        judge_accounting=offline_client.accounting,
        judge_workers=2,
        incremental_output=checkpoint_path,
        resume=True,
    )
    assert second_regrade["summary"]["score"] == 1.0
    assert offline_client.accounting.calls == 2


def test_judge_example_yaml_loads():
    repo_root = Path(__file__).resolve().parents[2]
    cfg = LLMJudgeConfig.from_yaml(repo_root / "configs" / "judge.example.yaml")
    assert cfg.model == "gpt-6.1-terra"
    assert cfg.api_protocol == "responses"
    assert cfg.temperature is None
    assert cfg.timeout_seconds is None
    assert cfg.max_output_tokens == 16384
    assert cfg.extra_body == {"reasoning": {"effort": "medium"}}

    ws_cfg = LLMJudgeConfig.from_yaml(repo_root / "configs" / "judge.widesearch.yaml")
    assert ws_cfg.model == "gpt-6.1-terra"
    assert ws_cfg.api_protocol == "responses"
    assert ws_cfg.temperature is None
    assert ws_cfg.timeout_seconds is None
    assert ws_cfg.max_output_tokens == 16384
    assert ws_cfg.extra_body == {"reasoning": {"effort": "medium"}}

    # 温度设为 None 时请求体中不应包含 temperature 字段，超时设为 None 时透传 timeout=None
    from unified_harness.benchmarks.llm_judge import LLMJudgeClient
    from unified_harness.benchmarks.widesearch_grader import WideSearchJudgeClient, WideSearchJudgeConfig

    provider = FakeProvider([_text_resp('{"ok": true}')])
    client = LLMJudgeClient(cfg, provider=provider)
    client.text_call("judge prompt", kind="test")
    assert "temperature" not in provider.requests[0]
    assert provider.timeouts == [None]

    ws_provider = FakeProvider([_text_resp('{"ok": true}')])
    ws_direct = WideSearchJudgeConfig.from_yaml(repo_root / "configs" / "judge.widesearch.yaml")
    ws_client = WideSearchJudgeClient(ws_direct, provider=ws_provider)
    ws_client.json_call("ws judge prompt", kind="test")
    assert "temperature" not in ws_provider.requests[0]
    assert ws_provider.timeouts == [None]


def test_xbench_search_samples_raw_query_and_uses_final_answer_for_judging(tmp_path):
    dataset = tmp_path / "eval.jsonl"
    rows = [
        {"id": "101", "query": "问题一", "answer": "正确一"},
        {"id": "102", "query": "问题二", "answer": "正确二"},
    ]
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    judge_provider = FakeProvider([
        _text_resp('{"correct":false,"extracted_final_answer":"其他答案","reasoning":"参考答案只是候选"}'),
    ])
    judge, _ = build_official_judge("xbench-search", _judge_cfg(), provider=judge_provider)
    adapter = XBenchSearchAdapter(judge=judge)
    records = list(adapter.load(dataset))
    agent = FakeProvider([
        _text_resp("最终答案：正确一"),
        _text_resp("有一个候选是正确二。我的答案是其他答案。"),
    ])
    samples = tmp_path / "samples.jsonl"
    report = evaluate(
        adapter, records, config=RuntimeConfig(model="fake"), tools=ToolRegistry(),
        recorder=MemoryEventRecorder(), provider=agent, samples_output=samples,
    )

    assert [row["judgment"]["score"] for row in report.records] == [1.0, 0.0]
    assert report.records[0]["judgment"]["method"] == "exact_match"
    assert len(judge_provider.requests) == 1
    assert [request["messages"][-1]["content"] for request in agent.requests] == ["问题一", "问题二"]

    # Batch production suffixes the episode id with a rollout index. The
    # separate sample_id still points to the original benchmark row.
    saved = load_saved_response_records([samples])[0]
    saved.update(episode_id="101:1", sample_id="101", rollout_id=1)
    offline = grade_saved_responses(
        "xbench-search", dataset_records={r.episode.id: r for r in records},
        response_records=[saved], judge=judge,
        judge_model="fake-judge", judge_config_hash="test",
    )
    assert offline["records"][0]["episode_id"] == "101:1"
    assert offline["summary"]["matched"] == 1


def test_legacy_event_regrade_uses_only_terminal_answers(tmp_path):
    import gzip

    rows = [
        {"episode_id": "a", "event_type": "episode_started"},
        {"episode_id": "b", "event_type": "episode_started"},
        {"episode_id": "a", "event_type": "llm_call", "call_kind": "agent"},
        {"episode_id": "a", "event_type": "episode_finished", "status": "succeeded",
         "result": {"final_response": "correct"}},
        {"episode_id": "a", "event_type": "episode_started"},
        {"episode_id": "a", "event_type": "episode_failed", "status": "failed"},
    ]
    path = tmp_path / "legacy.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    saved = load_saved_response_records([path])
    assert [(r["episode_id"], r["answer"]) for r in saved] == [("a", "correct")]


def test_regrade_checkpoint_invalidated_by_answer_or_judge_change(tmp_path):
    dataset = tmp_path / "xbench.jsonl"
    dataset.write_text('{"id":"sample","query":"question","answer":"reference"}\n')
    item = next(iter(XBenchSearchAdapter().load(dataset)))
    calls = []

    def judge(result, reference):
        calls.append(result.final_response)
        return {"score": 1.0, "matched": True}

    for answer, cfg in [("a", "first"), ("a", "first"), ("b", "first"), ("b", "second")]:
        grade_saved_responses(
            "xbench-search", dataset_records={"sample": item},
            response_records=[{"episode_id": "sample", "answer": answer, "status": "succeeded"}],
            judge=judge, judge_model="fake", judge_config_hash=cfg,
            incremental_output=tmp_path / "checkpoint.jsonl", resume=True,
        )
    assert calls == ["a", "b", "b"]
