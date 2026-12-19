from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import queue
import threading
from typing import Any, Callable, Iterable, Protocol

from unified_harness.runtime.config import RuntimeConfig
from unified_harness.runtime.model_adapter import ModelProvider
from unified_harness.runtime.policy import EpisodePolicy
from unified_harness.runtime.react_runtime import run_episode
from unified_harness.runtime.recorder import EventRecorder, extract_resume_state
from unified_harness.runtime.tool_registry import ToolRegistry
from unified_harness.schemas.episode import EpisodeInput, EpisodeResult, EpisodeStatus


_SENTINEL = object()


@dataclass(frozen=True)
class BenchmarkRecord:
    episode: EpisodeInput
    reference: Any


class BenchmarkAdapter(Protocol):
    name: str
    def load(self, path: str | Path) -> Iterable[BenchmarkRecord]: ...
    def judge(self, result: EpisodeResult, reference: Any) -> dict[str, Any]: ...


class JsonlSink:
    """Thread-safe append-only JSONL sink with immediate flush/fsync for crash-safe persistence."""

    def __init__(self, path: str | Path, *, fsync: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fsync = fsync
        self._lock = threading.Lock()

    def write(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()
            if self.fsync:
                os.fsync(stream.fileno())


@dataclass
class EvaluationReport:
    benchmark: str
    runtime_config_hash: str
    total: int
    succeeded: int
    score: float
    records: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    judge_model: str | None = None
    judge_config_hash: str | None = None
    judge_accounting: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "benchmark": self.benchmark,
            "runtime_config_hash": self.runtime_config_hash,
            "total": self.total,
            "succeeded": self.succeeded,
            "score": self.score,
            "records": self.records,
        }
        if self.summary:
            data["summary"] = self.summary
        if self.judge_model is not None:
            data["judge_model"] = self.judge_model
        if self.judge_config_hash is not None:
            data["judge_config_hash"] = self.judge_config_hash
        if self.judge_accounting is not None:
            data["judge_accounting"] = self.judge_accounting
        return data


def iter_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"line {line_number}: expected object")
                yield row


def first_field(row: dict[str, Any], names: tuple[str, ...], *, required: bool = True) -> Any:
    for name in names:
        if name in row:
            return row[name]
    if required:
        raise ValueError(f"missing one of fields: {', '.join(names)}")
    return None


def _sample_record_payload(record: BenchmarkRecord, result: EpisodeResult) -> dict[str, Any]:
    return {
        "episode_id": result.episode_id,
        "status": result.status.value,
        "answer": result.final_response,
        "error": result.error,
        "turns": result.turns,
        "tool_calls": result.tool_calls,
        "usage": dict(result.usage),
        "runtime_config_hash": result.runtime_config_hash,
        "query": record.episode.query,
        "raw_query": record.episode.metadata.get("raw_query", record.episode.query),
        "metadata": dict(result.metadata),
        "reference": record.reference,
    }


def evaluate(
    adapter: BenchmarkAdapter,
    records: Iterable[BenchmarkRecord],
    *,
    config: RuntimeConfig,
    tools: ToolRegistry | None = None,
    recorder: EventRecorder,
    provider: ModelProvider | None = None,
    expected_config_hash: str | None = None,
    policy_factory: Callable[[EpisodeInput], EpisodePolicy] | None = None,
    tools_factory: Callable[[], ToolRegistry] | None = None,
    provider_factory: Callable[[], ModelProvider] | None = None,
    sample_workers: int = 1,
    judge_workers: int = 1,
    samples_output: str | Path | None = None,
    judgments_output: str | Path | None = None,
    skip_judge: bool = False,
    resume: bool = False,
    judge_model: str | None = None,
    judge_config_hash: str | None = None,
    judge_accounting: Any = None,
) -> EvaluationReport:
    if expected_config_hash is not None and expected_config_hash != config.config_hash:
        raise ValueError("benchmark and production RuntimeConfig hashes differ")
    if sample_workers < 1:
        raise ValueError("sample_workers must be at least 1")
    if judge_workers < 1:
        raise ValueError("judge_workers must be at least 1")
    if tools_factory is None:
        if tools is None:
            raise ValueError("either tools or tools_factory must be provided")
        tools_factory = lambda: tools  # noqa: E731
    if provider_factory is None:
        if provider is None:
            raise ValueError("either provider or provider_factory must be provided")
        provider_factory = lambda: provider  # noqa: E731

    indexed_records = list(enumerate(records))
    total = len(indexed_records)
    if total == 0:
        return EvaluationReport(
            adapter.name,
            config.config_hash,
            0,
            0,
            0.0,
            [],
            judge_model=judge_model,
            judge_config_hash=judge_config_hash,
            judge_accounting=judge_accounting.to_dict() if hasattr(judge_accounting, "to_dict") else judge_accounting,
        )

    sample_sink = JsonlSink(samples_output) if samples_output is not None else None
    judgment_sink = JsonlSink(judgments_output) if judgments_output is not None else None

    # 生产者-消费者异步流水线：每条样本采样完成即刻落盘并入队 Judge，无需等待全量采样结束
    judge_queue: queue.Queue[Any] = queue.Queue()
    rows_by_index: list[dict[str, Any] | None] = [None] * total
    succeeded_count = 0
    score_total = 0.0
    stats_lock = threading.Lock()
    thread_local = threading.local()

    # 断点续跑：已成功样本直接复用终态结果，未完成样本提取最后一个闭合工具轮次继续执行
    cached_results: dict[str, EpisodeResult] = {}
    resume_states: dict[str, dict[str, Any]] = {}
    cached_judgments: dict[str, dict[str, Any]] = {}
    if resume:
        queries = {record.episode.id: record.episode.query for _, record in indexed_records}
        episodes = {record.episode.id: record.episode for _, record in indexed_records}

        def check_cache(eid: str, row: dict[str, Any], query: str | None) -> None:
            if row.get("runtime_config_hash") != config.config_hash or query != queries[eid]:
                raise ValueError(f"Resume config or query mismatch for {eid}. Choose new output paths.")
            metadata = (row.get("terminal") or row).get("metadata") or {}
            saved = metadata.get("experiment") or {}
            current = policy_factory(episodes[eid]).identity if policy_factory else {}
            if "trajectory_funnel_teacher_prefix" in (saved.get("experiment_method"), current.get("experiment_method")):
                if saved != current:
                    raise ValueError(f"Resume guidance or teacher mismatch for {eid}. Choose new output paths.")

        for eid, traj in recorder.trajectories().items():
            if eid not in queries:
                continue
            check_cache(eid, traj, ((traj.get("started") or {}).get("episode") or {}).get("query"))
            if traj.get("status") == "succeeded":
                term, segs = traj.get("terminal") or {}, traj.get("segments") or []
                cached_results[eid] = EpisodeResult(
                    eid, EpisodeStatus.SUCCEEDED, str(traj.get("runtime_config_hash") or config.config_hash),
                    term.get("final_response"), list(segs[-1].get("messages") or []) if segs else [],
                    dict(term.get("usage") or {}), int(term.get("turns") or 0), int(term.get("tool_calls") or 0),
                    int(term.get("context_revision") or 0), term.get("error"), dict(term.get("metadata") or {}),
                )
            elif (rstate := extract_resume_state(traj)) is not None:
                resume_states[eid] = rstate
        if samples_output is not None and Path(samples_output).exists():
            for row in iter_jsonl(samples_output):
                eid = str(row.get("episode_id") or "")
                if eid in queries and row.get("status") == "succeeded" and eid not in cached_results:
                    check_cache(eid, row, row.get("query"))
                    cached_results[eid] = EpisodeResult(
                        eid, EpisodeStatus.SUCCEEDED, str(row.get("runtime_config_hash") or config.config_hash),
                        row.get("answer"), [], dict(row.get("usage") or {}), int(row.get("turns") or 0),
                        int(row.get("tool_calls") or 0), error=row.get("error"), metadata=dict(row.get("metadata") or {}),
                    )
        if not skip_judge and judgments_output is not None and Path(judgments_output).exists():
            for row in iter_jsonl(judgments_output):
                eid, j = str(row.get("episode_id") or ""), row.get("judgment")
                if eid not in cached_results or row.get("answer") != cached_results[eid].final_response:
                    continue
                if row.get("judge_config_hash") != judge_config_hash or row.get("runtime_config_hash") != config.config_hash:
                    continue
                if row.get("status") == "succeeded" and isinstance(j, dict) and not j.get("judge_error") and not j.get("unscored"):
                    cached_judgments[eid] = row

    pending_records: list[tuple[int, BenchmarkRecord]] = []
    for index, record in indexed_records:
        eid = record.episode.id
        if resume and eid in cached_results:
            if not skip_judge and eid in cached_judgments:
                crow = cached_judgments[eid]
                row = {"episode_id": eid, "status": crow["status"], "answer": crow.get("answer"), "judgment": crow["judgment"]}
                rows_by_index[index] = row
                succeeded_count += int(row["status"] == "succeeded")
                score_total += float(row["judgment"].get("score", 0.0))
                continue
            judge_queue.put((index, record, cached_results[eid]))
            continue
        pending_records.append((index, record))

    def _get_worker_resources() -> tuple[ToolRegistry, ModelProvider]:
        if not hasattr(thread_local, "tools"):
            thread_local.tools = tools_factory()
        if not hasattr(thread_local, "provider"):
            thread_local.provider = provider_factory()
        return thread_local.tools, thread_local.provider

    def _produce_one(index: int, record: BenchmarkRecord) -> None:
        worker_tools, worker_provider = _get_worker_resources()
        policy = policy_factory(record.episode) if policy_factory else None
        result = run_episode(
            record.episode, config, worker_tools, recorder, worker_provider, policy,
            resume_state=resume_states.get(record.episode.id),
        )
        if result.runtime_config_hash != config.config_hash:
            raise RuntimeError("runtime returned a different config hash")
        # 采样完一条即落盘，兼顾崩溃恢复与后续离线重评
        if sample_sink is not None:
            sample_sink.write(_sample_record_payload(record, result))
        judge_queue.put((index, record, result))

    def _consume_judgments() -> None:
        nonlocal succeeded_count, score_total
        while True:
            item = judge_queue.get()
            if item is _SENTINEL:
                judge_queue.task_done()
                return
            index, record, result = item
            try:
                if skip_judge:
                    judgment = {
                        "score": 0.0,
                        "matched": False,
                        "unscored": True,
                        "reason": "judging skipped",
                    }
                else:
                    try:
                        judgment = adapter.judge(result, record.reference)
                    except Exception as exc:
                        # 单条 Judge 异常不阻断整批流水线，保留采样落盘以便后续离线重评
                        judgment = {
                            "score": 0.0,
                            "matched": False,
                            "judge_error": f"{type(exc).__name__}: {exc}",
                        }
                score = float(judgment.get("score", 0.0))
                row = {
                    "episode_id": result.episode_id,
                    "status": result.status.value,
                    "answer": result.final_response,
                    "judgment": judgment,
                }
                if judgment_sink is not None:
                    judgment_sink.write({
                        **row,
                        "judge_config_hash": judge_config_hash,
                        "runtime_config_hash": result.runtime_config_hash,
                    })
                with stats_lock:
                    rows_by_index[index] = row
                    succeeded_count += int(result.status.value == "succeeded")
                    score_total += score
            finally:
                judge_queue.task_done()

    producer_error: BaseException | None = None
    with ThreadPoolExecutor(max_workers=judge_workers, thread_name_prefix="judge") as judge_pool:
        consumer_futures = [judge_pool.submit(_consume_judgments) for _ in range(judge_workers)]
        try:
            if sample_workers == 1:
                for index, record in pending_records:
                    _produce_one(index, record)
            else:
                with ThreadPoolExecutor(max_workers=sample_workers, thread_name_prefix="sample") as sample_pool:
                    producer_futures = [
                        sample_pool.submit(_produce_one, index, record)
                        for index, record in pending_records
                    ]
                    for future in producer_futures:
                        future.result()
        except BaseException as exc:
            producer_error = exc
        finally:
            # 无论采样是否异常，都向所有消费者投递哨兵以安全退出，避免死锁
            for _ in range(judge_workers):
                judge_queue.put(_SENTINEL)
            for future in consumer_futures:
                future.result()

    if producer_error is not None:
        raise producer_error

    rows = [row for row in rows_by_index if row is not None]
    from .llm_judge import summarize_judgments

    summary = summarize_judgments(adapter.name, rows) if not skip_judge else {}
    accounting_dict = (
        judge_accounting.to_dict() if hasattr(judge_accounting, "to_dict") else judge_accounting
    )
    return EvaluationReport(
        adapter.name,
        config.config_hash,
        len(rows),
        succeeded_count,
        score_total / len(rows) if rows else 0.0,
        rows,
        summary=summary,
        judge_model=judge_model,
        judge_config_hash=judge_config_hash,
        judge_accounting=accounting_dict,
    )
