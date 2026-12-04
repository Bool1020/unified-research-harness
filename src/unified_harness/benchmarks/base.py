from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

from unified_harness.runtime.config import RuntimeConfig
from unified_harness.runtime.model_adapter import ModelProvider
from unified_harness.runtime.policy import EpisodePolicy
from unified_harness.runtime.react_runtime import run_episode
from unified_harness.runtime.recorder import EventRecorder
from unified_harness.runtime.tool_registry import ToolRegistry
from unified_harness.schemas.episode import EpisodeInput, EpisodeResult


@dataclass(frozen=True)
class BenchmarkRecord:
    episode: EpisodeInput
    reference: Any


class BenchmarkAdapter(Protocol):
    name: str
    def load(self, path: str | Path) -> Iterable[BenchmarkRecord]: ...
    def judge(self, result: EpisodeResult, reference: Any) -> dict[str, Any]: ...


@dataclass
class EvaluationReport:
    benchmark: str
    runtime_config_hash: str
    total: int
    succeeded: int
    score: float
    records: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark, "runtime_config_hash": self.runtime_config_hash,
            "total": self.total, "succeeded": self.succeeded, "score": self.score,
            "records": self.records,
        }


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


def evaluate(
    adapter: BenchmarkAdapter,
    records: Iterable[BenchmarkRecord],
    *,
    config: RuntimeConfig,
    tools: ToolRegistry,
    recorder: EventRecorder,
    provider: ModelProvider,
    expected_config_hash: str | None = None,
    policy_factory: Callable[[EpisodeInput], EpisodePolicy] | None = None,
) -> EvaluationReport:
    if expected_config_hash is not None and expected_config_hash != config.config_hash:
        raise ValueError("benchmark and production RuntimeConfig hashes differ")
    rows = []
    succeeded = 0
    score_total = 0.0
    for record in records:
        policy = policy_factory(record.episode) if policy_factory else None
        result = run_episode(record.episode, config, tools, recorder, provider, policy)
        if result.runtime_config_hash != config.config_hash:
            raise RuntimeError("runtime returned a different config hash")
        judgment = adapter.judge(result, record.reference)
        score = float(judgment.get("score", 0.0))
        succeeded += int(result.status.value == "succeeded")
        score_total += score
        rows.append({"episode_id": result.episode_id, "status": result.status.value,
                     "answer": result.final_response, "judgment": judgment})
    return EvaluationReport(adapter.name, config.config_hash, len(rows), succeeded,
                            score_total / len(rows) if rows else 0.0, rows)
