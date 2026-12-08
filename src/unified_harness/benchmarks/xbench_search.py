from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable

from unified_harness.schemas.episode import EpisodeInput, EpisodeResult

from .base import BenchmarkRecord, iter_jsonl


class XBenchSearchAdapter:
    name = "xbench-search"

    def __init__(self, judge: Callable[[EpisodeResult, Any], dict[str, Any]] | None = None) -> None:
        self._judge = judge

    def load(self, path: str | Path) -> Iterable[BenchmarkRecord]:
        seen_ids = set()
        for row in iter_jsonl(path):
            sample_id = str(row["id"])
            if sample_id in seen_ids:
                raise ValueError(f"duplicate xbench-search id: {sample_id!r}")
            seen_ids.add(sample_id)
            answer = row["answer"]
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"xbench-search sample {sample_id!r} requires a non-empty answer")
            episode = EpisodeInput(sample_id, row["query"], {
                "benchmark": self.name,
                "benchmark_protocol": "xbench-deepsearch",
            })
            yield BenchmarkRecord(episode, answer)

    def judge(self, result: EpisodeResult, reference: Any) -> dict[str, Any]:
        if self._judge is None:
            return {
                "score": 0.0,
                "matched": False,
                "unscored": True,
                "reason": "xbench-search requires a semantic judge config",
            }
        return self._judge(result, reference)
