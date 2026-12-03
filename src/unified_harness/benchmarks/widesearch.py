from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable

from unified_harness.schemas.episode import EpisodeInput, EpisodeResult
from .base import BenchmarkRecord, first_field, iter_jsonl
from .judges import ContainsJudge


class WideSearchAdapter:
    name = "widesearch"

    def __init__(self, judge: Callable[[EpisodeResult, Any], dict[str, Any]] | None = None) -> None:
        self._judge = judge or ContainsJudge()

    def load(self, path: str | Path) -> Iterable[BenchmarkRecord]:
        for index, row in enumerate(iter_jsonl(path)):
            sample_id = str(first_field(row, ("id", "sample_id", "instance_id"), required=False) or index)
            query = str(first_field(row, ("query", "question", "prompt")))
            answer = first_field(row, ("answer", "answers", "reference", "gold"), required=False)
            metadata = {"benchmark": self.name, **(row.get("metadata") or {})}
            metadata.update({
                "benchmark_protocol": "official-widesearch" if "instance_id" in row else "raw-query",
                "evaluation": row.get("evaluation"),
                "language": row.get("language"),
            })
            yield BenchmarkRecord(EpisodeInput(sample_id, query, metadata), answer)

    def judge(self, result: EpisodeResult, reference: Any) -> dict[str, Any]:
        if reference is None:
            return {
                "score": 0.0,
                "matched": False,
                "unscored": True,
                "reason": "official WideSearch table grader is not configured",
            }
        return self._judge(result, reference)
