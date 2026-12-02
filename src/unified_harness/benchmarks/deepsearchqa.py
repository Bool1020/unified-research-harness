from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable

from unified_harness.schemas.episode import EpisodeInput, EpisodeResult
from .base import BenchmarkRecord, first_field, iter_jsonl
from .judges import ContainsJudge


class DeepSearchQAAdapter:
    name = "deepsearchqa"

    def __init__(self, judge: Callable[[EpisodeResult, Any], dict[str, Any]] | None = None) -> None:
        self._judge = judge or ContainsJudge()

    def load(self, path: str | Path) -> Iterable[BenchmarkRecord]:
        for index, row in enumerate(iter_jsonl(path)):
            sample_id = str(first_field(row, ("id", "sample_id"), required=False) or index)
            query = str(first_field(row, ("question", "query", "prompt")))
            answer = first_field(row, ("answer", "answers", "reference", "gold"))
            metadata = {"benchmark": self.name, **(row.get("metadata") or {})}
            metadata["benchmark_protocol"] = "raw-problem-no-answer-type"
            yield BenchmarkRecord(EpisodeInput(sample_id, query, metadata), answer)

    def judge(self, result: EpisodeResult, reference: Any) -> dict[str, Any]:
        return self._judge(result, reference)
