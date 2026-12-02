from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable

from unified_harness.schemas.episode import EpisodeInput, EpisodeResult
from .base import BenchmarkRecord, first_field, iter_jsonl
from .judges import LabeledExactMatchJudge


BROWSECOMP_QUERY_TEMPLATE = """{question}

Your response should use exactly this format:

Explanation: <brief evidence-based explanation>
Exact Answer: <succinct final answer>
Confidence: <confidence from 0% to 100%>
"""


class BrowseCompAdapter:
    name = "browsecomp"

    def __init__(self, judge: Callable[[EpisodeResult, Any], dict[str, Any]] | None = None) -> None:
        self._judge = judge or LabeledExactMatchJudge("Exact Answer")

    def load(self, path: str | Path) -> Iterable[BenchmarkRecord]:
        for index, row in enumerate(iter_jsonl(path)):
            sample_id = str(first_field(row, ("id", "sample_id"), required=False) or index)
            raw_query = str(first_field(row, ("problem", "question", "query")))
            query = BROWSECOMP_QUERY_TEMPLATE.format(question=raw_query).strip()
            answer = first_field(row, ("answer", "reference", "gold"))
            yield BenchmarkRecord(EpisodeInput(sample_id, query, {
                "benchmark": self.name,
                "benchmark_protocol": "openai-simple-evals-query-template",
                "raw_query": raw_query,
            }), answer)

    def judge(self, result: EpisodeResult, reference: Any) -> dict[str, Any]:
        return self._judge(result, reference)
