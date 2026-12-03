from __future__ import annotations

import json

from unified_harness.benchmarks import BrowseCompAdapter, DeepSearchQAAdapter, WideSearchAdapter
from unified_harness.schemas.episode import EpisodeResult, EpisodeStatus


def write_row(tmp_path, row):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path


def test_browsecomp_applies_official_user_format_wrapper(tmp_path):
    record = next(iter(BrowseCompAdapter().load(write_row(tmp_path, {"id": "1", "problem": "Who?", "answer": "A"}))))
    assert record.episode.query.startswith("Who?")
    assert "Exact Answer:" in record.episode.query
    assert record.episode.metadata["raw_query"] == "Who?"


def test_browsecomp_judges_only_labeled_exact_answer():
    result = EpisodeResult(
        episode_id="1",
        status=EpisodeStatus.SUCCEEDED,
        runtime_config_hash="hash",
        final_response="Explanation: evidence\nExact Answer: A\nConfidence: 90%",
        messages=[],
    )
    judgment = BrowseCompAdapter().judge(result, "A")
    assert judgment == {"score": 1.0, "matched": True, "parsed_label": True}


def test_deepsearchqa_keeps_raw_problem(tmp_path):
    record = next(iter(DeepSearchQAAdapter().load(write_row(tmp_path, {"id": "1", "question": "List all", "answer": ["A"]}))))
    assert record.episode.query == "List all"
    assert record.episode.metadata["benchmark_protocol"] == "raw-problem-no-answer-type"


def test_widesearch_keeps_raw_query(tmp_path):
    record = next(iter(WideSearchAdapter().load(write_row(tmp_path, {"id": "1", "query": "Make table", "answer": ["A"]}))))
    assert record.episode.query == "Make table"
    assert record.episode.metadata["benchmark_protocol"] == "raw-query"


def test_widesearch_accepts_official_unscored_schema(tmp_path):
    adapter = WideSearchAdapter()
    record = next(iter(adapter.load(write_row(tmp_path, {
        "instance_id": "ws_en_001", "query": "Make table", "evaluation": "{}", "language": "en"
    }))))
    result = EpisodeResult(
        episode_id="ws_en_001", status=EpisodeStatus.SUCCEEDED,
        runtime_config_hash="hash", final_response="table", messages=[],
    )

    assert record.episode.id == "ws_en_001"
    assert record.episode.metadata["benchmark_protocol"] == "official-widesearch"
    assert adapter.judge(result, record.reference)["unscored"] is True
