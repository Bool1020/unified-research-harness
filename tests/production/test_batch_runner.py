from __future__ import annotations

from fake_provider import raw_response
from unified_harness import EpisodeInput, JsonlEventRecorder, RuntimeConfig, ToolRegistry
from unified_harness.exporters import export_step_samples, group_events, load_events
from unified_harness.production import BatchRunner, Manifest
from unified_harness.runtime.model_adapter import normalize_provider_response


class AlwaysProvider:
    def complete(self, request_payload, *, timeout=None):
        return normalize_provider_response(raw_response({"role": "assistant", "content": "ok"}))


def test_ten_query_concurrent_batch_exports_without_duplicates(tmp_path):
    config = RuntimeConfig(model="fake")
    events_path = tmp_path / "events.jsonl"
    runner = BatchRunner(
        config=config,
        tools_factory=ToolRegistry,
        provider_factory=AlwaysProvider,
        recorder=JsonlEventRecorder(events_path),
        manifest=Manifest(tmp_path / "manifest.sqlite3"),
        workers=4,
    )
    episodes = [EpisodeInput(str(index), f"query {index}") for index in range(10)]
    assert runner.run(episodes) == {"succeeded": 10}
    # A resumed invocation does not rerun completed samples.
    assert runner.run(episodes) == {"succeeded": 10}
    grouped = group_events(load_events(events_path))
    assert len(grouped) == 10
    assert sum(len(export_step_samples(rows)[0]) for rows in grouped.values()) == 10


def test_batch_runner_streams_samples_and_async_judgments(tmp_path):
    config = RuntimeConfig(model="fake")
    samples_path = tmp_path / "prod.samples.jsonl"
    judgments_path = tmp_path / "prod.judgments.jsonl"

    runner = BatchRunner(
        config=config,
        tools_factory=ToolRegistry,
        provider_factory=AlwaysProvider,
        recorder=JsonlEventRecorder(tmp_path / "events.jsonl"),
        manifest=Manifest(tmp_path / "manifest.sqlite3"),
        workers=4,
        samples_output=samples_path,
        judge_fn=lambda job, result: {"score": 1.0 if result.final_response == "ok" else 0.0, "matched": True},
        judge_workers=2,
        judgments_output=judgments_path,
    )
    episodes = [EpisodeInput(str(index), f"query {index}") for index in range(8)]
    assert runner.run(episodes) == {"succeeded": 8}

    sample_lines = [line for line in samples_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    judgment_lines = [line for line in judgments_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(sample_lines) == 8
    assert len(judgment_lines) == 8
