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
