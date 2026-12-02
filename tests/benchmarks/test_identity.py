from __future__ import annotations

import pytest

from fake_provider import FakeProvider, raw_response
from unified_harness import EpisodeInput, MemoryEventRecorder, RuntimeConfig, ToolRegistry
from unified_harness.benchmarks.base import BenchmarkRecord, evaluate
from unified_harness.benchmarks.browsecomp import BrowseCompAdapter
from unified_harness.runtime.config import RetryPolicy


def test_benchmark_uses_same_runtime_hash():
    config = RuntimeConfig(model="fake", retry=RetryPolicy(max_attempts=1))
    provider = FakeProvider([raw_response({"role": "assistant", "content": "answer"})])
    report = evaluate(
        BrowseCompAdapter(), [BenchmarkRecord(EpisodeInput("b", "q"), "answer")],
        config=config, tools=ToolRegistry(), recorder=MemoryEventRecorder(), provider=provider,
        expected_config_hash=config.config_hash,
    )
    assert report.score == 1.0
    assert report.runtime_config_hash == config.config_hash


def test_benchmark_rejects_config_mismatch():
    config = RuntimeConfig(model="fake")
    with pytest.raises(ValueError, match="hashes differ"):
        evaluate(BrowseCompAdapter(), [], config=config, tools=ToolRegistry(),
                 recorder=MemoryEventRecorder(), provider=FakeProvider([]), expected_config_hash="other")
