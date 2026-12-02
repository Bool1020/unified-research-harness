from fake_provider import FakeProvider, raw_response
from unified_harness import EpisodeInput, MemoryEventRecorder, RuntimeConfig, ToolRegistry, run_episode
from unified_harness.runtime.config import RetryPolicy
from unified_harness.runtime.model_adapter import ProviderError


def test_retry_attempts_are_all_recorded():
    provider = FakeProvider([ProviderError("temporary"), raw_response({"role": "assistant", "content": "ok"})])
    recorder = MemoryEventRecorder()
    config = RuntimeConfig(model="fake", retry=RetryPolicy(max_attempts=2, initial_backoff_seconds=0))
    result = run_episode(EpisodeInput("retry", "q"), config, ToolRegistry(), recorder, provider)
    calls = [e for e in recorder.events if e["event_type"] == "llm_call"]
    assert result.final_response == "ok"
    assert [e["accepted"] for e in calls] == [False, True]
    assert len([e for e in recorder.events if e["event_type"] == "retry"]) == 1
