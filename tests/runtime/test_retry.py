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


def test_non_retryable_provider_error_fails_immediately():
    provider = FakeProvider([
        ProviderError("bad credentials", retryable=False, status_code=401),
        raw_response({"role": "assistant", "content": "must not run"}),
    ])
    recorder = MemoryEventRecorder()
    config = RuntimeConfig(model="fake", retry=RetryPolicy(max_attempts=4, initial_backoff_seconds=0))

    result = run_episode(EpisodeInput("no-retry", "q"), config, ToolRegistry(), recorder, provider)

    calls = [event for event in recorder.events if event["event_type"] == "llm_call"]
    assert result.status.value == "failed"
    assert len(provider.requests) == 1
    assert calls[0]["retryable"] is False
    assert calls[0]["provider_status_code"] == 401
    assert not any(event["event_type"] == "retry" for event in recorder.events)


def test_model_timeout_is_capped_independently_from_episode_budget():
    class TimeoutCapturingProvider:
        def __init__(self):
            self.timeout = None

        def complete(self, request_payload, *, timeout=None):
            self.timeout = timeout
            return FakeProvider([raw_response({"role": "assistant", "content": "ok"})]).complete(request_payload)

    provider = TimeoutCapturingProvider()
    config = RuntimeConfig(model="fake", time_budget_seconds=900, model_timeout_seconds=17)

    result = run_episode(EpisodeInput("timeout", "q"), config, ToolRegistry(), MemoryEventRecorder(), provider)

    assert result.final_response == "ok"
    assert provider.timeout is not None
    assert 0 < provider.timeout <= 17
