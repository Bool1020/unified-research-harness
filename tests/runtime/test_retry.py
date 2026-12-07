import subprocess
from urllib import error

import pytest

from fake_provider import FakeProvider, raw_response
from unified_harness import EpisodeInput, MemoryEventRecorder, RuntimeConfig, Tool, ToolRegistry, run_episode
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


def test_tool_execute_retries_429_5xx_and_timeout_with_exponential_backoff():
    attempts = {"count": 0}
    sleeps: list[float] = []
    retry_events: list[dict] = []

    def flaky(query: str):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise error.HTTPError("https://api.test", 429, "Too Many Requests", {}, None)
        if attempts["count"] == 2:
            raise TimeoutError("read timed out")
        return {"ok": query}

    registry = ToolRegistry(
        [Tool("search", "search", {"type": "object"}, flaky)],
        retry=RetryPolicy(max_attempts=3, initial_backoff_seconds=0.5, max_backoff_seconds=8.0),
    )
    result = registry.execute(
        "search",
        {"query": "hello"},
        on_retry=retry_events.append,
        sleep=sleeps.append,
    )

    assert result == {"ok": "hello"}
    assert attempts["count"] == 3
    assert sleeps == [0.5, 1.0]
    assert [event["status_code"] for event in retry_events] == [429, None]


@pytest.mark.parametrize("exc", [
    error.HTTPError("https://api.test", 400, "Bad Request", {}, None),
    error.HTTPError("https://api.test", 401, "Unauthorized", {}, None),
    ValueError("invalid argument"),
    subprocess.TimeoutExpired(cmd="python", timeout=5),
])
def test_tool_execute_does_not_retry_non_retryable_errors(exc):
    attempts = {"count": 0}

    def fail():
        attempts["count"] += 1
        raise exc

    registry = ToolRegistry(
        [Tool("bad", "bad", {"type": "object"}, fail)],
        retry=RetryPolicy(max_attempts=3, initial_backoff_seconds=0.0, max_backoff_seconds=0.0),
    )
    with pytest.raises(type(exc)):
        registry.execute("bad", {}, sleep=lambda _: None)
    assert attempts["count"] == 1


def test_runtime_records_tool_retry_events_and_recovers():
    attempts = {"count": 0}

    def flaky(value: str):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise error.HTTPError("https://api.test", 503, "Service Unavailable", {}, None)
        return {"recovered": value}

    call = {"id": "c1", "type": "function", "function": {"name": "flaky", "arguments": '{"value":"ok"}'}}
    provider = FakeProvider([
        raw_response({"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls"),
        raw_response({"role": "assistant", "content": "final", "tool_calls": []}),
    ])
    registry = ToolRegistry([Tool("flaky", "flaky", {"type": "object"}, flaky)])
    recorder = MemoryEventRecorder()
    cfg = RuntimeConfig(
        model="fake",
        retry=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0, max_backoff_seconds=0.0),
        tool_retry=RetryPolicy(max_attempts=3, initial_backoff_seconds=0.0, max_backoff_seconds=0.0),
    )

    result = run_episode(EpisodeInput("tool-retry", "q"), cfg, registry, recorder, provider)

    assert result.status.value == "succeeded"
    assert result.final_response == "final"
    retries = [e for e in recorder.events if e["event_type"] == "retry" and e.get("operation") == "tool_call"]
    assert len(retries) == 1
    assert retries[0]["tool_call_id"] == "c1"
    assert retries[0]["status_code"] == 503
    finished = next(e for e in recorder.events if e["event_type"] == "tool_finished")
    assert finished["status"] == "ok"
