from http.client import IncompleteRead
from urllib import error

import pytest

from fake_provider import raw_response
from unified_harness.runtime.model_adapter import (
    OpenAICompatibleProvider,
    OpenAIResponsesProvider,
    ProviderError,
    normalize_provider_response,
    normalize_responses_response,
    to_chat_completions_request,
    to_responses_request,
)


def test_reasoning_alias_is_normalized():
    response = normalize_provider_response(raw_response({"role": "assistant", "content": None, "reasoning": "r"}))
    assert response.message["reasoning_content"] == "r"
    assert "reasoning" not in response.message


def test_provider_reads_configured_api_key_environment(monkeypatch):
    monkeypatch.setenv("NEW_API_KEY", "secret-test-value")
    provider = OpenAICompatibleProvider("https://example.test/v1", api_key_env="NEW_API_KEY")
    assert provider.api_key == "secret-test-value"


def test_chat_usage_includes_reasoning_tokens():
    response = normalize_provider_response(raw_response(
        {"role": "assistant", "content": "done"}, reasoning_tokens=7
    ))
    assert response.usage["reasoning_tokens"] == 7


def test_responses_output_and_encrypted_reasoning_are_preserved_for_replay():
    output = [
        {"type": "reasoning", "id": "rs_1", "encrypted_content": "ciphertext", "summary": []},
        {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "search",
         "arguments": '{"query":"x"}', "status": "completed"},
    ]
    response = normalize_responses_response({
        "id": "resp_1", "status": "completed", "output": output,
        "usage": {"input_tokens": 11, "output_tokens": 9, "total_tokens": 20,
                  "output_tokens_details": {"reasoning_tokens": 6}},
    })

    assert response.message["response_items"] == output
    assert response.message["tool_calls"][0]["id"] == "call_1"
    assert response.usage["reasoning_tokens"] == 6

    wire = to_responses_request({
        "model": "gpt-test",
        "messages": [
            {"role": "system", "content": "research"},
            {"role": "user", "content": "question"},
            response.message,
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        ],
        "tools": [{"type": "function", "function": {
            "name": "search", "description": "search", "parameters": {"type": "object"}
        }}],
        "max_tokens": 100,
        "temperature": 0,
        "top_p": 1,
    })
    assert wire["store"] is False
    assert wire["include"] == ["reasoning.encrypted_content"]
    assert wire["input"][2:4] == output
    assert wire["input"][4] == {"type": "function_call_output", "call_id": "call_1", "output": "result"}
    assert wire["max_output_tokens"] == 100
    assert "temperature" not in wire and "top_p" not in wire


@pytest.mark.parametrize(("status_code", "retryable"), [(400, False), (401, False), (429, True), (503, True)])
def test_http_status_controls_provider_retryability(monkeypatch, status_code, retryable):
    def fail(*args, **kwargs):
        raise error.HTTPError("https://example.test", status_code, "test failure", {}, None)

    monkeypatch.setattr("unified_harness.runtime.model_adapter.request.urlopen", fail)
    provider = OpenAICompatibleProvider("https://example.test/v1", api_key="test")

    with pytest.raises(ProviderError) as caught:
        provider.complete({"model": "fake", "messages": []}, timeout=1)

    assert caught.value.status_code == status_code
    assert caught.value.retryable is retryable


@pytest.mark.parametrize("provider_class", [OpenAICompatibleProvider, OpenAIResponsesProvider])
def test_incomplete_read_is_a_retryable_provider_error(monkeypatch, provider_class):
    def fail(*args, **kwargs):
        raise IncompleteRead(b"partial", 100)

    monkeypatch.setattr("unified_harness.runtime.model_adapter.request.urlopen", fail)
    provider = provider_class("https://example.test/v1", api_key="test")

    with pytest.raises(ProviderError) as caught:
        provider.complete({"model": "fake", "messages": []}, timeout=1)

    assert caught.value.retryable is True
    assert "IncompleteRead" in str(caught.value)


def test_responses_request_omits_tool_fields_when_no_tools():
    wire = to_responses_request({
        "model": "gpt-test",
        "messages": [{"role": "user", "content": "question"}],
        "tools": [],
        "tool_choice": "none",
        "parallel_tool_calls": False,
        "max_tokens": 100,
    })
    assert "tools" not in wire
    assert "tool_choice" not in wire
    assert "parallel_tool_calls" not in wire


def test_responses_request_maps_normalized_reasoning_controls():
    wire = to_responses_request({
        "model": "gpt-test",
        "messages": [{"role": "user", "content": "summarize"}],
        "reasoning_effort": "low",
        "_harness_reasoning_summary": "auto",
        "_harness_provider_profile": "openai",
        "max_tokens": 200,
        "temperature": 0.0,
    })

    assert wire["reasoning"] == {"effort": "low", "summary": "auto"}
    assert wire["max_output_tokens"] == 200
    assert "reasoning_effort" not in wire
    assert "temperature" not in wire
    assert not any(key.startswith("_harness_") for key in wire)


def test_openai_chat_reasoning_uses_supported_token_and_sampling_fields():
    wire = to_chat_completions_request({
        "model": "gpt-test",
        "messages": [{"role": "user", "content": "summarize"}],
        "reasoning_effort": "low",
        "_harness_provider_profile": "openai",
        "max_tokens": 200,
        "temperature": 0.0,
        "top_p": 0.9,
    })

    assert wire["reasoning_effort"] == "low"
    assert wire["max_completion_tokens"] == 200
    assert "max_tokens" not in wire
    assert "temperature" not in wire
    assert "top_p" not in wire


@pytest.mark.parametrize("protocol", ["chat", "responses"])
def test_vllm_thinking_controls_map_for_both_protocols(protocol):
    request_payload = {
        "model": "qwen-test",
        "messages": [{"role": "user", "content": "summarize"}],
        "reasoning_effort": "none",
        "_harness_provider_profile": "vllm",
        "_harness_thinking_enabled": False,
        "_harness_thinking_budget_tokens": 256,
        "max_tokens": 200,
    }

    wire = (
        to_chat_completions_request(request_payload)
        if protocol == "chat"
        else to_responses_request(request_payload)
    )
    assert wire["chat_template_kwargs"] == {"enable_thinking": False}
    assert wire["thinking_token_budget"] == 256
    if protocol == "responses":
        assert wire["reasoning"]["effort"] == "none"
    else:
        assert wire["reasoning_effort"] == "none"


def test_normalized_reasoning_controls_reject_conflicting_extra_body():
    with pytest.raises(ValueError, match="conflicts"):
        to_responses_request({
            "model": "gpt-test",
            "messages": [{"role": "user", "content": "summarize"}],
            "reasoning": {"effort": "high"},
            "reasoning_effort": "low",
        })

    with pytest.raises(ValueError, match="provider_profile='vllm'"):
        to_chat_completions_request({
            "model": "gpt-test",
            "messages": [{"role": "user", "content": "summarize"}],
            "_harness_provider_profile": "openai",
            "_harness_thinking_enabled": False,
        })
