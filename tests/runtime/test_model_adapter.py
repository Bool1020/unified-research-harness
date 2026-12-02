from fake_provider import raw_response
from unified_harness.runtime.model_adapter import (
    OpenAICompatibleProvider,
    normalize_provider_response,
    normalize_responses_response,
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
