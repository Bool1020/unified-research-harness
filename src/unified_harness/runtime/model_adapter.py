from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from http.client import IncompleteRead
import json
import os
from typing import Any, Protocol
from urllib import error, request


class ProviderError(RuntimeError):
    """A provider failure with an explicit retry classification."""

    def __init__(self, message: str, *, retryable: bool = True, status_code: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


def _http_status_is_retryable(status_code: int) -> bool:
    return status_code in {408, 409, 425, 429} or 500 <= status_code <= 599


@dataclass
class ProviderResponse:
    message: dict[str, Any]
    raw_response: dict[str, Any]
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str | None = None
    request_payload: dict[str, Any] | None = None


class ModelProvider(Protocol):
    def complete(self, request_payload: dict[str, Any], *, timeout: float | None = None) -> ProviderResponse:
        ...


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def normalize_provider_response(raw: Any) -> ProviderResponse:
    data = _jsonable(raw)
    if not isinstance(data, dict):
        raise ProviderError("provider returned a non-object response")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderError("provider response has no choices")
    choice = choices[0]
    message = deepcopy(choice.get("message") or {})
    if not isinstance(message, dict):
        raise ProviderError("provider response message is not an object")
    # DeepSeek commonly returns reasoning_content; some gateways expose reasoning.
    if "reasoning_content" not in message and message.get("reasoning") is not None:
        message["reasoning_content"] = message["reasoning"]
    message.pop("reasoning", None)
    tool_calls = message.get("tool_calls") or []
    message["tool_calls"] = [_jsonable(call) for call in tool_calls]
    message.setdefault("role", "assistant")
    message.setdefault("content", None)
    usage = data.get("usage") or {}
    token_details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
    canonical_usage = {
        "input_tokens": int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0),
        "output_tokens": int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
        "reasoning_tokens": int(token_details.get("reasoning_tokens", 0) or 0),
    }
    if not canonical_usage["total_tokens"]:
        canonical_usage["total_tokens"] = canonical_usage["input_tokens"] + canonical_usage["output_tokens"]
    return ProviderResponse(
        message=message,
        raw_response=data,
        usage=canonical_usage,
        finish_reason=choice.get("finish_reason"),
    )


def _set_compatible(mapping: dict[str, Any], key: str, value: Any, *, path: str) -> None:
    if key in mapping and mapping[key] != value:
        raise ValueError(f"{path} conflicts with the normalized compaction setting")
    mapping[key] = value


def _apply_vllm_thinking_controls(
    payload: dict[str, Any],
    *,
    thinking_enabled: bool | None,
    thinking_budget_tokens: int | None,
) -> None:
    if thinking_enabled is not None:
        raw_kwargs = payload.get("chat_template_kwargs")
        if raw_kwargs is None:
            raw_kwargs = {}
        if not isinstance(raw_kwargs, dict):
            raise ValueError("chat_template_kwargs must be an object")
        kwargs = deepcopy(raw_kwargs)
        _set_compatible(
            kwargs,
            "enable_thinking",
            thinking_enabled,
            path="extra_body.chat_template_kwargs.enable_thinking",
        )
        payload["chat_template_kwargs"] = kwargs
    if thinking_budget_tokens is not None:
        _set_compatible(
            payload,
            "thinking_token_budget",
            thinking_budget_tokens,
            path="extra_body.thinking_token_budget",
        )


def to_chat_completions_request(request_payload: dict[str, Any]) -> dict[str, Any]:
    """Lower canonical reasoning controls to a Chat Completions wire payload."""
    payload = deepcopy(request_payload)
    for message in payload.get("messages", []):
        if message.get("role") == "assistant":
            message.pop("response_items", None)
    profile = str(payload.pop("_harness_provider_profile", "generic"))
    reasoning_summary = payload.pop("_harness_reasoning_summary", None)
    thinking_enabled = payload.pop("_harness_thinking_enabled", None)
    thinking_budget_tokens = payload.pop("_harness_thinking_budget_tokens", None)
    reasoning_effort = payload.get("reasoning_effort")

    if reasoning_summary is not None:
        raise ValueError("reasoning_summary is only supported by the Responses API")
    if profile == "vllm":
        _apply_vllm_thinking_controls(
            payload,
            thinking_enabled=thinking_enabled,
            thinking_budget_tokens=thinking_budget_tokens,
        )
    elif thinking_enabled is not None or thinking_budget_tokens is not None:
        raise ValueError("thinking_enabled and thinking_budget_tokens require provider_profile='vllm'")

    # OpenAI reasoning models reject Chat's legacy max_tokens and commonly
    # reject sampling controls. Preserve legacy OpenAI-compatible behavior for
    # generic/vLLM endpoints, which may implement a different parameter set.
    if profile == "openai" and reasoning_effort is not None:
        max_tokens = payload.pop("max_tokens", None)
        if max_tokens is not None:
            _set_compatible(
                payload,
                "max_completion_tokens",
                max_tokens,
                path="extra_body.max_completion_tokens",
            )
        payload.pop("temperature", None)
        payload.pop("top_p", None)
    return payload


class OpenAICompatibleProvider:
    """Dependency-free Chat Completions client for OpenAI/vLLM/SGLang endpoints."""

    def __init__(
        self,
        endpoint: str,
        api_key: str | None = None,
        headers: dict[str, str] | None = None,
        api_key_env: str = "OPENAI_API_KEY",
    ):
        endpoint = endpoint.rstrip("/")
        self.url = endpoint if endpoint.endswith("/chat/completions") else endpoint + "/chat/completions"
        self.api_key = api_key if api_key is not None else os.getenv(api_key_env, "")
        self.headers = dict(headers or {})

    def complete(self, request_payload: dict[str, Any], *, timeout: float | None = None) -> ProviderResponse:
        wire_payload = to_chat_completions_request(request_payload)
        headers = {"Content-Type": "application/json", **self.headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        http_request = request.Request(
            self.url,
            data=json.dumps(wire_payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with request.urlopen(http_request, timeout=timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            status_code = int(exc.code)
            try:
                details = exc.read(4_000).decode("utf-8", errors="replace").strip()
            except Exception:
                details = ""
            raise ProviderError(
                f"provider request failed with HTTP {status_code}: {exc.reason}"
                + (f"; body={details}" if details else ""),
                retryable=_http_status_is_retryable(status_code),
                status_code=status_code,
            ) from exc
        except (error.URLError, TimeoutError, IncompleteRead, json.JSONDecodeError) as exc:
            raise ProviderError(f"provider request failed: {exc}", retryable=True) from exc
        response = normalize_provider_response(raw)
        response.request_payload = wire_payload
        return response


def _responses_usage(data: dict[str, Any]) -> dict[str, int]:
    usage = data.get("usage") or {}
    details = usage.get("output_tokens_details") or {}
    canonical = {
        "input_tokens": int(usage.get("input_tokens", 0) or 0),
        "output_tokens": int(usage.get("output_tokens", 0) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
        "reasoning_tokens": int(details.get("reasoning_tokens", 0) or 0),
    }
    if not canonical["total_tokens"]:
        canonical["total_tokens"] = canonical["input_tokens"] + canonical["output_tokens"]
    return canonical


def normalize_responses_response(raw: Any) -> ProviderResponse:
    """Normalize an OpenAI Responses response while retaining replayable output items."""
    data = _jsonable(raw)
    if not isinstance(data, dict):
        raise ProviderError("provider returned a non-object response")
    output = data.get("output")
    if not isinstance(output, list):
        raise ProviderError("Responses API response has no output items")

    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    summary_parts: list[str] = []
    for item in output:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "message":
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "output_text":
                    text_parts.append(str(part.get("text") or ""))
        elif item_type == "function_call":
            call_id = str(item.get("call_id") or item.get("id") or "")
            tool_calls.append({
                "id": call_id,
                "type": "function",
                "function": {
                    "name": str(item.get("name") or ""),
                    "arguments": item.get("arguments") or "{}",
                },
            })
        elif item_type == "reasoning":
            for part in item.get("summary") or []:
                if isinstance(part, dict) and part.get("text"):
                    summary_parts.append(str(part["text"]))

    message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(text_parts) or None,
        "tool_calls": tool_calls,
        # The opaque encrypted reasoning item(s), message item(s), and function
        # call item(s) must be replayed together on the next stateless request.
        "response_items": deepcopy(output),
    }
    if summary_parts:
        message["reasoning_summary"] = "\n".join(summary_parts)
    return ProviderResponse(
        message=message,
        raw_response=data,
        usage=_responses_usage(data),
        finish_reason=str(data.get("status") or "") or None,
    )


def _responses_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role == "assistant" and isinstance(message.get("response_items"), list):
            items.extend(deepcopy(message["response_items"]))
        elif role == "tool":
            items.append({
                "type": "function_call_output",
                "call_id": str(message.get("tool_call_id") or ""),
                "output": str(message.get("content") or ""),
            })
        elif role == "assistant":
            content = message.get("content")
            if content is not None:
                items.append({"role": "assistant", "content": str(content)})
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                items.append({
                    "type": "function_call",
                    "call_id": str(call.get("id") or ""),
                    "name": str(function.get("name") or ""),
                    "arguments": function.get("arguments") or "{}",
                })
        elif role in {"system", "developer", "user"}:
            items.append({"role": role, "content": str(message.get("content") or "")})
        else:
            raise ProviderError(f"cannot convert message role to Responses input: {role!r}")
    return items


def _responses_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted = []
    for tool in tools:
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            function = tool["function"]
            converted.append({
                "type": "function",
                "name": function.get("name"),
                "description": function.get("description", ""),
                "parameters": deepcopy(function.get("parameters") or {}),
            })
        else:
            converted.append(deepcopy(tool))
    return converted


def to_responses_request(request_payload: dict[str, Any]) -> dict[str, Any]:
    """Convert the harness's canonical Chat-style boundary into /responses input."""
    payload = deepcopy(request_payload)
    profile = str(payload.pop("_harness_provider_profile", "generic"))
    reasoning_summary = payload.pop("_harness_reasoning_summary", None)
    thinking_enabled = payload.pop("_harness_thinking_enabled", None)
    thinking_budget_tokens = payload.pop("_harness_thinking_budget_tokens", None)
    reasoning_effort = payload.pop("reasoning_effort", None)
    messages = payload.pop("messages", [])
    tools = payload.pop("tools", None) or []
    max_tokens = payload.pop("max_tokens", None)
    # Reasoning models commonly reject these Chat defaults. Callers can still
    # opt in by putting them under Responses-specific provider code later.
    payload.pop("temperature", None)
    payload.pop("top_p", None)
    raw_reasoning = payload.get("reasoning")
    if raw_reasoning is None:
        raw_reasoning = {}
    if not isinstance(raw_reasoning, dict):
        raise ValueError("reasoning must be an object for the Responses API")
    reasoning = deepcopy(raw_reasoning)
    if reasoning_effort is not None:
        _set_compatible(reasoning, "effort", reasoning_effort, path="extra_body.reasoning.effort")
    if reasoning_summary is not None:
        _set_compatible(reasoning, "summary", reasoning_summary, path="extra_body.reasoning.summary")
    if reasoning:
        payload["reasoning"] = reasoning
    else:
        payload.pop("reasoning", None)
    if profile == "vllm":
        _apply_vllm_thinking_controls(
            payload,
            thinking_enabled=thinking_enabled,
            thinking_budget_tokens=thinking_budget_tokens,
        )
    elif thinking_enabled is not None or thinking_budget_tokens is not None:
        raise ValueError("thinking_enabled and thinking_budget_tokens require provider_profile='vllm'")
    payload["input"] = _responses_input(messages)
    if tools:
        payload["tools"] = _responses_tools(tools)
    else:
        # 无工具请求省略 tools/tool_choice/parallel_tool_calls，避免空工具参数被服务端拒绝
        payload.pop("tool_choice", None)
        payload.pop("parallel_tool_calls", None)
    if max_tokens is not None:
        payload["max_output_tokens"] = max_tokens
    payload.setdefault("store", False)
    payload.setdefault("include", ["reasoning.encrypted_content"])
    return payload


class OpenAIResponsesProvider:
    """Dependency-free OpenAI Responses client with encrypted reasoning replay."""

    def __init__(
        self,
        endpoint: str,
        api_key: str | None = None,
        headers: dict[str, str] | None = None,
        api_key_env: str = "OPENAI_API_KEY",
    ):
        endpoint = endpoint.rstrip("/")
        self.url = endpoint if endpoint.endswith("/responses") else endpoint + "/responses"
        self.api_key = api_key if api_key is not None else os.getenv(api_key_env, "")
        self.headers = dict(headers or {})

    def complete(self, request_payload: dict[str, Any], *, timeout: float | None = None) -> ProviderResponse:
        wire_payload = to_responses_request(request_payload)
        headers = {"Content-Type": "application/json", **self.headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        http_request = request.Request(
            self.url,
            data=json.dumps(wire_payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with request.urlopen(http_request, timeout=timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            status_code = int(exc.code)
            try:
                details = exc.read(4_000).decode("utf-8", errors="replace").strip()
            except Exception:
                details = ""
            raise ProviderError(
                f"provider request failed with HTTP {status_code}: {exc.reason}"
                + (f"; body={details}" if details else ""),
                retryable=_http_status_is_retryable(status_code),
                status_code=status_code,
            ) from exc
        except (error.URLError, TimeoutError, IncompleteRead, json.JSONDecodeError) as exc:
            raise ProviderError(f"provider request failed: {exc}", retryable=True) from exc
        normalized = normalize_responses_response(raw)
        normalized.request_payload = wire_payload
        return normalized


def provider_for_config(config: Any) -> ModelProvider:
    provider_class = OpenAIResponsesProvider if config.api_protocol == "responses" else OpenAICompatibleProvider
    return provider_class(config.endpoint, api_key_env=config.api_key_env)
