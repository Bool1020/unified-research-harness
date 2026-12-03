from __future__ import annotations

from copy import deepcopy
import json
import re
import time
from typing import Any

from unified_harness.schemas.episode import EpisodeInput, EpisodeResult, EpisodeStatus
from unified_harness.schemas.events import CanonicalEvent

from .config import RuntimeConfig
from .context_manager import ContextManager
from .model_adapter import ModelProvider, ProviderError, ProviderResponse, provider_for_config
from .recorder import EventRecorder
from .tool_registry import ToolRegistry


_FALLBACK_PATTERN = re.compile(r"<\s*(tool_call|function_call|tool)\b", re.IGNORECASE)
FINALIZATION_PROMPT = (
    "This is the final model turn. Do not call tools. Using only the evidence already collected, "
    "produce the best possible final answer now. Follow the original requested output format, "
    "and state any remaining uncertainty explicitly."
)


def _tool_call_parts(call: dict[str, Any]) -> tuple[str, str, str]:
    call_id = str(call.get("id") or "")
    function = call.get("function") or {}
    return call_id, str(function.get("name") or ""), function.get("arguments", "{}")


def _result_content(result: Any) -> str:
    if isinstance(result, str):
        return result
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str)


def run_episode(
    episode: EpisodeInput,
    config: RuntimeConfig,
    tools: ToolRegistry,
    recorder: EventRecorder,
    provider: ModelProvider | None = None,
) -> EpisodeResult:
    """Run the repository's only ReAct loop.

    Production and every benchmark adapter call this function directly. Every
    request is captured at the provider boundary before history can change.
    """
    if tools.version != config.tool_registry_version:
        raise ValueError(
            f"tool registry version {tools.version!r} does not match config {config.tool_registry_version!r}"
        )
    provider = provider or provider_for_config(config)
    config_hash = config.config_hash
    sequence = 0
    revision = 0
    started = time.monotonic()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": config.system_prompt},
        {"role": "user", "content": episode.query},
    ]
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0}
    turns = 0
    tool_count = 0
    seen_tool_ids: set[str] = set()
    context = ContextManager(config.context)
    last_input_tokens: int | None = None

    def emit(event_type: str, **data: Any) -> None:
        nonlocal sequence
        sequence += 1
        recorder.record(CanonicalEvent(
            event_type=event_type,
            episode_id=episode.id,
            sequence=sequence,
            context_revision=revision,
            runtime_config_hash=config_hash,
            data=deepcopy(data),
        ))

    def add_usage(call_usage: dict[str, int]) -> None:
        nonlocal last_input_tokens
        for key in usage:
            usage[key] += int(call_usage.get(key, 0) or 0)
        last_input_tokens = int(call_usage.get("input_tokens", 0) or 0)

    def call_model(request_payload: dict[str, Any], *, kind: str) -> ProviderResponse:
        final_request = deepcopy(request_payload)
        for attempt in range(1, config.retry.max_attempts + 1):
            try:
                timeout = min(config.model_timeout_seconds, max(0.001, _remaining_time(started, config)))
                response = provider.complete(deepcopy(final_request), timeout=timeout)
                add_usage(response.usage)
                response_calls = response.message.get("tool_calls") or []
                response_content = response.message.get("content")
                accepted = not (
                    kind == "agent"
                    and config.native_fc_only
                    and not response_calls
                    and isinstance(response_content, str)
                    and _FALLBACK_PATTERN.search(response_content)
                )
                emit(
                    "llm_call",
                    call_kind=kind,
                    attempt=attempt,
                    request=final_request,
                    provider_request=response.request_payload or final_request,
                    raw_response=response.raw_response,
                    response=response.message,
                    usage=response.usage,
                    reasoning_tokens=int(response.usage.get("reasoning_tokens", 0) or 0),
                    finish_reason=response.finish_reason,
                    accepted=accepted,
                )
                return response
            except Exception as exc:
                retryable = (
                    exc.retryable if isinstance(exc, ProviderError)
                    else isinstance(exc, (TimeoutError, ConnectionError))
                )
                emit(
                    "llm_call",
                    call_kind=kind,
                    attempt=attempt,
                    request=final_request,
                    provider_request=None,
                    raw_response=None,
                    response=None,
                    usage={},
                    reasoning_tokens=0,
                    finish_reason=None,
                    accepted=False,
                    error=f"{type(exc).__name__}: {exc}",
                    retryable=retryable,
                    provider_status_code=exc.status_code if isinstance(exc, ProviderError) else None,
                )
                if not retryable or attempt >= config.retry.max_attempts:
                    raise
                delay = min(
                    config.retry.max_backoff_seconds,
                    config.retry.initial_backoff_seconds * (2 ** (attempt - 1)),
                )
                emit(
                    "retry",
                    operation="llm_call",
                    attempt=attempt,
                    next_attempt=attempt + 1,
                    delay_seconds=delay,
                    error=str(exc),
                    provider_status_code=exc.status_code if isinstance(exc, ProviderError) else None,
                )
                if delay:
                    time.sleep(min(delay, max(0.0, _remaining_time(started, config))))
        raise AssertionError("unreachable")

    def finish(status: EpisodeStatus, final: str | None, error: str | None = None) -> EpisodeResult:
        result = EpisodeResult(
            episode_id=episode.id,
            status=status,
            runtime_config_hash=config_hash,
            final_response=final,
            messages=deepcopy(messages),
            usage=dict(usage),
            turns=turns,
            tool_calls=tool_count,
            context_revision=revision,
            error=error,
            metadata=deepcopy(episode.metadata),
        )
        event_type = "episode_finished" if status == EpisodeStatus.SUCCEEDED else "episode_failed"
        emit(event_type, status=status.value, result=result.to_dict(), error=error)
        return result

    try:
        emit("episode_started", episode={"id": episode.id, "query": episode.query, "metadata": episode.metadata})
        while turns < config.max_turns:
            if _remaining_time(started, config) <= 0:
                emit("budget_exhausted", budget="time", limit=config.time_budget_seconds)
                return finish(EpisodeStatus.BUDGET_EXHAUSTED, None, "time budget exhausted")
            if config.max_total_tokens is not None and usage["total_tokens"] >= config.max_total_tokens:
                emit("budget_exhausted", budget="tokens", limit=config.max_total_tokens)
                return finish(EpisodeStatus.BUDGET_EXHAUSTED, None, "token budget exhausted")

            if context.should_compact(last_input_tokens):
                compaction_trigger_input_tokens = last_input_tokens
                try:
                    summary_request, recent = context.build_summary_request(messages, config.model)
                except ValueError:
                    summary_request = None
                if summary_request is not None:
                    pre_messages = deepcopy(messages)
                    summary_response = call_model(summary_request, kind="compaction")
                    summary_text = str(summary_response.message.get("content") or "").strip()
                    if summary_response.message.get("tool_calls") or not summary_text:
                        emit("context_revision", status="failed", pre_messages=pre_messages,
                             summary_request=summary_request, summary_response=summary_response.raw_response,
                             post_messages=pre_messages, error="invalid compaction response",
                             trigger_source="api_usage",
                             trigger_input_tokens=compaction_trigger_input_tokens,
                             trigger_threshold_tokens=config.context.compact_trigger_tokens)
                    else:
                        messages = context.apply_summary(pre_messages, recent, summary_text)
                        revision += 1
                        emit("context_revision", status="ok", pre_messages=pre_messages,
                             summary_request=summary_request, summary_response=summary_response.raw_response,
                             post_messages=messages, revision=revision,
                             trigger_source="api_usage",
                             trigger_input_tokens=compaction_trigger_input_tokens,
                             trigger_threshold_tokens=config.context.compact_trigger_tokens)

            force_finalize = turns == config.max_turns - 1 or tool_count >= config.max_tool_calls
            if force_finalize:
                finalization_message = {"role": "user", "content": FINALIZATION_PROMPT}
                messages.append(finalization_message)
                emit(
                    "finalization_started",
                    reason="turn_budget" if turns == config.max_turns - 1 else "tool_budget",
                    message=finalization_message,
                    turns_used=turns,
                    tool_calls_used=tool_count,
                )

            request_payload: dict[str, Any] = {
                "model": config.model,
                "messages": deepcopy(messages),
                "tools": [] if force_finalize else tools.schemas(),
                "tool_choice": "none" if force_finalize else config.tool_choice,
                "temperature": config.temperature,
                "top_p": config.top_p,
                "max_tokens": config.max_output_tokens,
                "parallel_tool_calls": False if force_finalize else config.parallel_tool_calls,
                **deepcopy(config.extra_body),
            }
            if force_finalize:
                # Provider-specific extra_body fields must not be able to undo
                # the runtime's final-turn safety boundary.
                request_payload.update(tools=[], tool_choice="none", parallel_tool_calls=False)
            response = call_model(request_payload, kind="agent")
            turns += 1
            assistant = deepcopy(response.message)
            calls = assistant.get("tool_calls") or []
            content = assistant.get("content")

            if config.native_fc_only and not calls and isinstance(content, str) and _FALLBACK_PATTERN.search(content):
                # Preserve the rejected reply but never reinterpret it as a call.
                messages.append(assistant)
                emit("native_fc_rejected", reason="text_or_xml_tool_fallback", response=assistant)
                return finish(EpisodeStatus.REJECTED, None, "non-native tool-call fallback detected")

            if force_finalize and calls:
                messages.append(assistant)
                emit("finalization_failed", reason="tool_calls_returned", response=assistant)
                return finish(EpisodeStatus.FAILED, None, "provider returned tool calls during forced finalization")

            if force_finalize and not str(content or "").strip():
                messages.append(assistant)
                emit("finalization_failed", reason="empty_response", response=assistant)
                return finish(EpisodeStatus.FAILED, None, "provider returned an empty forced final answer")

            if not calls:
                messages.append(assistant)
                return finish(EpisodeStatus.SUCCEEDED, str(content or ""))

            if not isinstance(calls, list):
                raise ValueError("assistant tool_calls must be a list")
            parsed_calls: list[tuple[str, str, str | dict[str, Any]]] = []
            local_ids: set[str] = set()
            for call in calls:
                call_id, name, arguments = _tool_call_parts(call)
                if not call_id or not name:
                    raise ValueError("tool call is missing id or function name")
                if call_id in seen_tool_ids or call_id in local_ids:
                    raise ValueError(f"duplicate tool_call_id: {call_id}")
                parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
                if not isinstance(parsed, dict):
                    raise ValueError(f"tool arguments for {name} must be a JSON object")
                local_ids.add(call_id)
                parsed_calls.append((call_id, name, arguments))
            if tool_count + len(parsed_calls) > config.max_tool_calls:
                emit("budget_exhausted", budget="tool_calls", limit=config.max_tool_calls)
                return finish(EpisodeStatus.BUDGET_EXHAUSTED, None, "tool-call budget exhausted")

            messages.append(assistant)
            for call_id, name, arguments in parsed_calls:
                seen_tool_ids.add(call_id)
                tool_count += 1
                emit("tool_started", tool_call_id=call_id, tool_name=name, arguments=arguments)
                tool_error = None
                try:
                    value = tools.execute(name, arguments, timeout=config.tool_timeout_seconds)
                    result_content = _result_content(value)
                except Exception as exc:
                    tool_error = f"{type(exc).__name__}: {exc}"
                    result_content = json.dumps({"error": tool_error}, ensure_ascii=False, separators=(",", ":"))
                tool_message = {"role": "tool", "tool_call_id": call_id, "content": result_content}
                messages.append(tool_message)
                emit("tool_finished", tool_call_id=call_id, tool_name=name, status="error" if tool_error else "ok",
                     result=result_content, message=tool_message, error=tool_error)

        emit("budget_exhausted", budget="turns", limit=config.max_turns)
        return finish(EpisodeStatus.BUDGET_EXHAUSTED, None, "turn budget exhausted")
    except Exception as exc:
        return finish(EpisodeStatus.FAILED, None, f"{type(exc).__name__}: {exc}")


def _remaining_time(started: float, config: RuntimeConfig) -> float:
    return config.time_budget_seconds - (time.monotonic() - started)
