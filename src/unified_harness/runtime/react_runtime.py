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
from .policy import CandidateAssessment, CandidateResolution, EpisodePolicy, NoGuidancePolicy, RuntimeSnapshot, TurnPlan
from .recorder import EventRecorder
from .tool_registry import ToolRegistry


_FALLBACK_PATTERN = re.compile(r"<\s*(tool_call|function_call|tool)\b", re.IGNORECASE)
FINALIZATION_PROMPT = (
    "This is the final model turn. Do not call tools. Using only the evidence already collected, "
    "produce the best possible final answer now. Follow the original requested output format, "
    "and state any remaining uncertainty explicitly."
)


def _tool_call_parts(call: dict[str, Any]) -> tuple[str, str, str | dict[str, Any]]:
    function = call.get("function") or {}
    return str(call.get("id") or ""), str(function.get("name") or ""), function.get("arguments", "{}")


def _result_content(result: Any) -> str:
    return result if isinstance(result, str) else json.dumps(
        result, ensure_ascii=False, separators=(",", ":"), default=str,
    )


def _validate_bootstrap(
    base_messages: list[dict[str, Any]], messages: list[dict[str, Any]],
) -> tuple[int, int, set[str]]:
    """Validate a complete assistant/tool prefix without knowing its origin."""
    if messages[: len(base_messages)] != base_messages:
        raise ValueError("policy bootstrap must preserve the runtime system/user messages exactly")
    index = len(base_messages)
    turns = 0
    tool_count = 0
    seen_ids: set[str] = set()
    while index < len(messages):
        assistant = messages[index]
        if assistant.get("role") != "assistant":
            raise ValueError("policy bootstrap may append only complete assistant/tool rounds")
        calls = assistant.get("tool_calls") or []
        if not isinstance(calls, list) or not calls:
            raise ValueError("policy bootstrap cannot copy a terminal assistant answer")
        index += 1
        expected: list[str] = []
        for call in calls:
            call_id, name, arguments = _tool_call_parts(call)
            if not call_id or not name or call_id in seen_ids or call_id in expected:
                raise ValueError("policy bootstrap contains a malformed or duplicate tool call")
            parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
            if not isinstance(parsed, dict):
                raise ValueError("policy bootstrap tool arguments must be JSON objects")
            expected.append(call_id)
        for call_id in expected:
            if index >= len(messages):
                raise ValueError("policy bootstrap ends before all tool results")
            tool_message = messages[index]
            if tool_message.get("role") != "tool" or str(tool_message.get("tool_call_id") or "") != call_id:
                raise ValueError("policy bootstrap tool results are missing or out of order")
            index += 1
            seen_ids.add(call_id)
        turns += 1
        tool_count += len(expected)
    return turns, tool_count, seen_ids


def run_episode(
    episode: EpisodeInput,
    config: RuntimeConfig,
    tools: ToolRegistry,
    recorder: EventRecorder,
    provider: ModelProvider | None = None,
    policy: EpisodePolicy | None = None,
) -> EpisodeResult:
    """Run the repository's single ReAct loop with an optional external policy."""
    if tools.version != config.tool_registry_version:
        raise ValueError(
            f"tool registry version {tools.version!r} does not match config {config.tool_registry_version!r}"
        )
    provider = provider or provider_for_config(config)
    policy = policy or NoGuidancePolicy()
    policy_identity = deepcopy(policy.identity)
    config_hash = config.config_hash
    sequence = 0
    revision = 0
    started = time.monotonic()
    base_messages: list[dict[str, Any]] = [
        {"role": "system", "content": config.system_prompt},
        {"role": "user", "content": episode.query},
    ]
    messages = deepcopy(base_messages)
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0}
    turns = 0
    tool_count = 0
    seen_tool_ids: set[str] = set()
    context = ContextManager(config.context)
    last_input_tokens: int | None = None
    last_output_tokens: int | None = None

    def emit(event_type: str, **data: Any) -> None:
        nonlocal sequence
        sequence += 1
        recorder.record(CanonicalEvent(
            event_type=event_type, episode_id=episode.id, sequence=sequence,
            context_revision=revision, runtime_config_hash=config_hash,
            data=deepcopy({**policy_identity, **data}),
        ))

    def add_usage(call_usage: dict[str, int]) -> None:
        nonlocal last_input_tokens, last_output_tokens
        for key in usage:
            usage[key] += int(call_usage.get(key, 0) or 0)
        last_input_tokens = int(call_usage.get("input_tokens", 0) or 0)
        last_output_tokens = int(call_usage.get("output_tokens", 0) or 0)

    def request_model(
        request_payload: dict[str, Any], *, kind: str, candidate_attempt: int | None = None,
    ) -> tuple[ProviderResponse, dict[str, Any]]:
        final_request = deepcopy(request_payload)
        for provider_attempt in range(1, config.retry.max_attempts + 1):
            try:
                timeout = min(config.model_timeout_seconds, max(0.001, _remaining_time(started, config)))
                response = provider.complete(deepcopy(final_request), timeout=timeout)
                add_usage(response.usage)
                return response, {
                    "call_kind": kind, "attempt": provider_attempt,
                    "candidate_attempt": candidate_attempt, "request": final_request,
                    "provider_request": response.request_payload or final_request,
                    "raw_response": response.raw_response, "response": response.message,
                    "usage": response.usage,
                    "reasoning_tokens": int(response.usage.get("reasoning_tokens", 0) or 0),
                    "finish_reason": response.finish_reason,
                }
            except Exception as exc:
                retryable = exc.retryable if isinstance(exc, ProviderError) else isinstance(exc, (TimeoutError, ConnectionError))
                emit(
                    "llm_call", call_kind=kind, attempt=provider_attempt,
                    candidate_attempt=candidate_attempt, request=final_request,
                    provider_request=None, raw_response=None, response=None, usage={}, reasoning_tokens=0,
                    finish_reason=None, accepted=False, error=f"{type(exc).__name__}: {exc}",
                    retryable=retryable,
                    provider_status_code=exc.status_code if isinstance(exc, ProviderError) else None,
                )
                if not retryable or provider_attempt >= config.retry.max_attempts:
                    raise
                delay = min(config.retry.max_backoff_seconds, config.retry.initial_backoff_seconds * (2 ** (provider_attempt - 1)))
                emit(
                    "retry", operation="llm_call", attempt=provider_attempt,
                    next_attempt=provider_attempt + 1, delay_seconds=delay, error=str(exc),
                    provider_status_code=exc.status_code if isinstance(exc, ProviderError) else None,
                )
                if delay:
                    time.sleep(min(delay, max(0.0, _remaining_time(started, config))))
        raise AssertionError("unreachable")

    def call_and_emit(request_payload: dict[str, Any], *, kind: str) -> ProviderResponse:
        response, event = request_model(request_payload, kind=kind)
        calls = response.message.get("tool_calls") or []
        content = response.message.get("content")
        accepted = not (
            kind == "agent" and config.native_fc_only and not calls
            and isinstance(content, str) and _FALLBACK_PATTERN.search(content)
        )
        emit("llm_call", **event, accepted=accepted)
        return response

    def snapshot() -> RuntimeSnapshot:
        return RuntimeSnapshot(
            episode=episode, messages=deepcopy(messages), turns=turns,
            tool_calls=tool_count, usage=dict(usage), tools=deepcopy(tools.schemas()),
        )

    def finish(status: EpisodeStatus, final: str | None, error: str | None = None) -> EpisodeResult:
        metadata = deepcopy(episode.metadata)
        if policy_identity:
            metadata["experiment"] = deepcopy(policy_identity)
        result = EpisodeResult(
            episode_id=episode.id, status=status, runtime_config_hash=config_hash,
            final_response=final, messages=deepcopy(messages), usage=dict(usage),
            turns=turns, tool_calls=tool_count, context_revision=revision,
            error=error, metadata=metadata,
        )
        emit(
            "episode_finished" if status == EpisodeStatus.SUCCEEDED else "episode_failed",
            status=status.value, result=result.to_dict(), error=error,
        )
        return result

    try:
        emit("episode_started", episode={"id": episode.id, "query": episode.query, "metadata": episode.metadata})
        bootstrap = policy.bootstrap(episode, deepcopy(base_messages), deepcopy(tools.schemas()))
        copied_turns, copied_tools, copied_ids = _validate_bootstrap(base_messages, bootstrap.messages)
        if copied_turns != bootstrap.copied_turns or copied_tools != bootstrap.copied_tool_calls:
            raise ValueError("policy bootstrap declared counts do not match its messages")
        messages = deepcopy(bootstrap.messages)
        turns, tool_count, seen_tool_ids = copied_turns, copied_tools, copied_ids
        emit(
            "policy_bootstrap", copied_turns=copied_turns, copied_tool_calls=copied_tools,
            audit=bootstrap.audit, messages=messages,
        )

        while turns < config.max_turns:
            if _remaining_time(started, config) <= 0:
                emit("budget_exhausted", budget="time", limit=config.time_budget_seconds)
                return finish(EpisodeStatus.BUDGET_EXHAUSTED, None, "time budget exhausted")
            if config.max_total_tokens is not None and usage["total_tokens"] >= config.max_total_tokens:
                emit("budget_exhausted", budget="tokens", limit=config.max_total_tokens)
                return finish(EpisodeStatus.BUDGET_EXHAUSTED, None, "token budget exhausted")

            if context.should_compact(last_input_tokens, last_output_tokens):
                trigger_input_tokens = last_input_tokens
                trigger_output_tokens = last_output_tokens
                trigger_measured_tokens = int(trigger_input_tokens or 0) + int(trigger_output_tokens or 0)
                try:
                    summary_request, recent = context.build_summary_request(messages, config.model)
                except ValueError:
                    summary_request = None
                if summary_request is not None:
                    pre_messages = deepcopy(messages)
                    summary_response = call_and_emit(summary_request, kind="compaction")
                    summary_text = str(summary_response.message.get("content") or "").strip()
                    if summary_response.message.get("tool_calls") or not summary_text:
                        emit(
                            "context_revision", status="failed", pre_messages=pre_messages,
                            summary_request=summary_request, summary_response=summary_response.raw_response,
                            post_messages=pre_messages, error="invalid compaction response",
                            trigger_source="api_usage_input_plus_output",
                            trigger_input_tokens=trigger_input_tokens,
                            trigger_output_tokens=trigger_output_tokens,
                            trigger_measured_tokens=trigger_measured_tokens,
                            trigger_threshold_tokens=config.context.compact_trigger_tokens,
                        )
                    else:
                        messages = context.apply_summary(pre_messages, recent, summary_text)
                        revision += 1
                        emit(
                            "context_revision", status="ok", pre_messages=pre_messages,
                            summary_request=summary_request, summary_response=summary_response.raw_response,
                            post_messages=messages, revision=revision,
                            trigger_source="api_usage_input_plus_output",
                            trigger_input_tokens=trigger_input_tokens,
                            trigger_output_tokens=trigger_output_tokens,
                            trigger_measured_tokens=trigger_measured_tokens,
                            trigger_threshold_tokens=config.context.compact_trigger_tokens,
                        )

            force_finalize = turns == config.max_turns - 1 or tool_count >= config.max_tool_calls
            canonical_before = deepcopy(messages)
            if force_finalize:
                finalization_message = {"role": "user", "content": FINALIZATION_PROMPT}
                messages.append(finalization_message)
                canonical_before = deepcopy(messages)
                emit(
                    "finalization_started",
                    reason="turn_budget" if turns == config.max_turns - 1 else "tool_budget",
                    message=finalization_message, turns_used=turns, tool_calls_used=tool_count,
                )
                response, call_event = request_model(
                    _request_payload(config, messages, [], "none", False), kind="agent",
                )
                final_content = response.message.get("content")
                final_calls = response.message.get("tool_calls") or []
                final_accepted = not (
                    config.native_fc_only and not final_calls and isinstance(final_content, str)
                    and _FALLBACK_PATTERN.search(final_content)
                )
                emit(
                    "llm_call", **call_event, accepted=final_accepted, canonical_messages=canonical_before,
                    transient_messages=[], training_eligible=True, quality_warning=False,
                )
            else:
                plan = policy.prepare_turn(snapshot())
                emit("policy_turn_planned", audit=plan.audit, max_candidates=plan.max_candidates)
                if plan.force_fallback:
                    resolution = CandidateResolution(None, fallback=True, audit={"reason": plan.fallback_reason})
                    fallback_audit = policy.activate_fallback(snapshot(), resolution)
                    emit("guidance_fallback", reason=plan.fallback_reason, audit=fallback_audit)
                    plan = TurnPlan()

                candidates: list[tuple[ProviderResponse, dict[str, Any], CandidateAssessment, list[dict[str, Any]]]] = []
                selected_index: int | None = None
                for candidate_attempt in range(1, plan.max_candidates + 1):
                    transient = deepcopy(plan.transient_messages)
                    if candidate_attempt > 1:
                        transient.extend(deepcopy(plan.retry_transient_messages))
                    request_messages = deepcopy(messages) + transient
                    request_tools = deepcopy(plan.tools_override) if plan.tools_override is not None else tools.schemas()
                    request_tool_choice = plan.tool_choice_override or config.tool_choice
                    request_parallel = plan.parallel_tool_calls_override if plan.parallel_tool_calls_override is not None else config.parallel_tool_calls
                    response, call_event = request_model(
                        _request_payload(config, request_messages, request_tools, request_tool_choice, request_parallel),
                        kind="agent", candidate_attempt=candidate_attempt,
                    )
                    assessment = policy.assess_candidate(snapshot(), plan, deepcopy(response.message), candidate_attempt)
                    calls = response.message.get("tool_calls") or []
                    content = response.message.get("content")
                    if config.native_fc_only and not calls and isinstance(content, str) and _FALLBACK_PATTERN.search(content):
                        assessment = CandidateAssessment(
                            safe=False, training_eligible=False, accept_immediately=False,
                            quality_score=assessment.quality_score, quality_warning=True,
                            audit={**assessment.audit, "runtime_rejection": "text_or_xml_tool_fallback"},
                        )
                    candidates.append((response, call_event, assessment, transient))
                    if assessment.accept_immediately:
                        selected_index = len(candidates) - 1
                        break

                resolution = CandidateResolution(selected_index) if selected_index is not None else policy.resolve_candidates([row[2] for row in candidates])
                if resolution.fallback:
                    for _, event, assessment, transient in candidates:
                        emit(
                            "llm_call", **event, accepted=False, canonical_messages=canonical_before,
                            transient_messages=transient, training_eligible=False,
                            quality_warning=assessment.quality_warning, candidate_assessment=assessment.audit,
                            turn_plan_audit=plan.audit,
                        )
                    fallback_audit = policy.activate_fallback(snapshot(), resolution)
                    emit("guidance_fallback", audit=fallback_audit, resolution=resolution.audit)
                    response, call_event = request_model(
                        _request_payload(config, messages, tools.schemas(), config.tool_choice, config.parallel_tool_calls),
                        kind="agent", candidate_attempt=0,
                    )
                    baseline_content = response.message.get("content")
                    baseline_calls = response.message.get("tool_calls") or []
                    baseline_accepted = not (
                        config.native_fc_only and not baseline_calls and isinstance(baseline_content, str)
                        and _FALLBACK_PATTERN.search(baseline_content)
                    )
                    emit(
                        "llm_call", **call_event, accepted=baseline_accepted, canonical_messages=canonical_before,
                        transient_messages=[], training_eligible=True, quality_warning=False,
                        fallback_baseline=True, turn_plan_audit=plan.audit,
                    )
                else:
                    if resolution.selected_index is None or not 0 <= resolution.selected_index < len(candidates):
                        raise ValueError("policy returned an invalid candidate selection")
                    response = candidates[resolution.selected_index][0]
                    for index, (_, event, assessment, transient) in enumerate(candidates):
                        accepted = index == resolution.selected_index and assessment.safe
                        emit(
                            "llm_call", **event, accepted=accepted, canonical_messages=canonical_before,
                            transient_messages=transient,
                            training_eligible=assessment.training_eligible if accepted else False,
                            quality_warning=assessment.quality_warning,
                            candidate_assessment=assessment.audit,
                            candidate_resolution=resolution.audit if accepted else {},
                            turn_plan_audit=plan.audit,
                        )

            turns += 1
            assistant = deepcopy(response.message)
            calls = assistant.get("tool_calls") or []
            content = assistant.get("content")
            if config.native_fc_only and not calls and isinstance(content, str) and _FALLBACK_PATTERN.search(content):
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
                emit(
                    "tool_finished", tool_call_id=call_id, tool_name=name,
                    status="error" if tool_error else "ok", result=result_content,
                    message=tool_message, error=tool_error,
                )

        emit("budget_exhausted", budget="turns", limit=config.max_turns)
        return finish(EpisodeStatus.BUDGET_EXHAUSTED, None, "turn budget exhausted")
    except Exception as exc:
        return finish(EpisodeStatus.FAILED, None, f"{type(exc).__name__}: {exc}")


def _request_payload(
    config: RuntimeConfig, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
    tool_choice: str, parallel_tool_calls: bool,
) -> dict[str, Any]:
    payload = {
        "model": config.model, "messages": deepcopy(messages),
        "temperature": config.temperature, "top_p": config.top_p,
        "max_tokens": config.max_output_tokens,
        **deepcopy(config.extra_body),
    }
    if tools:
        payload.update(tools=deepcopy(tools), tool_choice=tool_choice, parallel_tool_calls=parallel_tool_calls)
    else:
        # 无工具请求直接省略工具相关字段，避免触发 OpenAI/vLLM 的空 tools 参数校验 400
        payload.pop("tools", None)
        payload.pop("tool_choice", None)
        payload.pop("parallel_tool_calls", None)
    return payload


def _remaining_time(started: float, config: RuntimeConfig) -> float:
    return config.time_budget_seconds - (time.monotonic() - started)
