from __future__ import annotations

from copy import deepcopy
import json
import re
import time
from typing import Any

from unified_harness.schemas.episode import EpisodeInput, EpisodeResult, EpisodeStatus

from .config import RetryPolicy, RuntimeConfig
from .context_manager import ContextManager, InsufficientHistoryError
from .model_adapter import ModelProvider, ProviderError, ProviderResponse, provider_for_config
from .policy import CandidateAssessment, CandidateResolution, EpisodePolicy, NoGuidancePolicy, RuntimeSnapshot, TurnPlan
from .recorder import COMPACT_TRAJECTORY_SCHEMA_VERSION, EventRecorder, extract_resume_state, is_compact_trajectory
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


def _validate_saved_context_resume(
    base_messages: list[dict[str, Any]], messages: list[dict[str, Any]],
) -> tuple[int, int, set[str]]:
    """Validate a compacted saved context without reintroducing a forced final answer."""
    if messages[: len(base_messages)] != base_messages:
        raise ValueError("saved context resume must preserve the runtime system/user messages exactly")
    index = len(base_messages)
    if index < len(messages) and messages[index].get("role") == "user":
        summary = str(messages[index].get("content") or "")
        if not summary.startswith("Runtime memory summary from earlier turns."):
            raise ValueError("saved context resume may append only a runtime memory summary before tool rounds")
        index += 1
    if any(str(message.get("content") or "") == FINALIZATION_PROMPT for message in messages[index:]):
        raise ValueError("saved context resume contains the forced-finalization prompt")
    synthetic_base = messages[:index]
    return _validate_bootstrap(synthetic_base, messages)


def run_episode(
    episode: EpisodeInput,
    config: RuntimeConfig,
    tools: ToolRegistry,
    recorder: EventRecorder,
    provider: ModelProvider | None = None,
    policy: EpisodePolicy | None = None,
    *,
    compaction_provider: ModelProvider | None = None,
    resume_state: dict[str, Any] | None = None,
    pause_after_tool_round: bool = False,
) -> EpisodeResult:
    """执行单轨 ReAct 循环并直接落盘单条去重后的精简轨迹。"""
    provider = provider or provider_for_config(config)
    resolved_compaction = config.resolved_compaction_config()
    if compaction_provider is not None:
        active_compaction_provider = compaction_provider
    elif config.uses_separate_compaction_provider:
        active_compaction_provider = provider_for_config(resolved_compaction)
    else:
        active_compaction_provider = provider
    policy = policy or NoGuidancePolicy()
    policy_identity = deepcopy(policy.identity)
    config_hash = config.config_hash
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

    completed_segments: list[dict[str, Any]] = []
    active_compaction: dict[str, Any] | None = None
    recorded_steps: list[dict[str, Any]] = []
    recorded_tools: list[dict[str, Any]] = []
    other_events: list[dict[str, Any]] = []
    resumed_meta: dict[str, Any] | None = None

    def add_usage(call_usage: dict[str, int], *, track_context_window: bool) -> None:
        nonlocal last_input_tokens, last_output_tokens
        for key in usage:
            usage[key] += int(call_usage.get(key, 0) or 0)
        if track_context_window:
            last_input_tokens = int(call_usage.get("input_tokens", 0) or 0)
            last_output_tokens = int(call_usage.get("output_tokens", 0) or 0)

    def request_model(
        request_payload: dict[str, Any],
        *,
        kind: str,
        candidate_attempt: int | None = None,
        active_provider: ModelProvider | None = None,
        retry_policy: RetryPolicy | None = None,
        timeout_limit: float | None = None,
    ) -> tuple[ProviderResponse, dict[str, Any]]:
        target_provider = active_provider or provider
        effective_retry = retry_policy or config.retry
        effective_timeout_limit = timeout_limit if timeout_limit is not None else config.model_timeout_seconds
        for provider_attempt in range(1, effective_retry.max_attempts + 1):
            try:
                rem = _remaining_time(started, config)
                # 当模型单次超时与总时长预算均为 None 时不限制单次请求超时
                if effective_timeout_limit is None and rem is None:
                    timeout = None
                elif effective_timeout_limit is None:
                    timeout = max(0.001, float(rem))
                elif rem is None:
                    timeout = effective_timeout_limit
                else:
                    timeout = min(effective_timeout_limit, max(0.001, rem))
                response = target_provider.complete(deepcopy(request_payload), timeout=timeout)
                add_usage(response.usage, track_context_window=(kind == "agent"))
                req_tools = request_payload.get("tools")
                req_params = {k: deepcopy(v) for k, v in request_payload.items() if k not in ("messages", "tools")}
                req_params["has_tools"] = bool(req_tools)
                wire = response.request_payload
                if isinstance(wire, dict) and "reasoning" in wire and "reasoning" not in req_params:
                    req_params["reasoning"] = deepcopy(wire["reasoning"])
                raw_resp = response.raw_response
                resp_id = str(raw_resp["id"]) if isinstance(raw_resp, dict) and raw_resp.get("id") else None
                return response, {
                    "attempt": provider_attempt,
                    "candidate_attempt": candidate_attempt,
                    "request_params": req_params,
                    "req_tools": deepcopy(req_tools) if isinstance(req_tools, list) and req_tools else None,
                    "response": deepcopy(response.message),
                    "response_id": resp_id,
                    "usage": dict(response.usage),
                    "reasoning_tokens": int(response.usage.get("reasoning_tokens", 0) or 0),
                    "finish_reason": response.finish_reason,
                }
            except Exception as exc:
                retryable = exc.retryable if isinstance(exc, ProviderError) else isinstance(exc, (TimeoutError, ConnectionError))
                if not retryable or provider_attempt >= effective_retry.max_attempts:
                    raise
                delay = min(effective_retry.max_backoff_seconds, effective_retry.initial_backoff_seconds * (2 ** (provider_attempt - 1)))
                if delay:
                    rem_sleep = _remaining_time(started, config)
                    time.sleep(delay if rem_sleep is None else min(delay, max(0.0, rem_sleep)))
        raise AssertionError("unreachable")

    def record_step(
        call_meta: dict[str, Any], *, input_msg_end: int, accepted: bool,
        transient_messages: list[dict[str, Any]], training_eligible: bool = True,
        quality_warning: bool = False, **extra: Any,
    ) -> None:
        nonlocal recorded_tools
        req_tools = call_meta.get("req_tools")
        if req_tools and not recorded_tools:
            recorded_tools = deepcopy(req_tools)
        step: dict[str, Any] = {
            "sequence": len(recorded_steps) + 1, "context_revision": revision, "call_kind": "agent",
            "attempt": call_meta["attempt"], "candidate_attempt": call_meta["candidate_attempt"],
            "accepted": accepted, "segment_idx": len(completed_segments), "input_msg_end": input_msg_end,
            "request_params": call_meta["request_params"], "transient_messages": deepcopy(transient_messages),
            "usage": call_meta["usage"], "reasoning_tokens": call_meta["reasoning_tokens"],
            "finish_reason": call_meta["finish_reason"], "response_id": call_meta["response_id"],
            "training_eligible": training_eligible, "quality_warning": quality_warning,
            "_resp": call_meta["response"],
        }
        if req_tools and req_tools != recorded_tools:
            step["tools_override"] = deepcopy(req_tools)
        step.update({k: deepcopy(v) for k, v in {**policy_identity, **extra}.items() if v})
        recorded_steps.append(step)

    def snapshot() -> RuntimeSnapshot:
        return RuntimeSnapshot(
            episode=episode, messages=deepcopy(messages), turns=turns,
            tool_calls=tool_count, usage=dict(usage), tools=deepcopy(tools.schemas()),
            remaining_seconds=(
                None if config.time_budget_seconds is None else
                max(0.0, config.time_budget_seconds - config.finalization_reserve_seconds - (time.monotonic() - started))
            ),
        )

    def finish(status: EpisodeStatus, final: str | None, error: str | None = None) -> EpisodeResult:
        metadata = {**deepcopy(episode.metadata), **({"experiment": deepcopy(policy_identity)} if policy_identity else {})}
        result = EpisodeResult(
            episode_id=episode.id, status=status, runtime_config_hash=config_hash,
            final_response=final, messages=deepcopy(messages), usage=dict(usage),
            turns=turns, tool_calls=tool_count, context_revision=revision, error=error, metadata=metadata,
        )
        all_segments = completed_segments + [{"context_revision": revision, "messages": deepcopy(messages), "compaction": active_compaction}]
        finalized_steps: list[dict[str, Any]] = []
        for idx, st in enumerate(recorded_steps, start=1):
            step_copy = {**st, "sequence": idx}
            resp = step_copy.pop("_resp", None)
            if "response_msg_idx" not in step_copy and "response_inline" not in step_copy:
                s_idx, in_end = step_copy.get("segment_idx", 0), step_copy.get("input_msg_end", 0)
                seg_msgs = all_segments[s_idx]["messages"] if 0 <= s_idx < len(all_segments) else []
                if step_copy.get("accepted") and in_end < len(seg_msgs) and seg_msgs[in_end] == resp:
                    step_copy["response_msg_idx"] = in_end
                elif resp is not None:
                    step_copy["response_inline"] = resp
            finalized_steps.append(step_copy)

        recorder.record({
            "schema_version": COMPACT_TRAJECTORY_SCHEMA_VERSION, "episode_id": episode.id,
            "runtime_config_hash": config_hash, "status": status.value, "error": error,
            "started": {"sequence": 1, "context_revision": 0, "episode": {"id": episode.id, "query": episode.query, "metadata": deepcopy(episode.metadata)}},
            "resumed": resumed_meta, "tools": recorded_tools, "segments": all_segments,
            "steps": finalized_steps, "other_events": other_events,
            "terminal": {
                "event_type": {EpisodeStatus.SUCCEEDED: "episode_finished", EpisodeStatus.PAUSED: "episode_paused"}.get(status, "episode_failed"),
                "status": status.value, "error": error, "turns": turns, "tool_calls": tool_count,
                "context_revision": revision, "usage": dict(usage), "final_response": final,
                "metadata": deepcopy(metadata), "result_segment_idx": len(all_segments) - 1, "result_msg_end": len(messages),
            },
        })
        return result

    try:
        resolved_resume = extract_resume_state(resume_state) if is_compact_trajectory(resume_state) else resume_state
        if resolved_resume is not None:
            messages = deepcopy(resolved_resume["messages"])
            turns, tool_count = int(resolved_resume.get("turns", 0)), int(resolved_resume.get("tool_count", 0))
            seen_tool_ids = {str(item) for item in (resolved_resume.get("seen_tool_ids") or [])}
            revision = int(resolved_resume.get("revision", 0))
            for key in usage:
                usage[key] = int((resolved_resume.get("usage") or {}).get(key, 0) or 0)
            last_input_tokens, last_output_tokens = resolved_resume.get("last_input_tokens"), resolved_resume.get("last_output_tokens")
            completed_segments = deepcopy(resolved_resume.get("prior_segments") or [])
            active_compaction = deepcopy(resolved_resume.get("active_compaction"))
            recorded_steps = deepcopy(resolved_resume.get("prior_steps") or [])
            recorded_tools = deepcopy(resolved_resume.get("prior_tools") or [])
            other_events = deepcopy(resolved_resume.get("prior_other_events") or [])
            if hasattr(policy, "restore_history"):
                policy.restore_history(recorded_steps, other_events)
            resumed_meta = {"resumed_turns": turns, "resumed_tool_calls": tool_count, "resumed_revision": revision, "message_count": len(messages)}
        else:
            bootstrap = policy.bootstrap(episode, deepcopy(base_messages), deepcopy(tools.schemas()))
            if bootstrap.validation_mode == "assistant_tool_prefix":
                observed_turns, observed_tools, copied_ids = _validate_bootstrap(base_messages, bootstrap.messages)
                if observed_turns != bootstrap.copied_turns or observed_tools != bootstrap.copied_tool_calls:
                    raise ValueError("policy bootstrap declared counts do not match its messages")
            elif bootstrap.validation_mode == "saved_context_resume":
                observed_turns, observed_tools, copied_ids = _validate_saved_context_resume(
                    base_messages, bootstrap.messages,
                )
                if bootstrap.copied_turns < observed_turns or bootstrap.copied_tool_calls < observed_tools:
                    raise ValueError("saved context cumulative counts are smaller than its retained messages")
            else:
                raise ValueError(f"unsupported bootstrap validation mode: {bootstrap.validation_mode}")
            copied_turns = bootstrap.copied_turns
            copied_tools = bootstrap.copied_tool_calls
            messages = deepcopy(bootstrap.messages)
            turns, tool_count, seen_tool_ids = copied_turns, copied_tools, copied_ids
            revision = bootstrap.copied_context_revision
            last_input_tokens = bootstrap.copied_last_input_tokens
            last_output_tokens = bootstrap.copied_last_output_tokens
            for key in usage:
                usage[key] = int(bootstrap.copied_usage.get(key, 0) or 0)
            if copied_turns > 0 or bootstrap.audit:
                other_events.append({
                    "event_type": "policy_bootstrap",
                    "copied_turns": copied_turns,
                    "validation_mode": bootstrap.validation_mode,
                    "copied_usage": dict(usage),
                    "copied_last_input_tokens": last_input_tokens,
                    "copied_last_output_tokens": last_output_tokens,
                    "copied_context_revision": revision,
                    "copied_tool_calls": copied_tools,
                    "audit": deepcopy(bootstrap.audit),
                    "segment_idx": 0,
                    "msg_end": len(messages),
                })

        while turns < config.max_turns:
            loop_rem = _remaining_time(started, config)
            if loop_rem is not None and loop_rem <= 0:
                other_events.append({"event_type": "budget_exhausted", "budget": "time", "limit": config.time_budget_seconds})
                return finish(EpisodeStatus.BUDGET_EXHAUSTED, None, "time budget exhausted")
            if config.max_total_tokens is not None and usage["total_tokens"] >= config.max_total_tokens:
                other_events.append({"event_type": "budget_exhausted", "budget": "tokens", "limit": config.max_total_tokens})
                return finish(EpisodeStatus.BUDGET_EXHAUSTED, None, "token budget exhausted")

            if context.should_compact(last_input_tokens, last_output_tokens):
                trigger_input_tokens = last_input_tokens
                trigger_output_tokens = last_output_tokens
                trigger_measured_tokens = int(trigger_input_tokens or 0) + int(trigger_output_tokens or 0)
                try:
                    summary_request, recent = context.build_summary_request(
                        messages, config.model, compaction_config=resolved_compaction,
                    )
                except InsufficientHistoryError:
                    summary_request = None
                if summary_request is not None:
                    pre_messages = deepcopy(messages)
                    summary_response, summary_meta = request_model(
                        summary_request,
                        kind="compaction",
                        active_provider=active_compaction_provider,
                        retry_policy=resolved_compaction.retry,
                        timeout_limit=resolved_compaction.timeout_seconds,
                    )
                    summary_text = str(summary_response.message.get("content") or "").strip()
                    valid_summary = bool(
                        summary_text and not summary_response.message.get("tool_calls")
                        and summary_response.finish_reason != "length"
                    )
                    record_step(
                        summary_meta, call_kind="compaction", input_msg_end=len(pre_messages),
                        summary_messages=summary_request["messages"], transient_messages=[],
                        accepted=valid_summary, training_eligible=valid_summary,
                        quality_warning=not valid_summary,
                    )
                    if valid_summary:
                        completed_segments.append({
                            "context_revision": revision,
                            "messages": pre_messages,
                            "compaction": active_compaction,
                        })
                        messages = context.apply_summary(pre_messages, recent, summary_text)
                        revision += 1
                        last_input_tokens = None
                        last_output_tokens = None
                        active_compaction = {
                            "status": "ok",
                            "revision": revision,
                            "compaction_model": resolved_compaction.model,
                            "trigger_source": "api_usage_input_plus_output",
                            "trigger_input_tokens": trigger_input_tokens,
                            "trigger_output_tokens": trigger_output_tokens,
                            "trigger_measured_tokens": trigger_measured_tokens,
                            "trigger_threshold_tokens": config.context.compact_trigger_tokens,
                            "pre_msg_end": len(pre_messages),
                            "post_msg_end": len(messages),
                        }

            remaining_time = _remaining_time(started, config)
            if remaining_time is not None and remaining_time <= 0:
                other_events.append({"event_type": "budget_exhausted", "budget": "time", "limit": config.time_budget_seconds})
                return finish(EpisodeStatus.BUDGET_EXHAUSTED, None, "time budget exhausted")
            time_finalize = (
                remaining_time is not None
                and config.finalization_reserve_seconds > 0
                and remaining_time <= config.finalization_reserve_seconds
            )
            tool_limit_reached = config.max_tool_calls is not None and tool_count >= config.max_tool_calls
            if pause_after_tool_round and (tool_limit_reached or time_finalize):
                return finish(EpisodeStatus.BUDGET_EXHAUSTED, None, "no budget for another tool round")
            force_finalize = not pause_after_tool_round and (turns == config.max_turns - 1 or tool_limit_reached or time_finalize)
            input_end = len(messages)
            if force_finalize:
                finalization_message = {"role": "user", "content": FINALIZATION_PROMPT}
                messages.append(finalization_message)
                input_end = len(messages)
                if turns == config.max_turns - 1:
                    finalization_reason = "turn_budget"
                elif tool_limit_reached:
                    finalization_reason = "tool_budget"
                else:
                    finalization_reason = "time_budget"
                other_events.append({
                    "event_type": "finalization_started",
                    "reason": finalization_reason,
                    "remaining_time_seconds": (None if remaining_time is None else round(max(0.0, remaining_time), 3)),
                    "segment_idx": len(completed_segments),
                    "msg_idx": len(messages) - 1,
                })
                response, call_meta = request_model(
                    _request_payload(config, messages, [], "none", False), kind="agent",
                )
                final_content = response.message.get("content")
                final_calls = response.message.get("tool_calls") or []
                final_accepted = not (
                    config.native_fc_only and not final_calls and isinstance(final_content, str)
                    and _FALLBACK_PATTERN.search(final_content)
                )
                record_step(call_meta, input_msg_end=input_end, accepted=final_accepted, transient_messages=[])
            else:
                plan = policy.prepare_turn(snapshot())
                if plan.force_fallback:
                    resolution = CandidateResolution(None, fallback=True, audit={"reason": plan.fallback_reason})
                    fallback_audit = policy.activate_fallback(snapshot(), resolution)
                    other_events.append({"event_type": "guidance_fallback", "reason": plan.fallback_reason, "audit": fallback_audit})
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
                    response, call_meta = request_model(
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
                    candidates.append((response, call_meta, assessment, transient))
                    if assessment.accept_immediately:
                        selected_index = len(candidates) - 1
                        break

                resolution = CandidateResolution(selected_index) if selected_index is not None else policy.resolve_candidates([row[2] for row in candidates])
                if resolution.fallback:
                    for _, meta, assessment, transient in candidates:
                        record_step(
                            meta, input_msg_end=input_end, accepted=False, transient_messages=transient,
                            training_eligible=False, quality_warning=assessment.quality_warning,
                            candidate_assessment=assessment.audit, turn_plan_audit=plan.audit,
                        )
                    fallback_audit = policy.activate_fallback(snapshot(), resolution)
                    other_events.append({"event_type": "guidance_fallback", "audit": fallback_audit, "resolution": resolution.audit})
                    response, call_meta = request_model(
                        _request_payload(config, messages, tools.schemas(), config.tool_choice, config.parallel_tool_calls),
                        kind="agent", candidate_attempt=0,
                    )
                    baseline_content = response.message.get("content")
                    baseline_calls = response.message.get("tool_calls") or []
                    baseline_accepted = not (
                        config.native_fc_only and not baseline_calls and isinstance(baseline_content, str)
                        and _FALLBACK_PATTERN.search(baseline_content)
                    )
                    record_step(
                        call_meta, input_msg_end=input_end, accepted=baseline_accepted, transient_messages=[],
                        fallback_baseline=True, turn_plan_audit=plan.audit,
                    )
                else:
                    if resolution.selected_index is None or not 0 <= resolution.selected_index < len(candidates):
                        raise ValueError("policy returned an invalid candidate selection")
                    response = candidates[resolution.selected_index][0]
                    for index, (_, meta, assessment, transient) in enumerate(candidates):
                        accepted = index == resolution.selected_index and assessment.safe
                        record_step(
                            meta, input_msg_end=input_end, accepted=accepted, transient_messages=transient,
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
                other_events.append({"event_type": "native_fc_rejected", "reason": "text_or_xml_tool_fallback"})
                return finish(EpisodeStatus.REJECTED, None, "non-native tool-call fallback detected")
            if force_finalize and calls:
                messages.append(assistant)
                return finish(EpisodeStatus.FAILED, None, "provider returned tool calls during forced finalization")
            if force_finalize and not str(content or "").strip():
                messages.append(assistant)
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
            if config.max_tool_calls is not None and tool_count + len(parsed_calls) > config.max_tool_calls:
                other_events.append({"event_type": "budget_exhausted", "budget": "tool_calls", "limit": config.max_tool_calls})
                return finish(EpisodeStatus.BUDGET_EXHAUSTED, None, "tool-call budget exhausted")

            messages.append(assistant)
            for call_id, name, arguments in parsed_calls:
                seen_tool_ids.add(call_id)
                tool_count += 1
                try:
                    tool_remaining = _remaining_time(started, config)
                    if tool_remaining is not None and tool_remaining <= 0:
                        raise TimeoutError("episode time budget exhausted before tool execution")
                    effective_tool_timeout = (
                        config.tool_timeout_seconds
                        if tool_remaining is None
                        else min(config.tool_timeout_seconds, max(0.001, tool_remaining))
                    )
                    value = tools.execute(
                        name, arguments, timeout=effective_tool_timeout, retry=config.tool_retry,
                        sleep=lambda seconds: time.sleep(
                            seconds
                            if _remaining_time(started, config) is None
                            else min(seconds, max(0.0, float(_remaining_time(started, config) or 0.0)))
                        ),
                    )
                    result_content = _result_content(value)
                except Exception as exc:
                    tool_error = f"{type(exc).__name__}: {exc}"
                    result_content = json.dumps({"error": tool_error}, ensure_ascii=False, separators=(",", ":"))
                messages.append({"role": "tool", "tool_call_id": call_id, "content": result_content})
            if pause_after_tool_round:
                return finish(EpisodeStatus.PAUSED, None)

        other_events.append({"event_type": "budget_exhausted", "budget": "turns", "limit": config.max_turns})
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
        payload.pop("tools", None)
        payload.pop("tool_choice", None)
        payload.pop("parallel_tool_calls", None)
    return payload


def _remaining_time(started: float, config: RuntimeConfig) -> float | None:
    if config.time_budget_seconds is None:
        return None
    return config.time_budget_seconds - (time.monotonic() - started)
