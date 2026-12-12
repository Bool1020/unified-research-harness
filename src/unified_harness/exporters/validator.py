from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Iterable

from unified_harness.runtime.trajectory_codec import (
    deduplicate_trajectories,
    expand_compact_trajectory,
    is_compact_trajectory,
)
from unified_harness.schemas.sft import ValidationResult


_FALLBACK_MARKERS = ("<tool_call", "<function_call", "<tool ")


def normalize_episode_events(events: dict[str, Any] | Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """兼容传入单条 compact-trajectory-v1 字典、紧凑轨迹列表或标准事件列表，统一返回标准事件列表。"""
    if isinstance(events, dict):
        return expand_compact_trajectory(events) if is_compact_trajectory(events) else [events]
    rows = list(events)
    if not rows:
        return []
    compact_rows = [row for row in rows if is_compact_trajectory(row)]
    if not compact_rows:
        return rows
    raw_rows = [row for row in rows if not is_compact_trajectory(row)]
    expanded: list[dict[str, Any]] = []
    for rec in deduplicate_trajectories(compact_rows):
        expanded.extend(expand_compact_trajectory(rec))
    return expanded + raw_rows


def load_events(path: str | Path, *, deduplicate: bool = True) -> list[dict[str, Any]]:
    source = Path(path)
    compact_rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    opener = (lambda p: gzip.open(p, "rt", encoding="utf-8")) if source.suffix == ".gz" else (lambda p: p.open(encoding="utf-8"))
    with opener(source) as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"line {line_number}: event is not an object")
                if is_compact_trajectory(row):
                    compact_rows.append(row)
                else:
                    raw_rows.append(row)
    if compact_rows:
        selected = deduplicate_trajectories(compact_rows) if deduplicate else compact_rows
        expanded: list[dict[str, Any]] = []
        for rec in selected:
            expanded.extend(expand_compact_trajectory(rec))
        return expanded + raw_rows
    return raw_rows


def group_events(events: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for event in normalize_episode_events(events):
        grouped.setdefault(str(event.get("episode_id", "")), []).append(event)
    for rows in grouped.values():
        rows.sort(key=lambda row: int(row.get("sequence", 0)))
    return grouped


def validate_episode(events: list[dict[str, Any]] | dict[str, Any]) -> ValidationResult:
    events = normalize_episode_events(events)
    reasons: list[str] = []
    details: list[str] = []

    def reject(code: str, detail: str) -> None:
        if code not in reasons:
            reasons.append(code)
        details.append(detail)

    if not events:
        return ValidationResult(False, False, ["EMPTY_EPISODE"], ["no events"])
    sequences = [event.get("sequence") for event in events]
    if sequences != list(range(1, len(events) + 1)):
        reject("EVENT_SEQUENCE", "event sequence is not contiguous from one")
    hashes = {event.get("runtime_config_hash") for event in events}
    if len(hashes) != 1 or None in hashes:
        reject("CONFIG_HASH_MISMATCH", "events do not share one runtime_config_hash")
    terminals = [event for event in events if event.get("event_type") in {"episode_finished", "episode_failed"}]
    if len(terminals) != 1:
        reject("TERMINAL_STATE", f"expected one terminal event, found {len(terminals)}")
    elif terminals[0].get("status") != "succeeded":
        reject("UNSUCCESSFUL_EPISODE", str(terminals[0].get("error") or terminals[0].get("status")))
    if any(event.get("event_type") == "native_fc_rejected" for event in events):
        reject("TEXT_TOOL_FALLBACK", "native structured tool calling gate rejected the episode")
    if any(event.get("event_type") == "budget_exhausted" for event in events):
        reject("TRUNCATED", "a runtime budget was exhausted")

    calls: dict[str, str] = {}
    finished: dict[str, int] = {}
    for event in events:
        if event.get("event_type") == "llm_call" and event.get("call_kind") == "agent":
            request = event.get("request")
            response = event.get("response")
            # 无工具请求允许省略 tools 字段；若显式携带则必须为列表
            if (
                not isinstance(request, dict)
                or not isinstance(request.get("messages"), list)
                or ("tools" in request and not isinstance(request.get("tools"), list))
            ):
                reject("MALFORMED_LLM_CALL", "request must preserve messages and valid tools")
            if event.get("accepted") and not isinstance(response, dict):
                reject("MALFORMED_LLM_CALL", "accepted call has no canonical response")
                continue
            # Rejected guided candidates are preserved for audit, but their
            # proposed tool calls were deliberately never executed.
            if not event.get("accepted"):
                continue
            if not isinstance(response, dict):
                continue
            content = response.get("content")
            if (
                not response.get("tool_calls")
                and isinstance(content, str)
                and any(marker in content.casefold() for marker in _FALLBACK_MARKERS)
            ):
                reject("TEXT_TOOL_FALLBACK", "tool-like markup appeared without structured tool_calls")
            raw = event.get("raw_response") or {}
            raw_choices = raw.get("choices") if isinstance(raw, dict) else None
            if isinstance(raw_choices, list) and raw_choices:
                raw_message = raw_choices[0].get("message") or {}
                raw_reasoning = raw_message.get("reasoning_content", raw_message.get("reasoning"))
                if raw_reasoning is not None and response.get("reasoning_content") != raw_reasoning:
                    reject("REASONING_MISMATCH", f"reasoning changed at sequence {event.get('sequence')}")
            raw_output = raw.get("output") if isinstance(raw, dict) else None
            if isinstance(raw_output, list) and response.get("response_items") != raw_output:
                reject("REASONING_MISMATCH", f"Responses output items changed at sequence {event.get('sequence')}")
            for call in response.get("tool_calls") or []:
                call_id = str(call.get("id") or "")
                function = call.get("function") or {}
                if not call_id or not function.get("name"):
                    reject("MALFORMED_TOOL_CALL", "tool call is missing id or function name")
                    continue
                if call_id in calls:
                    reject("DUPLICATE_TOOL_CALL_ID", call_id)
                calls[call_id] = str(function.get("name"))
                try:
                    arguments = function.get("arguments", "{}")
                    parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
                    if not isinstance(parsed, dict):
                        raise ValueError("not an object")
                except (json.JSONDecodeError, ValueError) as exc:
                    reject("INVALID_TOOL_ARGUMENTS", f"{call_id}: {exc}")
        elif event.get("event_type") == "tool_finished":
            call_id = str(event.get("tool_call_id") or "")
            finished[call_id] = finished.get(call_id, 0) + 1

    for call_id in calls:
        count = finished.get(call_id, 0)
        if count != 1:
            reject("TOOL_PAIRING", f"{call_id} has {count} tool results")
    for call_id in finished:
        if call_id not in calls:
            reject("ORPHAN_TOOL_RESULT", call_id)

    if len(terminals) == 1:
        result = terminals[0].get("result") or {}
        terminal_messages = result.get("messages") if isinstance(result, dict) else None
        if isinstance(terminal_messages, list):
            _validate_role_order(terminal_messages, reject)

    revisions = [event for event in events if event.get("event_type") == "context_revision" and event.get("status") == "ok"]
    episode_reasons = list(reasons)
    if revisions:
        episode_reasons.append("CONTEXT_REVISION")
        details.append("full-episode export is forbidden after context revision")

    # Step samples remain faithful across compaction because each request is captured.
    return ValidationResult(not reasons, not episode_reasons, episode_reasons, details)


def _validate_role_order(messages: list[dict[str, Any]], reject) -> None:
    if not messages or messages[0].get("role") != "system":
        reject("ROLE_ORDER", "history must begin with a system message")
        return
    pending: set[str] = set()
    for index, message in enumerate(messages):
        role = message.get("role")
        if index and role == "system":
            reject("ROLE_ORDER", f"system message appears at position {index}")
        if role == "assistant":
            if pending:
                reject("ROLE_ORDER", f"assistant message appears before tool results for {sorted(pending)}")
            pending = {str(call.get("id") or "") for call in message.get("tool_calls") or []}
        elif role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            if call_id not in pending:
                reject("ROLE_ORDER", f"orphan or out-of-order tool message {call_id}")
            pending.discard(call_id)
        elif role in {"user", "system"} and pending:
            reject("ROLE_ORDER", f"{role} message appears before tool results for {sorted(pending)}")
    if pending:
        reject("ROLE_ORDER", f"history ends before tool results for {sorted(pending)}")
