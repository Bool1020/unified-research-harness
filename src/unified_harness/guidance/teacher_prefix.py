from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from unified_harness.exporters.validator import normalize_episode_events


def _contains_encrypted(value: Any) -> bool:
    if isinstance(value, dict):
        return bool(value.get("encrypted_content")) or any(_contains_encrypted(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_encrypted(item) for item in value)
    return False


def response_has_reasoning(event: dict[str, Any]) -> bool:
    response = event.get("response") or {}
    if str(response.get("reasoning_content") or "").strip():
        return True
    items = response.get("response_items") or []
    if any(isinstance(item, dict) and item.get("type") == "reasoning" for item in items):
        return True
    if _contains_encrypted(items):
        return True
    if int((event.get("usage") or {}).get("reasoning_tokens", event.get("reasoning_tokens", 0)) or 0) > 0:
        return True
    raw = event.get("raw_response") or {}
    return _contains_encrypted(raw.get("output") or [])


def _response_id(event: dict[str, Any]) -> str | None:
    raw = event.get("raw_response") or {}
    value = raw.get("id") if isinstance(raw, dict) else None
    return str(value) if value else None


def build_teacher_artifact(
    events: list[dict[str, Any]] | dict[str, Any], *, expected_effort: str | None = None,
    tool_registry_version: str | None = None,
) -> dict[str, Any]:
    events = normalize_episode_events(events)
    if not events:
        raise ValueError("teacher event stream is empty")
    rows = sorted(events, key=lambda item: int(item.get("sequence", 0)))
    started = next((row for row in rows if row.get("event_type") == "episode_started"), None)
    if started is None:
        raise ValueError("teacher event stream has no episode_started event")
    episode = started.get("episode") or {}
    query = str(episode.get("query") or "")
    teacher_episode_id = str(started.get("episode_id") or episode.get("id") or "")
    episode_id = str((episode.get("metadata") or {}).get("sample_id") or teacher_episode_id)
    if not query or not episode_id:
        raise ValueError("teacher event stream is missing episode id or query")

    accepted = [
        (index, row) for index, row in enumerate(rows)
        if row.get("event_type") == "llm_call" and row.get("call_kind") == "agent" and row.get("accepted")
    ]
    rounds: list[dict[str, Any]] = []
    legacy_removed = any(row.get("event_type") == "finalization_started" for row in rows)
    for position, (row_index, event) in enumerate(accepted):
        assistant = deepcopy(event.get("response") or {})
        calls = assistant.get("tool_calls") or []
        next_index = accepted[position + 1][0] if position + 1 < len(accepted) else len(rows)
        tool_rows = [row for row in rows[row_index + 1 : next_index] if row.get("event_type") == "tool_finished"]
        tool_by_id: dict[str, list[dict[str, Any]]] = {}
        for row in tool_rows:
            tool_by_id.setdefault(str(row.get("tool_call_id") or ""), []).append(row)
        expected_ids = [str(call.get("id") or "") for call in calls]
        if any(not call_id or len(tool_by_id.get(call_id, [])) != 1 for call_id in expected_ids):
            raise ValueError(f"teacher round at sequence {event.get('sequence')} has incomplete tool results")
        if set(tool_by_id) - set(expected_ids):
            raise ValueError(f"teacher round at sequence {event.get('sequence')} has orphan tool results")
        tool_messages = [deepcopy(tool_by_id[call_id][0].get("message")) for call_id in expected_ids]
        if any(not isinstance(message, dict) for message in tool_messages):
            raise ValueError("teacher tool result is missing its canonical message")
        actions = []
        for call in calls:
            function = call.get("function") or {}
            actions.append({"name": function.get("name"), "arguments": function.get("arguments", "{}")})
        rounds.append({
            "response_id": _response_id(event), "assistant": assistant,
            "tool_messages": tool_messages, "has_reasoning": response_has_reasoning(event),
            "tool_actions": actions, "sequence": event.get("sequence"), "terminal": not bool(calls),
        })

    prefix_messages: list[dict[str, Any]] = []
    copied_ids: list[str] = []
    copied_rounds = 0
    boundary_id = None
    for round_data in rounds:
        if round_data["has_reasoning"]:
            boundary_id = round_data["response_id"]
            break
        if round_data["terminal"]:
            break
        prefix_messages.append(deepcopy(round_data["assistant"]))
        prefix_messages.extend(deepcopy(round_data["tool_messages"]))
        copied_rounds += 1
        if round_data["response_id"]:
            copied_ids.append(round_data["response_id"])

    teacher_effort = None
    for _, event in accepted:
        provider_request = event.get("provider_request") or {}
        request = event.get("request") or {}
        reasoning = (
            provider_request.get("reasoning")
            if isinstance(provider_request, dict) and provider_request.get("reasoning")
            else (request.get("reasoning") if isinstance(request, dict) else None)
        )
        if isinstance(reasoning, dict) and reasoning.get("effort"):
            teacher_effort = str(reasoning["effort"])
            break
        if isinstance(request, dict) and request.get("reasoning_effort"):
            teacher_effort = str(request["reasoning_effort"])
            break
    if expected_effort and teacher_effort and teacher_effort != expected_effort:
        raise ValueError(f"teacher effort {teacher_effort!r} does not match expected {expected_effort!r}")
    terminal = next((row for row in rows if row.get("event_type") in {"episode_finished", "episode_failed"}), None)
    return {
        "schema_version": "teacher-prefix-v1", "episode_id": episode_id,
        "teacher_episode_id": teacher_episode_id, "query": query,
        "runtime_config_hash": started.get("runtime_config_hash"),
        "tool_registry_version": tool_registry_version,
        "expected_effort": expected_effort, "teacher_effort": teacher_effort,
        "teacher_rounds": rounds, "prefix_messages": prefix_messages,
        "leading_reasoning_free_rounds": copied_rounds,
        "teacher_round_count": len(rounds),
        "teacher_complete": bool(terminal and terminal.get("status") == "succeeded"),
        "boundary_response_id": boundary_id, "copied_response_ids": copied_ids,
        "legacy_forced_final_removed": legacy_removed,
        "requirements": deepcopy((episode.get("metadata") or {}).get("requirements") or []),
    }


def load_teacher_artifact(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != "teacher-prefix-v1":
        raise ValueError(f"invalid teacher prefix artifact: {path}")
    return value
