from __future__ import annotations

from copy import deepcopy
from typing import Any

from .validator import validate_episode


def export_step_samples(events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    validation = validate_episode(events)
    episode_id = str(events[0].get("episode_id", "")) if events else ""
    config_hash = events[0].get("runtime_config_hash") if events else None
    if not validation.valid_for_step:
        return [], {
            "episode_id": episode_id,
            "runtime_config_hash": config_hash,
            "reason_codes": validation.reason_codes,
            "details": validation.details,
        }
    samples = []
    for event in events:
        if event.get("event_type") != "llm_call" or event.get("call_kind") != "agent" or not event.get("accepted"):
            continue
        request = event["request"]
        samples.append({
            "id": f"{episode_id}:step:{event['sequence']}",
            "episode_id": episode_id,
            "runtime_config_hash": config_hash,
            "context_revision": event.get("context_revision", 0),
            "messages": deepcopy(request["messages"]),
            "tools": deepcopy(request["tools"]),
            "tool_choice": request.get("tool_choice", "auto"),
            "assistant": deepcopy(event["response"]),
        })
    return samples, None
