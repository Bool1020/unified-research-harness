from __future__ import annotations

from copy import deepcopy
from typing import Any

from .validator import validate_episode


def export_episode_samples(events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    validation = validate_episode(events)
    episode_id = str(events[0].get("episode_id", "")) if events else ""
    config_hash = events[0].get("runtime_config_hash") if events else None
    if not validation.valid_for_episode:
        return [], {
            "episode_id": episode_id,
            "runtime_config_hash": config_hash,
            "reason_codes": validation.reason_codes,
            "details": validation.details,
        }

    agent_calls = [e for e in events if e.get("event_type") == "llm_call" and e.get("call_kind") == "agent" and e.get("accepted")]
    if not agent_calls:
        return [], {"episode_id": episode_id, "runtime_config_hash": config_hash,
                    "reason_codes": ["NO_ACCEPTED_CALLS"], "details": []}
    reconstructed = deepcopy(agent_calls[0]["request"]["messages"])
    seen_accepted_agent_call = False
    for event in events:
        if event.get("event_type") == "finalization_started":
            # The first accepted request is used as the reconstruction base, so
            # only runtime messages introduced after that boundary are appended.
            if seen_accepted_agent_call:
                reconstructed.append(deepcopy(event["message"]))
        elif event.get("event_type") == "llm_call" and event.get("call_kind") == "agent" and event.get("accepted"):
            if event["request"]["messages"] != reconstructed:
                return [], {"episode_id": episode_id, "runtime_config_hash": config_hash,
                            "reason_codes": ["HISTORY_REWRITE"],
                            "details": [f"request mismatch at sequence {event['sequence']}"]}
            reconstructed.append(deepcopy(event["response"]))
            seen_accepted_agent_call = True
        elif event.get("event_type") == "tool_finished":
            reconstructed.append(deepcopy(event["message"]))
    return [{
        "id": episode_id,
        "episode_id": episode_id,
        "runtime_config_hash": config_hash,
        "messages": reconstructed,
        "tools": deepcopy(agent_calls[0]["request"]["tools"]),
    }], None
