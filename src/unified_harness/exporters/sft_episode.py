from __future__ import annotations

from copy import deepcopy
from typing import Any

from .validator import normalize_episode_events, validate_episode


def export_episode_samples(events: list[dict[str, Any]] | dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    events = normalize_episode_events(events)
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
    reconstructed = deepcopy(agent_calls[0].get("canonical_messages", agent_calls[0]["request"]["messages"]))
    seen_accepted_agent_call = False
    guided_turns = []
    for event in events:
        if event.get("event_type") == "finalization_started":
            # The first accepted request is used as the reconstruction base, so
            # only runtime messages introduced after that boundary are appended.
            if seen_accepted_agent_call:
                reconstructed.append(deepcopy(event["message"]))
        elif event.get("event_type") == "llm_call" and event.get("call_kind") == "agent" and event.get("accepted"):
            canonical = event.get("canonical_messages", event["request"]["messages"])
            if canonical != reconstructed:
                return [], {"episode_id": episode_id, "runtime_config_hash": config_hash,
                            "reason_codes": ["HISTORY_REWRITE"],
                            "details": [f"request mismatch at sequence {event['sequence']}"]}
            reconstructed.append(deepcopy(event["response"]))
            seen_accepted_agent_call = True
            guided_turns.append({
                "sequence": event["sequence"],
                "request_messages": deepcopy(event["request"]["messages"]),
                "canonical_messages": deepcopy(canonical),
                "transient_messages": deepcopy(event.get("transient_messages") or []),
                "assistant": deepcopy(event["response"]),
                "candidate_attempt": event.get("candidate_attempt"),
                "training_eligible": bool(event.get("training_eligible", True)),
                "quality_warning": bool(event.get("quality_warning", False)),
                "candidate_assessment": deepcopy(event.get("candidate_assessment") or {}),
                "candidate_resolution": deepcopy(event.get("candidate_resolution") or {}),
                "turn_plan": deepcopy(event.get("turn_plan_audit") or {}),
                "fallback_baseline": bool(event.get("fallback_baseline", False)),
            })
        elif event.get("event_type") == "tool_finished":
            reconstructed.append(deepcopy(event["message"]))
    return [{
        "id": episode_id,
        "episode_id": episode_id,
        "runtime_config_hash": config_hash,
        "messages": reconstructed,
        "tools": deepcopy(next((call["request"].get("tools") for call in agent_calls if call["request"].get("tools")), [])),
        "experiment_method": agent_calls[0].get("experiment_method"),
        "experiment_config_hash": agent_calls[0].get("experiment_config_hash"),
        "teacher_artifact_hash": agent_calls[0].get("teacher_artifact_hash"),
        "training_eligible": all(turn["training_eligible"] for turn in guided_turns),
        "replay_faithful": not any(turn["transient_messages"] for turn in guided_turns),
        "guided_turns": guided_turns,
    }], None
