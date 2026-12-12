from __future__ import annotations

from copy import deepcopy
from typing import Any

from .validator import normalize_episode_events, validate_episode


def export_step_samples(events: list[dict[str, Any]] | dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    events = normalize_episode_events(events)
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
        request_tools = request.get("tools") or []
        samples.append({
            "id": f"{episode_id}:step:{event['sequence']}",
            "episode_id": episode_id,
            "runtime_config_hash": config_hash,
            "context_revision": event.get("context_revision", 0),
            "messages": deepcopy(request["messages"]),
            "canonical_messages": deepcopy(event.get("canonical_messages", request["messages"])),
            "transient_messages": deepcopy(event.get("transient_messages") or []),
            "tools": deepcopy(request_tools),
            "tool_choice": request.get("tool_choice", "none" if not request_tools else "auto"),
            "assistant": deepcopy(event["response"]),
            "experiment_method": event.get("experiment_method"),
            "experiment_config_hash": event.get("experiment_config_hash"),
            "teacher_artifact_hash": event.get("teacher_artifact_hash"),
            "candidate_attempt": event.get("candidate_attempt"),
            "training_eligible": bool(event.get("training_eligible", True)),
            "quality_warning": bool(event.get("quality_warning", False)),
            "guidance_audit": {
                "candidate_assessment": deepcopy(event.get("candidate_assessment") or {}),
                "candidate_resolution": deepcopy(event.get("candidate_resolution") or {}),
                "turn_plan": deepcopy(event.get("turn_plan_audit") or {}),
                "fallback_baseline": bool(event.get("fallback_baseline", False)),
            },
        })
    return samples, None
