from __future__ import annotations

from copy import deepcopy
from typing import Any

from .validator import unwrap_trajectory, validate_episode


def export_step_samples(events: list[dict[str, Any]] | dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    traj = unwrap_trajectory(events)
    validation = validate_episode(traj if traj is not None else [])
    episode_id = str((traj or {}).get("episode_id", ""))
    config_hash = (traj or {}).get("runtime_config_hash")
    if traj is None or not validation.valid_for_step:
        return [], {
            "episode_id": episode_id,
            "runtime_config_hash": config_hash,
            "reason_codes": validation.reason_codes,
            "details": validation.details,
        }

    segments = traj.get("segments") or []
    top_tools = traj.get("tools") or []
    samples = []
    for step in traj.get("steps") or []:
        kind = step.get("call_kind")
        if kind not in {"agent", "compaction"} or not step.get("accepted"):
            continue
        if kind == "compaction" and (step.get("finish_reason") == "length" or not step.get("summary_messages")):
            continue
        seg_msgs = segments[step["segment_idx"]]["messages"]
        canonical = deepcopy(step["summary_messages"] if kind == "compaction" else seg_msgs[: step["input_msg_end"]])
        transient = deepcopy(step.get("transient_messages") or [])
        req_params = step.get("request_params") or {}
        req_tools = (
            deepcopy(step["tools_override"])
            if "tools_override" in step
            else (deepcopy(top_tools) if req_params.get("has_tools") else [])
        )
        assistant = (
            deepcopy(seg_msgs[step["response_msg_idx"]])
            if isinstance(step.get("response_msg_idx"), int)
            else deepcopy(step.get("response_inline"))
        )
        samples.append({
            "id": f"{episode_id}:step:{step['sequence']}",
            "episode_id": episode_id,
            "runtime_config_hash": config_hash,
            "call_kind": kind,
            "context_revision": step.get("context_revision", 0),
            "messages": deepcopy(canonical) + deepcopy(transient),
            "canonical_messages": canonical,
            "transient_messages": transient,
            "tools": req_tools,
            "tool_choice": req_params.get("tool_choice", "none" if not req_tools else "auto"),
            "assistant": assistant,
            "experiment_method": step.get("experiment_method"),
            "experiment_config_hash": step.get("experiment_config_hash"),
            "teacher_artifact_hash": step.get("teacher_artifact_hash"),
            "candidate_attempt": step.get("candidate_attempt"),
            "training_eligible": bool(step.get("training_eligible", True)),
            "quality_warning": bool(step.get("quality_warning", False)),
            "guidance_audit": {
                "candidate_assessment": deepcopy(step.get("candidate_assessment") or {}),
                "candidate_resolution": deepcopy(step.get("candidate_resolution") or {}),
                "turn_plan": deepcopy(step.get("turn_plan_audit") or {}),
                "fallback_baseline": bool(step.get("fallback_baseline", False)),
            },
        })
    return samples, None
