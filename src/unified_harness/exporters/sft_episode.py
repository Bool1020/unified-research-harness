from __future__ import annotations

from copy import deepcopy
from typing import Any

from .validator import unwrap_trajectory, validate_episode


def export_episode_samples(events: list[dict[str, Any]] | dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    traj = unwrap_trajectory(events)
    validation = validate_episode(traj if traj is not None else [])
    episode_id = str((traj or {}).get("episode_id", ""))
    config_hash = (traj or {}).get("runtime_config_hash")
    if traj is None or not validation.valid_for_episode:
        return [], {
            "episode_id": episode_id,
            "runtime_config_hash": config_hash,
            "reason_codes": validation.reason_codes,
            "details": validation.details,
        }

    accepted_steps = [s for s in (traj.get("steps") or []) if s.get("call_kind") == "agent" and s.get("accepted")]
    if not accepted_steps:
        return [], {
            "episode_id": episode_id,
            "runtime_config_hash": config_hash,
            "reason_codes": ["NO_ACCEPTED_CALLS"],
            "details": [],
        }

    seg_msgs = (traj.get("segments") or [])[0]["messages"]
    end_idx = (traj.get("terminal") or {}).get("result_msg_end")
    full_messages = deepcopy(seg_msgs[:end_idx]) if isinstance(end_idx, int) else deepcopy(seg_msgs)
    guided_turns = []
    for st in accepted_steps:
        cm = deepcopy(seg_msgs[: st["input_msg_end"]])
        tm = deepcopy(st.get("transient_messages") or [])
        asst = (
            deepcopy(seg_msgs[st["response_msg_idx"]])
            if isinstance(st.get("response_msg_idx"), int)
            else deepcopy(st.get("response_inline"))
        )
        guided_turns.append({
            "sequence": st["sequence"],
            "request_messages": deepcopy(cm) + deepcopy(tm),
            "canonical_messages": cm,
            "transient_messages": tm,
            "assistant": asst,
            "candidate_attempt": st.get("candidate_attempt"),
            "training_eligible": bool(st.get("training_eligible", True)),
            "quality_warning": bool(st.get("quality_warning", False)),
            "candidate_assessment": deepcopy(st.get("candidate_assessment") or {}),
            "candidate_resolution": deepcopy(st.get("candidate_resolution") or {}),
            "turn_plan": deepcopy(st.get("turn_plan_audit") or {}),
            "fallback_baseline": bool(st.get("fallback_baseline", False)),
        })
    return [{
        "id": episode_id,
        "episode_id": episode_id,
        "runtime_config_hash": config_hash,
        "messages": full_messages,
        "tools": deepcopy(traj.get("tools") or []),
        "experiment_method": accepted_steps[0].get("experiment_method"),
        "experiment_config_hash": accepted_steps[0].get("experiment_config_hash"),
        "teacher_artifact_hash": accepted_steps[0].get("teacher_artifact_hash"),
        "training_eligible": all(t["training_eligible"] for t in guided_turns),
        "replay_faithful": not any(t["transient_messages"] for t in guided_turns),
        "guided_turns": guided_turns,
    }], None
