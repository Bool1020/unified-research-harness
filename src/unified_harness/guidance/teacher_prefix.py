from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from unified_harness.exporters.validator import unwrap_trajectory
from unified_harness.runtime.recorder import extract_resume_state


def _contains_encrypted(value: Any) -> bool:
    if isinstance(value, dict):
        return bool(value.get("encrypted_content")) or any(_contains_encrypted(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_encrypted(item) for item in value)
    return False


def response_has_reasoning(step: dict[str, Any], response: dict[str, Any]) -> bool:
    if str(response.get("reasoning_content") or "").strip():
        return True
    items = response.get("response_items") or []
    if any(isinstance(item, dict) and item.get("type") == "reasoning" for item in items):
        return True
    if _contains_encrypted(items):
        return True
    return int((step.get("usage") or {}).get("reasoning_tokens", step.get("reasoning_tokens", 0)) or 0) > 0


def build_teacher_artifact(
    events: list[dict[str, Any]] | dict[str, Any], *, expected_effort: str | None = None,
) -> dict[str, Any]:
    traj = unwrap_trajectory(events)
    if traj is None:
        raise ValueError("teacher trajectory is empty")
    started_ep = ((traj.get("started") or {}).get("episode") or {})
    query = str(started_ep.get("query") or "")
    teacher_episode_id = str(traj.get("episode_id") or started_ep.get("id") or "")
    episode_id = str((started_ep.get("metadata") or {}).get("sample_id") or teacher_episode_id)
    if not query or not episode_id:
        raise ValueError("teacher trajectory is missing episode id or query")

    segments = traj.get("segments") or []
    rounds: list[dict[str, Any]] = []
    teacher_effort = None
    for st in traj.get("steps") or []:
        if st.get("call_kind") != "agent" or not st.get("accepted"):
            continue
        req_p = st.get("request_params") or {}
        if teacher_effort is None:
            r_cfg = req_p.get("reasoning")
            if isinstance(r_cfg, dict) and r_cfg.get("effort"):
                teacher_effort = str(r_cfg["effort"])
            elif req_p.get("reasoning_effort"):
                teacher_effort = str(req_p["reasoning_effort"])
        seg_msgs = segments[st["segment_idx"]]["messages"]
        r_idx = st.get("response_msg_idx")
        assistant = deepcopy(seg_msgs[r_idx]) if isinstance(r_idx, int) else deepcopy(st.get("response_inline") or {})
        calls = assistant.get("tool_calls") or []
        expected_ids = [str(c.get("id") or "") for c in calls]
        tool_by_id: dict[str, dict[str, Any]] = {}
        if isinstance(r_idx, int):
            cur = r_idx + 1
            while cur < len(seg_msgs) and seg_msgs[cur].get("role") == "tool":
                tool_by_id[str(seg_msgs[cur].get("tool_call_id") or "")] = seg_msgs[cur]
                cur += 1
        if any(not cid or cid not in tool_by_id for cid in expected_ids):
            raise ValueError(f"teacher round at sequence {st.get('sequence')} has incomplete tool results")
        tool_messages = [deepcopy(tool_by_id[cid]) for cid in expected_ids]
        actions = [
            {"name": (c.get("function") or {}).get("name"), "arguments": (c.get("function") or {}).get("arguments", "{}")}
            for c in calls
        ]
        rounds.append({
            "response_id": st.get("response_id"),
            "assistant": assistant,
            "tool_messages": tool_messages,
            "has_reasoning": response_has_reasoning(st, assistant),
            "tool_actions": actions,
            "sequence": st.get("sequence"),
            "terminal": not bool(calls),
        })

    if expected_effort and teacher_effort and teacher_effort != expected_effort:
        raise ValueError(f"teacher effort {teacher_effort!r} does not match expected {expected_effort!r}")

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

    legacy_removed = any(
        oe.get("event_type") == "finalization_started" for oe in (traj.get("other_events") or [])
    )
    # Reopen at a closed tool boundary, excluding any forced prompt and final answer.
    # Only compacted histories need an additional active segment on disk.
    boundary = extract_resume_state({**traj, "status": "paused"})
    continuation = {}
    if boundary:
        continuation = {key: boundary[key] for key in (
            "turns", "tool_count", "revision", "last_input_tokens", "last_output_tokens",
        )}
        if boundary["revision"]:
            continuation["messages"] = boundary["messages"][2:]
    return {
        "schema_version": "teacher-prefix-v1",
        "continuation_context": continuation,
        "episode_id": episode_id,
        "teacher_episode_id": teacher_episode_id,
        "query": query,
        "runtime_config_hash": traj.get("runtime_config_hash"),
        "expected_effort": expected_effort,
        "teacher_effort": teacher_effort,
        "teacher_rounds": rounds,
        "prefix_messages": prefix_messages,
        "leading_reasoning_free_rounds": copied_rounds,
        "teacher_round_count": len(rounds),
        "teacher_complete": traj.get("status") == "succeeded",
        "boundary_response_id": boundary_id,
        "copied_response_ids": copied_ids,
        "legacy_forced_final_removed": legacy_removed,
        "requirements": deepcopy((started_ep.get("metadata") or {}).get("requirements") or []),
    }


def load_teacher_artifact(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != "teacher-prefix-v1":
        raise ValueError(f"invalid teacher prefix artifact: {path}")
    return value
