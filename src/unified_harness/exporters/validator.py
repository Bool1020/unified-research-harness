from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from unified_harness.runtime.recorder import deduplicate_trajectories, is_compact_trajectory, iter_trajectories, load_trajectories
from unified_harness.schemas.sft import ValidationResult


_FALLBACK_MARKERS = ("<tool_call", "<function_call", "<tool ")


def unwrap_trajectory(trajectory_or_list: dict[str, Any] | Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    if is_compact_trajectory(trajectory_or_list):
        return trajectory_or_list
    if isinstance(trajectory_or_list, dict):
        return None
    rows = list(iter_trajectories(trajectory_or_list))
    return deduplicate_trajectories(rows)[-1] if rows else None


def load_events(path: str | Path) -> list[dict[str, Any]]:
    return load_trajectories(path, deduplicate=True)


def group_events(events: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {str(traj.get("episode_id", "")): [traj] for traj in deduplicate_trajectories(iter_trajectories(events))}


def validate_episode(events: list[dict[str, Any]] | dict[str, Any]) -> ValidationResult:
    traj = unwrap_trajectory(events)
    if traj is None:
        return ValidationResult(False, False, ["EMPTY_EPISODE"], ["no trajectory"])

    reasons: list[str] = []
    details: list[str] = []

    def reject(code: str, detail: str) -> None:
        if code not in reasons:
            reasons.append(code)
        details.append(detail)

    if not traj.get("runtime_config_hash"):
        reject("CONFIG_HASH_MISMATCH", "missing runtime_config_hash")
    terminal = traj.get("terminal")
    if not isinstance(terminal, dict):
        reject("TERMINAL_STATE", "missing terminal record")
    elif traj.get("status") != "succeeded":
        reject("UNSUCCESSFUL_EPISODE", str(traj.get("error") or traj.get("status")))

    other_events = traj.get("other_events") or []
    if any(ev.get("event_type") == "native_fc_rejected" for ev in other_events):
        reject("TEXT_TOOL_FALLBACK", "native structured tool calling gate rejected the episode")
    if any(ev.get("event_type") == "budget_exhausted" for ev in other_events):
        reject("TRUNCATED", "a runtime budget was exhausted")

    segments = traj.get("segments") or []
    seen_call_ids: set[str] = set()
    for step in traj.get("steps") or []:
        if step.get("call_kind") != "agent" or not step.get("accepted"):
            continue
        seg_idx = step.get("segment_idx")
        in_end = step.get("input_msg_end")
        if not isinstance(seg_idx, int) or not (0 <= seg_idx < len(segments)) or not isinstance(in_end, int):
            reject("MALFORMED_LLM_CALL", "invalid step segment slice")
            continue
        seg_msgs = segments[seg_idx].get("messages") or []
        resp = (
            seg_msgs[step["response_msg_idx"]]
            if isinstance(step.get("response_msg_idx"), int) and step["response_msg_idx"] < len(seg_msgs)
            else step.get("response_inline")
        )
        if not isinstance(resp, dict):
            reject("MALFORMED_LLM_CALL", "accepted call has no canonical response")
            continue
        content = resp.get("content")
        tcalls = resp.get("tool_calls") or []
        if not tcalls and isinstance(content, str) and any(m in content.casefold() for m in _FALLBACK_MARKERS):
            reject("TEXT_TOOL_FALLBACK", "tool-like markup appeared without structured tool_calls")
        expected_ids: list[str] = []
        for call in tcalls:
            cid = str(call.get("id") or "")
            fn = call.get("function") or {}
            if not cid or not fn.get("name"):
                reject("MALFORMED_TOOL_CALL", "tool call is missing id or function name")
                continue
            if cid in seen_call_ids or cid in expected_ids:
                reject("DUPLICATE_TOOL_CALL_ID", cid)
            seen_call_ids.add(cid)
            expected_ids.append(cid)
            try:
                args = fn.get("arguments", "{}")
                parsed = json.loads(args) if isinstance(args, str) else args
                if not isinstance(parsed, dict):
                    raise ValueError("not an object")
            except (json.JSONDecodeError, ValueError) as exc:
                reject("INVALID_TOOL_ARGUMENTS", f"{cid}: {exc}")
        if expected_ids:
            cursor = int(step.get("response_msg_idx", in_end)) + 1
            paired: dict[str, int] = {}
            while cursor < len(seg_msgs) and seg_msgs[cursor].get("role") == "tool":
                tcid = str(seg_msgs[cursor].get("tool_call_id") or "")
                paired[tcid] = paired.get(tcid, 0) + 1
                cursor += 1
            for cid in expected_ids:
                if paired.get(cid, 0) != 1:
                    reject("TOOL_PAIRING", f"{cid} has {paired.get(cid, 0)} tool results")

    if isinstance(terminal, dict) and segments:
        r_seg = terminal.get("result_segment_idx")
        r_end = terminal.get("result_msg_end")
        msgs = segments[r_seg]["messages"] if isinstance(r_seg, int) and 0 <= r_seg < len(segments) else segments[-1]["messages"]
        final_msgs = msgs[:r_end] if isinstance(r_end, int) else msgs
        _validate_role_order(final_msgs, reject)

    episode_reasons = list(reasons)
    if len(segments) > 1 or any(seg.get("compaction") for seg in segments):
        episode_reasons.append("CONTEXT_REVISION")
        details.append("full-episode export is forbidden after context revision")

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
