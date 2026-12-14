from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from unified_harness.runtime.react_runtime import FINALIZATION_PROMPT
from unified_harness.runtime.recorder import deduplicate_trajectories, is_compact_trajectory


USAGE_KEYS = ("input_tokens", "output_tokens", "total_tokens", "reasoning_tokens")


def _resume_events(traj: dict[str, Any]) -> list[dict[str, Any]]:
    """Expose only the boundary, usage and final messages required by the artifact builder."""
    terminal = traj.get("terminal")
    if not terminal or not traj.get("segments"):
        raise ValueError("saved context requires a terminal trajectory")
    last_idx = len(traj["segments"]) - 1
    messages = traj["segments"][last_idx]["messages"][:terminal.get("result_msg_end")]
    rows = [{**traj["started"], "episode_id": traj["episode_id"], "event_type": "episode_started",
             "runtime_config_hash": traj["runtime_config_hash"], "sequence": 1}]
    final = next((ev for ev in traj.get("other_events", []) if ev["event_type"] == "finalization_started"), None)
    calls = [st for st in traj["steps"] if st["segment_idx"] == last_idx
             and st["call_kind"] == "agent" and st.get("accepted")]
    for st in calls:
        rows.append({**st, "event_type": "llm_call", "sequence": 2 * len(rows) + 1})
    if final:
        answered = bool(calls and calls[-1]["input_msg_end"] > final["msg_idx"])
        rows.append({**final, "sequence": 2 * len(rows) - (2 if answered else 0),
                     "turns_used": terminal["turns"] - int(answered),
                     "tool_calls_used": terminal["tool_calls"],
                     "context_revision": terminal["context_revision"]})
    rows.append({"event_type": terminal["event_type"], "sequence": 2 * len(rows) + 1,
                 "result": {**terminal, "messages": messages}})
    return rows


def build_saved_context_artifact(
    events: list[dict[str, Any]], *, expected_effort: str | None = None,
    tool_registry_version: str | None = None,
) -> dict[str, Any]:
    if not events:
        raise ValueError("saved context event stream is empty")
    if all(is_compact_trajectory(row) for row in events):
        events = _resume_events(deduplicate_trajectories(events)[-1])
    rows = sorted(events, key=lambda item: int(item.get("sequence", 0)))
    started = next((row for row in rows if row.get("event_type") == "episode_started"), None)
    finalization = next((row for row in reversed(rows) if row.get("event_type") == "finalization_started"), None)
    terminal = next((
        row for row in reversed(rows)
        if row.get("event_type") in {"episode_finished", "episode_failed"}
    ), None)
    if started is None or terminal is None:
        raise ValueError("saved context requires episode_started and a terminal episode event")
    if finalization is not None and finalization.get("reason") != "turn_budget":
        raise ValueError("saved context resume currently supports only turn-budget finalization")
    result = terminal.get("result") or {}
    messages = deepcopy(result.get("messages") or [])
    if len(messages) < 3:
        raise ValueError("saved context result has too few messages")
    terminal_has_answer = finalization is not None and (
        len(messages) >= 4
        and messages[-2].get("role") == "user"
        and str(messages[-2].get("content") or "") == FINALIZATION_PROMPT
        and messages[-1].get("role") == "assistant"
        and not messages[-1].get("tool_calls")
    )
    terminal_failed_during_answer = finalization is not None and (
        messages[-1].get("role") == "user"
        and str(messages[-1].get("content") or "") == FINALIZATION_PROMPT
        and terminal.get("event_type") == "episode_failed"
    )
    generic_failed_boundary = (
        finalization is None
        and terminal.get("event_type") == "episode_failed"
        and messages[-1].get("role") == "tool"
    )
    if not terminal_has_answer and not terminal_failed_during_answer and not generic_failed_boundary:
        raise ValueError("saved context does not end at a resumable boundary")
    episode = started.get("episode") or {}
    query = str(episode.get("query") or "")
    episode_id = str((episode.get("metadata") or {}).get("sample_id") or started.get("episode_id") or "")
    if not query or not episode_id:
        raise ValueError("saved context event stream is missing episode id or query")
    if messages[0].get("role") != "system" or messages[1].get("role") != "user":
        raise ValueError("saved context result is missing its base system/user messages")
    if str(messages[1].get("content") or "") != query:
        raise ValueError("saved context query does not match episode_started")

    final_call = next((
        row for row in rows
        if terminal_has_answer
        and row.get("event_type") == "llm_call"
        and int(row.get("sequence", 0)) > int((finalization or {}).get("sequence", 0))
        and row.get("call_kind") == "agent"
        and row.get("accepted")
    ), None)
    cumulative_usage = result.get("usage") or {}
    final_usage = (final_call or {}).get("usage") or {}
    copied_usage = {
        key: max(0, int(cumulative_usage.get(key, 0) or 0) - int(final_usage.get(key, 0) or 0))
        for key in USAGE_KEYS
    }
    if terminal_has_answer:
        resume_messages = messages[2:-2]
    elif terminal_failed_during_answer:
        resume_messages = messages[2:-1]
    else:
        resume_messages = messages[2:]
    if any(str(message.get("content") or "") == FINALIZATION_PROMPT for message in resume_messages):
        raise ValueError("saved context still contains a forced-finalization prompt")
    raw = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    last_agent_call = next((
        row for row in reversed(rows)
        if row.get("event_type") == "llm_call"
        and row.get("call_kind") == "agent"
        and row.get("accepted")
        and (
            finalization is None
            or int(row.get("sequence", 0)) < int(finalization.get("sequence", 0))
        )
    ), None)
    last_agent_usage = (last_agent_call or {}).get("usage") or {}
    copied_turns = (
        int(finalization.get("turns_used", 0) or 0)
        if finalization is not None else int(result.get("turns", 0) or 0)
    )
    copied_tool_calls = (
        int(finalization.get("tool_calls_used", 0) or 0)
        if finalization is not None else int(result.get("tool_calls", 0) or 0)
    )
    copied_context_revision = (
        int(finalization.get("context_revision", 0) or 0)
        if finalization is not None else int(result.get("context_revision", 0) or 0)
    )
    return {
        "schema_version": "saved-context-resume-v1",
        "episode_id": episode_id,
        "query": query,
        "source_runtime_config_hash": started.get("runtime_config_hash"),
        "source_event_hash": sha256(raw.encode("utf-8")).hexdigest(),
        "tool_registry_version": tool_registry_version,
        "expected_effort": expected_effort,
        "resume_messages": resume_messages,
        "copied_turns": copied_turns,
        "copied_tool_calls": copied_tool_calls,
        "copied_usage": copied_usage,
        "copied_context_revision": copied_context_revision,
        "copied_last_input_tokens": (
            int(last_agent_usage.get("input_tokens", 0) or 0) if last_agent_call else None
        ),
        "copied_last_output_tokens": (
            int(last_agent_usage.get("output_tokens", 0) or 0) if last_agent_call else None
        ),
        "forced_final_removed": bool(finalization is not None),
        "source_terminal_event": terminal.get("event_type"),
    }


def load_saved_context_artifact(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != "saved-context-resume-v1":
        raise ValueError(f"invalid saved context resume artifact: {path}")
    return value
