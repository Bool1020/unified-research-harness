"""Read-only conversion of one legacy event stream into segment slices."""
from __future__ import annotations

from typing import Any


def convert_episode(rows: list[dict[str, Any]]) -> dict[str, Any]:
    from .recorder import COMPACT_TRAJECTORY_SCHEMA_VERSION

    first = rows[0]
    segments: list[dict[str, Any]] = [{"context_revision": 0, "messages": []}]
    steps: list[dict[str, Any]] = []
    other = []
    tools = []
    terminal = None
    for event in rows:
        kind = event["event_type"]
        segment = segments[-1]
        idx = len(segments) - 1
        if event.get("runtime_config_hash", first.get("runtime_config_hash")) != first.get("runtime_config_hash"):
            raise ValueError("legacy episode contains different runtime config hashes")
        if kind == "policy_bootstrap":
            segment["messages"] = event["messages"]
            segment["context_revision"] = event.get("copied_context_revision", 0)
            other.append({**event, "segment_idx": idx, "msg_end": len(segment["messages"])})
        elif kind == "context_revision" and event.get("status") == "ok":
            segment["messages"] = event["pre_messages"]
            post = event["post_messages"]
            segments.append({
                "context_revision": segment["context_revision"] + 1,
                "messages": post,
                "compaction": {"status": "ok", "post_msg_end": len(post),
                               "compaction_model": event.get("compaction_model")},
            })
        elif kind == "finalization_started":
            other.append({**event, "segment_idx": idx, "msg_idx": len(segment["messages"])})
        elif kind == "llm_call":
            request = event.get("request") or {}
            params = {k: v for k, v in request.items() if k not in {"tools", "messages"}}
            params["has_tools"] = bool(request.get("tools"))
            if not tools:
                tools = request.get("tools") or []
            wire = event.get("provider_request") or {}
            if "reasoning" in wire:
                params.setdefault("reasoning", wire["reasoning"])
            step = {k: v for k, v in event.items() if k not in {
                "request", "provider_request", "raw_response", "canonical_messages", "response",
            }}
            resp = event.get("response") or {}
            step.update(segment_idx=idx, request_params=params, response_inline=resp,
                        response_id=(event.get("raw_response") or {}).get("id"))
            if request.get("tools") and request["tools"] != tools:
                step["tools_override"] = request["tools"]
            if event.get("call_kind") == "compaction":
                step["summary_messages"] = request.get("messages") or []
                if event.get("finish_reason") == "length" or resp.get("tool_calls") or not str(resp.get("content") or "").strip():
                    step["accepted"] = False
            else:
                canonical = event.get("canonical_messages")
                if canonical is None:
                    canonical = request.get("messages") or segment["messages"]
                segment["messages"] = canonical
            step["input_msg_end"] = len(segment["messages"])
            if step.get("accepted") and step.get("call_kind") == "agent":
                segment["messages"] = [*segment["messages"], resp]
            steps.append(step)
        elif kind == "tool_finished" and event.get("message"):
            segment["messages"] = [*segment["messages"], event["message"]]
        elif kind in {"episode_finished", "episode_failed"}:
            result = dict(event.get("result") or {})
            segment["messages"] = result.pop("messages", segment["messages"])
            terminal = {**result, "event_type": kind, "status": event.get("status"),
                        "result_segment_idx": idx, "result_msg_end": len(segment["messages"])}
        elif kind in {"native_fc_rejected", "budget_exhausted", "finalization_failed"}:
            other.append(event)

    for step in steps:
        if step.get("call_kind") != "agent" or not step.get("accepted"):
            continue
        messages = segments[step["segment_idx"]]["messages"]
        end = step["input_msg_end"]
        if end < len(messages) and messages[end] == step["response_inline"]:
            step["response_msg_idx"] = end
            del step["response_inline"]

    return {
        "schema_version": COMPACT_TRAJECTORY_SCHEMA_VERSION,
        "episode_id": first["episode_id"], "runtime_config_hash": first.get("runtime_config_hash"),
        "started": first, "status": (terminal or {}).get("status"), "terminal": terminal,
        "steps": steps, "segments": segments, "tools": tools, "other_events": other,
    }
