from __future__ import annotations

from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
from typing import Any, Iterable


COMPACT_TRAJECTORY_SCHEMA_VERSION = "compact-trajectory-v1"


def is_compact_trajectory(row: dict[str, Any]) -> bool:
    """判断单条 JSON 对象是否为 compact-trajectory-v1 紧凑轨迹格式。"""
    return isinstance(row, dict) and row.get("schema_version") == COMPACT_TRAJECTORY_SCHEMA_VERSION and "segments" in row


def _extract_response_id(raw_response: Any) -> str | None:
    if not isinstance(raw_response, dict):
        return None
    rid = raw_response.get("id")
    return str(rid) if rid else None


def _strip_request_params(req: dict[str, Any], preq: dict[str, Any] | None) -> dict[str, Any]:
    """提取去除 messages 与 tools 后的轻量请求参数，并保留 provider_request 关键配置元信息。"""
    params = {k: deepcopy(v) for k, v in req.items() if k not in ("messages", "tools")}
    params["has_tools"] = bool(req.get("tools"))
    if isinstance(preq, dict):
        if "reasoning" in preq and "reasoning" not in params:
            params["reasoning"] = deepcopy(preq["reasoning"])
        if "stream_options" in preq and "stream_options" not in params:
            params["stream_options"] = deepcopy(preq["stream_options"])
    return params


def _find_msg_index(messages: list[dict[str, Any]], target: dict[str, Any], start_hint: int = 0) -> int | None:
    """在消息列表中从 start_hint 附近查找与 target 完全一致的消息下标。"""
    for i in range(max(0, start_hint), len(messages)):
        if messages[i] == target:
            return i
    for i in range(min(start_hint, len(messages)) - 1, -1, -1):
        if messages[i] == target:
            return i
    return None


def strip_in_memory_event_redundancy(ev: dict[str, Any]) -> dict[str, Any]:
    """在内存中暂存活跃事件时立即剔除大体积冗余副本，降低高并发录制期的内存占用。"""
    et = ev.get("event_type")
    if et == "llm_call":
        preq = ev.get("provider_request")
        if isinstance(preq, dict):
            keep_preq: dict[str, Any] = {}
            if "reasoning" in preq:
                keep_preq["reasoning"] = preq["reasoning"]
            if "stream_options" in preq:
                keep_preq["stream_options"] = preq["stream_options"]
            ev["provider_request"] = keep_preq
        rr = ev.get("raw_response")
        if isinstance(rr, dict):
            ev["raw_response"] = {"id": rr.get("id")} if rr.get("id") else {}
        req = ev.get("request")
        cm = ev.get("canonical_messages")
        if isinstance(req, dict) and isinstance(cm, list) and req.get("messages") == cm:
            req["messages"] = cm
    elif et == "tool_finished":
        msg = ev.get("message")
        if isinstance(msg, dict) and ev.get("result") == msg.get("content"):
            ev.pop("result", None)
    return ev


def prune_error_events(events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """清理轨迹内部的纯请求错误与重试事件，并连续重排 sequence = 1..N。

    仅剔除 retry、携带 error 的失败 llm_call 与失败的 context_revision；
    完整保留 guidance 策略故意拒绝的无报错候选（accepted=False 且 error=None）。
    """
    ordered = sorted(events, key=lambda e: int(e.get("sequence", 0)))
    kept: list[dict[str, Any]] = []
    dropped = 0
    for ev in ordered:
        et = ev.get("event_type")
        if et == "retry":
            dropped += 1
            continue
        if et == "llm_call" and not ev.get("accepted") and ev.get("error") is not None:
            dropped += 1
            continue
        if et == "context_revision" and ev.get("status") != "ok":
            dropped += 1
            continue
        kept.append(ev)

    if dropped == 0 and [e.get("sequence") for e in kept] == list(range(1, len(kept) + 1)):
        return kept, 0

    renumbered: list[dict[str, Any]] = []
    for new_seq, ev in enumerate(kept, start=1):
        ev_copy = dict(ev)
        ev_copy["sequence"] = new_seq
        renumbered.append(ev_copy)
    return renumbered, dropped


def _merge_resumed_prefix_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """若 episode_resumed 携带前序检查点事件 prefix_events，将其与本次续跑事件无缝拼合为完整事件链。"""
    ordered = sorted(events, key=lambda e: int(e.get("sequence", 0)))
    resumed_idx = next((i for i, e in enumerate(ordered) if e.get("event_type") == "episode_resumed"), None)
    if resumed_idx is None:
        return ordered

    resumed_ev = dict(ordered[resumed_idx])
    prefix_events = resumed_ev.pop("prefix_events", None)
    if not isinstance(prefix_events, list) or not prefix_events:
        ordered_copy = list(ordered)
        ordered_copy[resumed_idx] = resumed_ev
        return ordered_copy

    target_hash = resumed_ev.get("runtime_config_hash") or ordered[-1].get("runtime_config_hash")
    merged: list[dict[str, Any]] = []
    for pev in prefix_events:
        item = deepcopy(pev)
        if target_hash is not None:
            item["runtime_config_hash"] = target_hash
        merged.append(item)

    merged.append(resumed_ev)
    for ev in ordered[resumed_idx + 1 :]:
        if ev.get("event_type") == "episode_started":
            continue
        item = dict(ev)
        if target_hash is not None:
            item["runtime_config_hash"] = target_hash
        merged.append(item)

    for seq, item in enumerate(merged, start=1):
        item["sequence"] = seq
    return merged


def compact_episode_events(
    events: list[dict[str, Any]],
    *,
    attempt_index: int = 0,
    drop_error_events: bool = True,
) -> dict[str, Any]:
    """将单次 episode 的事件列表压实为 compact-trajectory-v1 单条去重轨迹。"""
    if not events:
        raise ValueError("cannot compact empty event list")

    working = _merge_resumed_prefix_events(events)
    if drop_error_events:
        working, _ = prune_error_events(working)
        if not working:
            working = _merge_resumed_prefix_events(events)

    ordered = sorted(working, key=lambda e: int(e.get("sequence", 0)))
    ep_id = str(ordered[0].get("episode_id", ""))
    config_hash = ordered[0].get("runtime_config_hash")

    started_ev = next((e for e in ordered if e.get("event_type") == "episode_started"), None)
    resumed_evs = [e for e in ordered if e.get("event_type") == "episode_resumed"]
    resumed_ev = resumed_evs[-1] if resumed_evs else None
    terminal_ev = next(
        (e for e in reversed(ordered) if e.get("event_type") in ("episode_finished", "episode_failed")),
        None,
    )

    # 1. 按 context_revision 构建每段从头到尾的唯一权威对话消息列表
    segment_by_rev: dict[int, list[dict[str, Any]]] = {}
    compaction_meta_by_new_rev: dict[int, dict[str, Any]] = {}

    for ev in ordered:
        et = ev.get("event_type")
        rev = int(ev.get("context_revision", 0))
        if et == "llm_call" and ev.get("call_kind") == "agent":
            cm = ev.get("canonical_messages")
            if cm is None:
                cm = (ev.get("request") or {}).get("messages") or []
            existing = segment_by_rev.get(rev)
            if existing is None or len(cm) > len(existing):
                segment_by_rev[rev] = deepcopy(cm)
            if ev.get("accepted") and isinstance(ev.get("response"), dict):
                cand = deepcopy(cm) + [deepcopy(ev["response"])]
                if len(cand) > len(segment_by_rev[rev]):
                    segment_by_rev[rev] = cand
        elif et == "policy_bootstrap":
            bmsgs = ev.get("messages")
            if isinstance(bmsgs, list):
                if rev not in segment_by_rev or len(bmsgs) > len(segment_by_rev[rev]):
                    segment_by_rev[rev] = deepcopy(bmsgs)
        elif et == "tool_finished":
            msg = ev.get("message")
            if isinstance(msg, dict) and rev in segment_by_rev:
                if msg not in segment_by_rev[rev][-20:]:
                    segment_by_rev[rev].append(deepcopy(msg))
        elif et == "finalization_started":
            msg = ev.get("message")
            if isinstance(msg, dict) and rev in segment_by_rev:
                if msg not in segment_by_rev[rev][-5:]:
                    segment_by_rev[rev].append(deepcopy(msg))
        elif et == "context_revision" and ev.get("status") == "ok":
            new_rev = int(ev.get("revision", rev))
            pre_msgs = ev.get("pre_messages")
            post_msgs = ev.get("post_messages")
            prev_rev = new_rev - 1
            if isinstance(pre_msgs, list):
                if prev_rev not in segment_by_rev or len(pre_msgs) >= len(segment_by_rev[prev_rev]):
                    segment_by_rev[prev_rev] = deepcopy(pre_msgs)
            if isinstance(post_msgs, list):
                if new_rev not in segment_by_rev or len(post_msgs) > len(segment_by_rev[new_rev]):
                    segment_by_rev[new_rev] = deepcopy(post_msgs)
            compaction_meta_by_new_rev[new_rev] = {
                "sequence": ev.get("sequence"),
                "timestamp": ev.get("timestamp"),
                "status": ev.get("status"),
                "revision": new_rev,
                "compaction_model": ev.get("compaction_model"),
                "trigger_source": ev.get("trigger_source"),
                "trigger_input_tokens": ev.get("trigger_input_tokens"),
                "trigger_output_tokens": ev.get("trigger_output_tokens"),
                "trigger_measured_tokens": ev.get("trigger_measured_tokens"),
                "trigger_threshold_tokens": ev.get("trigger_threshold_tokens"),
                "pre_msg_end": len(pre_msgs) if isinstance(pre_msgs, list) else None,
                "post_msg_end": len(post_msgs) if isinstance(post_msgs, list) else None,
            }
        elif et in ("episode_finished", "episode_failed"):
            res = ev.get("result") if isinstance(ev.get("result"), dict) else {}
            tmsgs = res.get("messages")
            if isinstance(tmsgs, list):
                t_rev = int(res.get("context_revision", rev))
                if t_rev not in segment_by_rev or len(tmsgs) >= len(segment_by_rev[t_rev]):
                    segment_by_rev[t_rev] = deepcopy(tmsgs)

    segments: list[dict[str, Any]] = []
    rev_to_seg_idx: dict[int, int] = {}
    for rev in sorted(segment_by_rev.keys()):
        rev_to_seg_idx[rev] = len(segments)
        segments.append(
            {
                "context_revision": rev,
                "messages": segment_by_rev[rev],
                "compaction": compaction_meta_by_new_rev.get(rev),
            }
        )

    # 2. 提取顶层唯一一份 tools 定义
    tools_schema: list[dict[str, Any]] = []
    for ev in ordered:
        if ev.get("event_type") == "llm_call" and ev.get("call_kind") == "agent":
            t = (ev.get("request") or {}).get("tools")
            if isinstance(t, list) and t:
                tools_schema = deepcopy(t)
                break

    # 3. 逐事件编码为基于切片索引的轻量步骤记录
    steps: list[dict[str, Any]] = []
    tool_events: list[dict[str, Any]] = []
    other_events: list[dict[str, Any]] = []
    last_msg_cursor: dict[int, int] = {}

    for ev in ordered:
        et = ev.get("event_type")
        rev = int(ev.get("context_revision", 0))

        if et in ("episode_started", "episode_finished", "episode_failed", "context_revision"):
            continue
        if et == "episode_resumed":
            # 仅保留最后一次 resumed 在顶层，若有多次续跑则早期记录放入 other_events
            if ev is resumed_ev:
                continue
            oe = {k: deepcopy(v) for k, v in ev.items() if k not in ("episode_id", "runtime_config_hash", "prefix_events")}
            other_events.append(oe)
            continue

        if et == "llm_call":
            req = ev.get("request") or {}
            preq = ev.get("provider_request")
            cm = ev.get("canonical_messages")
            if cm is None:
                cm = req.get("messages") or []
            tm = ev.get("transient_messages") or []
            resp = ev.get("response")
            accepted = bool(ev.get("accepted"))
            call_kind = ev.get("call_kind")

            step_rec: dict[str, Any] = {
                "sequence": ev.get("sequence"),
                "timestamp": ev.get("timestamp"),
                "context_revision": rev,
                "call_kind": call_kind,
                "attempt": ev.get("attempt"),
                "candidate_attempt": ev.get("candidate_attempt"),
                "accepted": accepted,
                "request_params": _strip_request_params(req, preq),
                "transient_messages": deepcopy(tm) if tm else [],
                "usage": deepcopy(ev.get("usage") or {}),
                "reasoning_tokens": ev.get("reasoning_tokens", 0),
                "finish_reason": ev.get("finish_reason"),
                "response_id": _extract_response_id(ev.get("raw_response")),
                "training_eligible": bool(ev.get("training_eligible", True)),
                "quality_warning": bool(ev.get("quality_warning", False)),
            }
            req_tools = req.get("tools")
            if isinstance(req_tools, list) and req_tools and req_tools != tools_schema:
                step_rec["tools_override"] = deepcopy(req_tools)

            for opt_k in (
                "candidate_assessment",
                "candidate_resolution",
                "turn_plan_audit",
                "fallback_baseline",
                "experiment_method",
                "experiment_config_hash",
                "teacher_artifact_hash",
                "error",
                "retryable",
                "provider_status_code",
            ):
                val = ev.get(opt_k)
                if val:
                    step_rec[opt_k] = deepcopy(val)

            seg_idx = rev_to_seg_idx.get(rev)
            if call_kind == "agent" and seg_idx is not None:
                seg_msgs = segments[seg_idx]["messages"]
                if len(cm) <= len(seg_msgs) and seg_msgs[: len(cm)] == cm:
                    step_rec["segment_idx"] = seg_idx
                    step_rec["input_msg_end"] = len(cm)
                    req_msgs = req.get("messages") or []
                    if req_msgs != (cm + tm):
                        step_rec["raw_request_messages_override"] = deepcopy(req_msgs)
                    if accepted and isinstance(resp, dict) and len(cm) < len(seg_msgs) and seg_msgs[len(cm)] == resp:
                        step_rec["response_msg_idx"] = len(cm)
                        last_msg_cursor[seg_idx] = len(cm) + 1
                    elif resp is not None:
                        step_rec["response_inline"] = deepcopy(resp)
                else:
                    step_rec["canonical_messages_inline"] = deepcopy(cm)
                    if resp is not None:
                        step_rec["response_inline"] = deepcopy(resp)
            else:
                if call_kind == "compaction":
                    if resp is not None:
                        step_rec["response_inline"] = deepcopy(resp)
                else:
                    step_rec["canonical_messages_inline"] = deepcopy(cm)
                    if resp is not None:
                        step_rec["response_inline"] = deepcopy(resp)

            steps.append(step_rec)
            continue

        if et == "tool_finished":
            seg_idx = rev_to_seg_idx.get(rev)
            msg = ev.get("message")
            te: dict[str, Any] = {
                "event_type": "tool_finished",
                "sequence": ev.get("sequence"),
                "timestamp": ev.get("timestamp"),
                "context_revision": rev,
                "tool_call_id": ev.get("tool_call_id"),
                "tool_name": ev.get("tool_name"),
                "status": ev.get("status"),
                "ok": ev.get("ok"),
                "error": ev.get("error"),
                "duration_ms": ev.get("duration_ms"),
            }
            te = {k: v for k, v in te.items() if v is not None or k in ("error",)}
            idx = None
            if seg_idx is not None and isinstance(msg, dict):
                hint = last_msg_cursor.get(seg_idx, 0)
                idx = _find_msg_index(segments[seg_idx]["messages"], msg, start_hint=hint)
            if idx is not None:
                te["segment_idx"] = seg_idx
                te["msg_idx"] = idx
                last_msg_cursor[seg_idx] = idx + 1
            elif msg is not None:
                te["message_inline"] = deepcopy(msg)
            tool_events.append(te)
            continue

        if et == "tool_started":
            tool_events.append(
                {
                    "event_type": "tool_started",
                    "sequence": ev.get("sequence"),
                    "timestamp": ev.get("timestamp"),
                    "context_revision": rev,
                    "tool_call_id": ev.get("tool_call_id"),
                    "tool_name": ev.get("tool_name"),
                    "arguments": deepcopy(ev.get("arguments")),
                }
            )
            continue

        if et == "finalization_started":
            seg_idx = rev_to_seg_idx.get(rev)
            msg = ev.get("message")
            oe = {k: deepcopy(v) for k, v in ev.items() if k not in ("episode_id", "runtime_config_hash", "message")}
            idx = None
            if seg_idx is not None and isinstance(msg, dict):
                idx = _find_msg_index(segments[seg_idx]["messages"], msg, start_hint=last_msg_cursor.get(seg_idx, 0))
            if idx is not None:
                oe["segment_idx"] = seg_idx
                oe["msg_idx"] = idx
            elif msg is not None:
                oe["message_inline"] = deepcopy(msg)
            other_events.append(oe)
            continue

        if et == "policy_bootstrap":
            seg_idx = rev_to_seg_idx.get(rev)
            bmsgs = ev.get("messages")
            oe = {k: deepcopy(v) for k, v in ev.items() if k not in ("episode_id", "runtime_config_hash", "messages")}
            if (
                seg_idx is not None
                and isinstance(bmsgs, list)
                and segments[seg_idx]["messages"][: len(bmsgs)] == bmsgs
            ):
                oe["segment_idx"] = seg_idx
                oe["msg_end"] = len(bmsgs)
            elif bmsgs is not None:
                oe["messages_inline"] = deepcopy(bmsgs)
            other_events.append(oe)
            continue

        oe = {k: deepcopy(v) for k, v in ev.items() if k not in ("episode_id", "runtime_config_hash")}
        other_events.append(oe)

    terminal_info = None
    if terminal_ev is not None:
        res = terminal_ev.get("result") if isinstance(terminal_ev.get("result"), dict) else {}
        t_rev = int(res.get("context_revision", terminal_ev.get("context_revision", 0)))
        tmsgs = res.get("messages")
        t_seg_idx = rev_to_seg_idx.get(t_rev)
        result_msg_end = None
        result_messages_inline = None
        if isinstance(tmsgs, list):
            if t_seg_idx is not None and segments[t_seg_idx]["messages"][: len(tmsgs)] == tmsgs:
                result_msg_end = len(tmsgs)
            else:
                result_messages_inline = deepcopy(tmsgs)
        terminal_info = {
            "event_type": terminal_ev.get("event_type"),
            "sequence": terminal_ev.get("sequence"),
            "timestamp": terminal_ev.get("timestamp"),
            "context_revision": terminal_ev.get("context_revision", t_rev),
            "status": terminal_ev.get("status") or res.get("status"),
            "error": terminal_ev.get("error") if terminal_ev.get("error") is not None else res.get("error"),
            "turns": res.get("turns"),
            "tool_calls": res.get("tool_calls"),
            "usage": deepcopy(res.get("usage")),
            "final_response": res.get("final_response"),
            "metadata": deepcopy(res.get("metadata")),
            "result_segment_idx": t_seg_idx,
            "result_msg_end": result_msg_end,
        }
        if result_messages_inline is not None:
            terminal_info["result_messages_inline"] = result_messages_inline

    resumed_info = None
    if resumed_ev is not None:
        resumed_info = {
            k: deepcopy(v)
            for k, v in resumed_ev.items()
            if k not in ("event_type", "episode_id", "runtime_config_hash", "prefix_events")
        }

    return {
        "schema_version": COMPACT_TRAJECTORY_SCHEMA_VERSION,
        "episode_id": ep_id,
        "attempt_index": attempt_index,
        "runtime_config_hash": config_hash,
        "status": terminal_info["status"] if terminal_info else "incomplete",
        "error": terminal_info["error"] if terminal_info else None,
        "started": (
            {
                "sequence": started_ev.get("sequence"),
                "timestamp": started_ev.get("timestamp"),
                "context_revision": started_ev.get("context_revision", 0),
                "episode": deepcopy(started_ev.get("episode")),
            }
            if started_ev
            else None
        ),
        "resumed": resumed_info,
        "tools": tools_schema,
        "segments": segments,
        "steps": steps,
        "tool_events": tool_events,
        "other_events": other_events,
        "terminal": terminal_info,
    }


def expand_compact_trajectory(record: dict[str, Any]) -> list[dict[str, Any]]:
    """将 compact-trajectory-v1 单条紧凑轨迹无损反向展开为标准滚动事件列表。"""
    ep_id = str(record["episode_id"])
    cfg_hash = record.get("runtime_config_hash")
    tools = record.get("tools") or []
    segments = record.get("segments") or []

    events: list[dict[str, Any]] = []

    started = record.get("started")
    if started:
        events.append(
            {
                "event_type": "episode_started",
                "episode_id": ep_id,
                "sequence": started.get("sequence", 1),
                "context_revision": started.get("context_revision", 0),
                "runtime_config_hash": cfg_hash,
                "timestamp": started.get("timestamp"),
                "episode": deepcopy(started.get("episode")),
            }
        )

    resumed = record.get("resumed")
    if resumed:
        events.append(
            {
                "event_type": "episode_resumed",
                "episode_id": ep_id,
                "runtime_config_hash": cfg_hash,
                **deepcopy(resumed),
            }
        )

    for i, seg in enumerate(segments):
        comp = seg.get("compaction")
        if comp:
            pre_full = segments[i - 1]["messages"] if i > 0 else []
            pre_end = comp.get("pre_msg_end")
            pre_msgs = deepcopy(pre_full[:pre_end]) if isinstance(pre_end, int) else deepcopy(pre_full)
            post_end = comp.get("post_msg_end")
            post_msgs = deepcopy(seg["messages"][:post_end]) if isinstance(post_end, int) else deepcopy(seg["messages"])
            events.append(
                {
                    "event_type": "context_revision",
                    "episode_id": ep_id,
                    "sequence": comp.get("sequence"),
                    "context_revision": seg.get("context_revision"),
                    "runtime_config_hash": cfg_hash,
                    "timestamp": comp.get("timestamp"),
                    "status": comp.get("status", "ok"),
                    "revision": comp.get("revision", seg.get("context_revision")),
                    "compaction_model": comp.get("compaction_model"),
                    "trigger_source": comp.get("trigger_source"),
                    "trigger_input_tokens": comp.get("trigger_input_tokens"),
                    "trigger_output_tokens": comp.get("trigger_output_tokens"),
                    "trigger_measured_tokens": comp.get("trigger_measured_tokens"),
                    "trigger_threshold_tokens": comp.get("trigger_threshold_tokens"),
                    "pre_messages": pre_msgs,
                    "post_messages": post_msgs,
                }
            )

    for st in record.get("steps") or []:
        if "segment_idx" in st and "input_msg_end" in st:
            seg_msgs = segments[st["segment_idx"]]["messages"]
            cm = deepcopy(seg_msgs[: st["input_msg_end"]])
        else:
            cm = deepcopy(st.get("canonical_messages_inline") or [])

        tm = deepcopy(st.get("transient_messages") or [])
        if "raw_request_messages_override" in st:
            req_msgs = deepcopy(st["raw_request_messages_override"])
        else:
            req_msgs = deepcopy(cm) + deepcopy(tm)

        req_params = deepcopy(st.get("request_params") or {})
        has_tools = bool(req_params.pop("has_tools", False))
        req: dict[str, Any] = {**req_params, "messages": req_msgs}
        if "tools_override" in st:
            req["tools"] = deepcopy(st["tools_override"])
        elif has_tools and tools:
            req["tools"] = deepcopy(tools)

        if "response_msg_idx" in st:
            resp = deepcopy(segments[st["segment_idx"]]["messages"][st["response_msg_idx"]])
        else:
            resp = deepcopy(st.get("response_inline"))

        raw_resp = {"id": st["response_id"]} if st.get("response_id") else {}
        preq_meta: dict[str, Any] = {}
        if "reasoning" in req_params:
            preq_meta["reasoning"] = deepcopy(req_params["reasoning"])

        ev: dict[str, Any] = {
            "event_type": "llm_call",
            "episode_id": ep_id,
            "sequence": st.get("sequence"),
            "context_revision": st.get("context_revision", 0),
            "runtime_config_hash": cfg_hash,
            "timestamp": st.get("timestamp"),
            "call_kind": st.get("call_kind"),
            "attempt": st.get("attempt"),
            "candidate_attempt": st.get("candidate_attempt"),
            "request": req,
            "provider_request": preq_meta or req,
            "raw_response": raw_resp,
            "response": resp,
            "usage": deepcopy(st.get("usage") or {}),
            "reasoning_tokens": st.get("reasoning_tokens", 0),
            "finish_reason": st.get("finish_reason"),
            "accepted": st.get("accepted"),
            "canonical_messages": cm,
            "transient_messages": tm,
            "training_eligible": st.get("training_eligible", True),
            "quality_warning": st.get("quality_warning", False),
            "candidate_assessment": deepcopy(st.get("candidate_assessment") or {}),
            "candidate_resolution": deepcopy(st.get("candidate_resolution") or {}),
            "turn_plan_audit": deepcopy(st.get("turn_plan_audit") or {}),
            "fallback_baseline": bool(st.get("fallback_baseline", False)),
            "experiment_method": st.get("experiment_method"),
            "experiment_config_hash": st.get("experiment_config_hash"),
            "teacher_artifact_hash": st.get("teacher_artifact_hash"),
        }
        if "error" in st:
            ev["error"] = st["error"]
        if "retryable" in st:
            ev["retryable"] = st["retryable"]
        if "provider_status_code" in st:
            ev["provider_status_code"] = st["provider_status_code"]
        events.append(ev)

    for te in record.get("tool_events") or []:
        ev = {
            "event_type": te["event_type"],
            "episode_id": ep_id,
            "sequence": te.get("sequence"),
            "context_revision": te.get("context_revision", 0),
            "runtime_config_hash": cfg_hash,
            "timestamp": te.get("timestamp"),
            "tool_call_id": te.get("tool_call_id"),
            "tool_name": te.get("tool_name"),
        }
        if te["event_type"] == "tool_started":
            ev["arguments"] = deepcopy(te.get("arguments"))
        else:
            if "status" in te:
                ev["status"] = te["status"]
            if "ok" in te:
                ev["ok"] = te["ok"]
            if "error" in te:
                ev["error"] = te["error"]
            if "duration_ms" in te:
                ev["duration_ms"] = te["duration_ms"]
            if "segment_idx" in te and "msg_idx" in te:
                msg = deepcopy(segments[te["segment_idx"]]["messages"][te["msg_idx"]])
                ev["message"] = msg
                ev["result"] = msg.get("content")
            elif "message_inline" in te:
                msg = deepcopy(te["message_inline"])
                ev["message"] = msg
                ev["result"] = msg.get("content")
        events.append(ev)

    for oe in record.get("other_events") or []:
        ev = {
            "episode_id": ep_id,
            "runtime_config_hash": cfg_hash,
            **deepcopy(oe),
        }
        if ev.get("event_type") == "finalization_started":
            if "segment_idx" in ev and "msg_idx" in ev:
                s_idx = ev.pop("segment_idx")
                m_idx = ev.pop("msg_idx")
                ev["message"] = deepcopy(segments[s_idx]["messages"][m_idx])
            elif "message_inline" in ev:
                ev["message"] = ev.pop("message_inline")
        elif ev.get("event_type") == "policy_bootstrap":
            if "segment_idx" in ev and "msg_end" in ev:
                s_idx = ev.pop("segment_idx")
                m_end = ev.pop("msg_end")
                ev["messages"] = deepcopy(segments[s_idx]["messages"][:m_end])
            elif "messages_inline" in ev:
                ev["messages"] = ev.pop("messages_inline")
        events.append(ev)

    term = record.get("terminal")
    if term:
        if "result_messages_inline" in term:
            final_msgs = deepcopy(term["result_messages_inline"])
        elif term.get("result_segment_idx") is not None and term.get("result_msg_end") is not None:
            final_msgs = deepcopy(segments[term["result_segment_idx"]]["messages"][: term["result_msg_end"]])
        else:
            final_msgs = deepcopy(segments[-1]["messages"]) if segments else []
        events.append(
            {
                "event_type": term["event_type"],
                "episode_id": ep_id,
                "sequence": term.get("sequence"),
                "context_revision": term.get("context_revision", 0),
                "runtime_config_hash": cfg_hash,
                "timestamp": term.get("timestamp"),
                "status": term.get("status"),
                "error": term.get("error"),
                "result": {
                    "episode_id": ep_id,
                    "status": term.get("status"),
                    "runtime_config_hash": cfg_hash,
                    "final_response": term.get("final_response"),
                    "messages": final_msgs,
                    "usage": deepcopy(term.get("usage")),
                    "turns": term.get("turns"),
                    "tool_calls": term.get("tool_calls"),
                    "context_revision": term.get("context_revision", 0),
                    "error": term.get("error"),
                    "metadata": deepcopy(term.get("metadata")),
                },
            }
        )

    events.sort(key=lambda e: int(e.get("sequence", 0)))
    return events


def extract_resume_state(
    record: dict[str, Any],
    *,
    include_time_finalized: bool = False,
) -> dict[str, Any] | None:
    """从已有 compact-trajectory-v1 轨迹记录中提取合法的断点续跑状态（resume_state）。

    - 若轨迹已正常 succeeded（且未开启 include_time_finalized），返回 None；
    - 若轨迹因超时（budget_exhausted）、网络/API 失败（failed）或中断而未完成，回退至最后一个
      全部 tool_calls 均已返回 tool_finished（含其后已成功完成的 context_revision）的干净检查点；
    - 若尚未完成任何一轮有效工具交互，返回 None（调用方直接从头重跑）。
    """
    if not is_compact_trajectory(record):
        raise ValueError("extract_resume_state expects a compact-trajectory-v1 record")

    status = record.get("status")
    if status == "succeeded":
        if not include_time_finalized:
            return None
        has_time_finalize = any(
            oe.get("event_type") == "finalization_started" and oe.get("reason") == "time_budget"
            for oe in (record.get("other_events") or [])
        )
        if not has_time_finalize:
            return None

    events, _ = prune_error_events(expand_compact_trajectory(record))
    if not events:
        return None

    # 若存在强制收尾边界，续跑回退点必须位于 finalization_started 之前
    cutoff_limit = len(events)
    for idx, ev in enumerate(events):
        if ev.get("event_type") in ("finalization_started", "budget_exhausted", "episode_finished", "episode_failed"):
            cutoff_limit = idx
            break

    working = events[:cutoff_limit]
    bootstrap_ev = next((ev for ev in working if ev.get("event_type") == "policy_bootstrap"), None)
    bootstrap_turns = int((bootstrap_ev or {}).get("copied_turns", 0) or 0)
    bootstrap_tools = int((bootstrap_ev or {}).get("copied_tool_calls", 0) or 0)

    seen_tool_ids: set[str] = set()
    if bootstrap_ev and isinstance(bootstrap_ev.get("messages"), list):
        for msg in bootstrap_ev["messages"]:
            if msg.get("role") == "tool" and msg.get("tool_call_id"):
                seen_tool_ids.add(str(msg["tool_call_id"]))

    # 寻找每一轮完整闭合（所有 tool_calls 均已有对应 tool_finished）的检查点下标
    checkpoint_idx: int | None = None
    if bootstrap_turns > 0 and bootstrap_ev is not None:
        checkpoint_idx = working.index(bootstrap_ev)

    completed_agent_turns = 0
    completed_tool_calls = 0

    agent_call_indices = [
        idx
        for idx, ev in enumerate(working)
        if ev.get("event_type") == "llm_call" and ev.get("call_kind") == "agent" and ev.get("accepted")
    ]

    for pos, call_idx in enumerate(agent_call_indices):
        call_ev = working[call_idx]
        resp = call_ev.get("response") or {}
        tcalls = resp.get("tool_calls") or []
        if not tcalls:
            # 无工具调用的终结回复无需继续推进工具检查点
            break
        expected_ids = [str(tc.get("id") or "") for tc in tcalls if tc.get("id")]
        if len(expected_ids) != len(tcalls):
            break

        next_call_idx = agent_call_indices[pos + 1] if pos + 1 < len(agent_call_indices) else len(working)
        found_ids: set[str] = set()
        last_tool_idx = call_idx
        for scan_idx in range(call_idx + 1, next_call_idx):
            sev = working[scan_idx]
            if sev.get("event_type") == "tool_finished":
                cid = str(sev.get("tool_call_id") or "")
                if cid in expected_ids:
                    found_ids.add(cid)
                    last_tool_idx = scan_idx

        if len(found_ids) != len(expected_ids):
            break

        completed_agent_turns += 1
        completed_tool_calls += len(expected_ids)
        seen_tool_ids.update(expected_ids)
        checkpoint_idx = last_tool_idx

        # 若该轮工具完成后紧接着已完成一次成功的 context_revision，也纳入检查点避免重复压缩
        for scan_idx in range(last_tool_idx + 1, next_call_idx):
            sev = working[scan_idx]
            if sev.get("event_type") == "context_revision" and sev.get("status") == "ok":
                checkpoint_idx = scan_idx

    total_turns = bootstrap_turns + completed_agent_turns
    total_tools = bootstrap_tools + completed_tool_calls
    if checkpoint_idx is None or total_turns == 0:
        return None

    prefix_events = deepcopy(working[: checkpoint_idx + 1])
    for seq, pev in enumerate(prefix_events, start=1):
        pev["sequence"] = seq

    # 重建检查点精确的上下文 messages、revision 与窗口 token 观测值
    last_ev = prefix_events[-1]
    if last_ev.get("event_type") == "context_revision" and last_ev.get("status") == "ok":
        checkpoint_messages = deepcopy(last_ev.get("post_messages") or [])
        revision = int(last_ev.get("revision", last_ev.get("context_revision", 0)) or 0)
        last_input_tokens: int | None = None
        last_output_tokens: int | None = None
    elif completed_agent_turns == 0 and bootstrap_ev is not None:
        checkpoint_messages = deepcopy(bootstrap_ev.get("messages") or [])
        revision = int(bootstrap_ev.get("context_revision", 0) or 0)
        last_input_tokens = None
        last_output_tokens = None
    else:
        last_agent_idx = max(
            idx
            for idx, ev in enumerate(prefix_events)
            if ev.get("event_type") == "llm_call" and ev.get("call_kind") == "agent" and ev.get("accepted")
        )
        last_agent = prefix_events[last_agent_idx]
        cm = deepcopy(last_agent.get("canonical_messages") or (last_agent.get("request") or {}).get("messages") or [])
        checkpoint_messages = cm + [deepcopy(last_agent["response"])]
        for tail_ev in prefix_events[last_agent_idx + 1 :]:
            if tail_ev.get("event_type") == "tool_finished" and isinstance(tail_ev.get("message"), dict):
                checkpoint_messages.append(deepcopy(tail_ev["message"]))
        revision = int(last_agent.get("context_revision", 0) or 0)
        u = last_agent.get("usage") or {}
        last_input_tokens = int(u.get("input_tokens", 0) or 0)
        last_output_tokens = int(u.get("output_tokens", 0) or 0)

    total_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0}
    for pev in prefix_events:
        if pev.get("event_type") == "llm_call":
            pu = pev.get("usage") or {}
            for k in total_usage:
                total_usage[k] += int(pu.get(k, 0) or 0)

    return {
        "messages": checkpoint_messages,
        "turns": total_turns,
        "tool_count": total_tools,
        "seen_tool_ids": sorted(seen_tool_ids),
        "revision": revision,
        "usage": total_usage,
        "last_input_tokens": last_input_tokens,
        "last_output_tokens": last_output_tokens,
        "prior_runtime_config_hash": record.get("runtime_config_hash"),
        "prefix_events": prefix_events,
    }


def _trajectory_rank(status: Any, has_terminal: bool, order: int) -> tuple[int, int]:
    """同一 episode 多次运行时的胜出优先级：最后一次 succeeded > budget_exhausted > 终态 > 未终结。"""
    if status == "succeeded":
        return (3, order)
    if status == "budget_exhausted":
        return (2, order)
    if has_terminal:
        return (1, order)
    return (0, order)


def deduplicate_trajectories(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """按 episode_id 去重，剔除报错或截断后被重跑/续跑覆盖的旧轨迹，仅保留最终有效轨迹。"""
    best_by_ep: dict[str, tuple[tuple[int, int], int, dict[str, Any]]] = {}
    for order, rec in enumerate(records):
        ep_id = str(rec.get("episode_id", ""))
        rank = _trajectory_rank(rec.get("status"), rec.get("terminal") is not None, order)
        prev = best_by_ep.get(ep_id)
        if prev is None or rank >= prev[0]:
            best_by_ep[ep_id] = (rank, order, rec)
    winners = sorted(best_by_ep.values(), key=lambda item: item[1])
    return [item[2] for item in winners]


def load_compact_trajectories(path: str | Path, *, deduplicate: bool = True) -> list[dict[str, Any]]:
    """从轨迹 JSONL(.gz) 文件加载紧凑轨迹记录（若文件包含旧版滚动事件也会自动聚合转换为紧凑格式）。"""
    source = Path(path)
    if not source.exists():
        return []
    opener = (lambda p: gzip.open(p, "rt", encoding="utf-8")) if source.suffix == ".gz" else (lambda p: p.open(encoding="utf-8"))
    compact_rows: list[dict[str, Any]] = []
    legacy_by_ep: dict[str, list[dict[str, Any]]] = {}
    with opener(source) as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"line {line_number}: expected JSON object")
            if is_compact_trajectory(row):
                compact_rows.append(row)
            else:
                ep_id = str(row.get("episode_id", ""))
                if row.get("event_type") == "episode_started" and int(row.get("sequence", 0)) == 1 and legacy_by_ep.get(ep_id):
                    compact_rows.append(compact_episode_events(legacy_by_ep.pop(ep_id)))
                legacy_by_ep.setdefault(ep_id, []).append(row)
                if row.get("event_type") in ("episode_finished", "episode_failed"):
                    compact_rows.append(compact_episode_events(legacy_by_ep.pop(ep_id)))
    for ep_id in sorted(legacy_by_ep):
        if legacy_by_ep[ep_id]:
            compact_rows.append(compact_episode_events(legacy_by_ep[ep_id]))
    return deduplicate_trajectories(compact_rows) if deduplicate else compact_rows


def deduplicate_trajectory_file(path: str | Path, *, fsync: bool = True) -> dict[str, int]:
    """原地原子去重紧凑轨迹 JSONL 文件；若无重复 episode_id 则零重写。"""
    target = Path(path)
    if not target.exists():
        return {"total": 0, "kept": 0, "dropped": 0}

    spans_by_ep: dict[str, list[tuple[tuple[int, int], int, int, int]]] = {}
    non_compact_found = False
    total = 0

    with target.open("rb") as fin:
        while True:
            offset = fin.tell()
            raw = fin.readline()
            if not raw:
                break
            if not raw.strip():
                continue
            row = json.loads(raw)
            if not is_compact_trajectory(row):
                non_compact_found = True
                break
            ep_id = str(row.get("episode_id", ""))
            rank = _trajectory_rank(row.get("status"), row.get("terminal") is not None, total)
            spans_by_ep.setdefault(ep_id, []).append((rank, total, offset, len(raw)))
            total += 1

    if non_compact_found:
        # 若旧文件混合了滚动事件，统一升级压实并去重写回
        cleaned = load_compact_trajectories(target, deduplicate=True)
        tmp = target.with_name(target.name + ".dedup.tmp")
        with tmp.open("w", encoding="utf-8") as fout:
            for rec in cleaned:
                fout.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            fout.flush()
            if fsync:
                os.fsync(fout.fileno())
        tmp.replace(target)
        return {"total": total, "kept": len(cleaned), "dropped": max(0, total - len(cleaned))}

    kept_count = len(spans_by_ep)
    if kept_count == total:
        return {"total": total, "kept": total, "dropped": 0}

    winners = [max(cands, key=lambda c: c[0]) for cands in spans_by_ep.values()]
    winners.sort(key=lambda c: c[1])

    tmp = target.with_name(target.name + ".dedup.tmp")
    with target.open("rb") as fin, tmp.open("wb") as fout:
        for _, _, offset, length in winners:
            fin.seek(offset)
            fout.write(fin.read(length))
        fout.flush()
        if fsync:
            os.fsync(fout.fileno())
    tmp.replace(target)
    return {"total": total, "kept": kept_count, "dropped": total - kept_count}
