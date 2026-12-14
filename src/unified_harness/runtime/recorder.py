from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
import threading
from typing import Any, Iterable


COMPACT_TRAJECTORY_SCHEMA_VERSION = "compact-trajectory-v1"


def is_compact_trajectory(row: Any) -> bool:
    return isinstance(row, dict) and row.get("schema_version") == COMPACT_TRAJECTORY_SCHEMA_VERSION and "segments" in row


def deduplicate_trajectories(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """按 episode_id 去重，仅保留最终有效轨迹（优先最后一次 succeeded）。"""
    def _rank(rec: dict[str, Any], idx: int) -> tuple[int, int]:
        st = rec.get("status")
        tier = 3 if st == "succeeded" else (2 if st == "budget_exhausted" else int(rec.get("terminal") is not None))
        return (tier, idx)

    best: dict[str, tuple[tuple[int, int], int, dict[str, Any]]] = {}
    for order, rec in enumerate(records):
        ep_id, rank = str(rec.get("episode_id", "")), _rank(rec, order)
        if ep_id not in best or rank >= best[ep_id][0]:
            best[ep_id] = (rank, order, rec)
    return [item[2] for item in sorted(best.values(), key=lambda x: x[1])]


def load_trajectories(path: str | Path, *, deduplicate: bool = True) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return []
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt", encoding="utf-8") as stream:
        rows = list(iter_trajectories(json.loads(line) for line in stream if line.strip()))
    return deduplicate_trajectories(rows) if deduplicate else rows


def iter_trajectories(rows: Iterable[dict[str, Any]]) -> Iterable[dict[str, Any]]:
    """Convert legacy event logs before deduplicating complete attempts."""
    from .legacy import convert_episode

    pending: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if is_compact_trajectory(row):
            yield row
            continue
        if not row.get("event_type") or not row.get("episode_id"):
            raise ValueError("unknown trajectory format")
        eid = str(row["episode_id"])
        if row["event_type"] == "episode_started" and eid in pending:
            yield convert_episode(pending.pop(eid))
        pending.setdefault(eid, []).append(row)
        if row["event_type"] in {"episode_finished", "episode_failed"}:
            yield convert_episode(pending.pop(eid))
    for events in pending.values():
        yield convert_episode(events)


def extract_resume_state(record: dict[str, Any]) -> dict[str, Any] | None:
    """从紧凑轨迹切片提取最后一个闭合工具轮次的断点续跑状态。"""
    if not is_compact_trajectory(record) or record.get("status") == "succeeded" or not record.get("segments"):
        return None
    segments, steps = record["segments"], record.get("steps") or []
    fin_bound: tuple[int, int] | None = None
    boot_turns = boot_tools = boot_end = 0
    bootstrap = {}
    seen_ids: set[str] = set()
    for oe in record.get("other_events") or []:
        if oe.get("event_type") == "finalization_started" and "segment_idx" in oe and "msg_idx" in oe:
            fin_bound = (int(oe["segment_idx"]), int(oe["msg_idx"]))
        elif oe.get("event_type") == "policy_bootstrap":
            bootstrap = oe
            boot_turns, boot_tools, boot_end = int(oe.get("copied_turns") or 0), int(oe.get("copied_tool_calls") or 0), int(oe.get("msg_end") or 0)
            seen_ids.update(str(m["tool_call_id"]) for m in segments[0]["messages"][:boot_end] if m.get("role") == "tool" and m.get("tool_call_id"))

    best_seg: int | None = 0 if boot_turns > 0 else None
    best_end, best_pos, done_turns, done_tools = boot_end, 0, 0, 0
    for pos, st in enumerate(steps):
        if st.get("call_kind") != "agent" or not st.get("accepted"):
            continue
        s_idx, r_idx = st.get("segment_idx"), st.get("response_msg_idx")
        if s_idx is None or r_idx is None or not (0 <= s_idx < len(segments)) or (fin_bound and (s_idx, r_idx) >= fin_bound):
            break
        seg_msgs = segments[s_idx]["messages"]
        tcalls = seg_msgs[r_idx].get("tool_calls") or [] if r_idx < len(seg_msgs) else []
        expected = [str(tc.get("id") or "") for tc in tcalls if tc.get("id")]
        if not tcalls or len(expected) != len(tcalls):
            break
        found, cur = set(), r_idx + 1
        while cur < len(seg_msgs) and seg_msgs[cur].get("role") == "tool" and len(found) < len(expected):
            if (cid := str(seg_msgs[cur].get("tool_call_id") or "")) in expected:
                found.add(cid)
            cur += 1
        if len(found) != len(expected):
            break
        done_turns, done_tools, best_seg, best_end, best_pos = done_turns + 1, done_tools + len(expected), s_idx, cur, pos + 1
        seen_ids.update(expected)

    if best_seg is None or boot_turns + done_turns == 0:
        return None
    compacted = False
    if best_seg + 1 < len(segments) and isinstance((comp := segments[best_seg + 1].get("compaction") or {}).get("post_msg_end"), int) and comp.get("status") == "ok":
        best_seg, best_end, compacted = best_seg + 1, int(comp["post_msg_end"]), True

        for pos in range(best_pos, len(steps)):
            st = steps[pos]
            if st.get("segment_idx") == best_seg - 1 and st.get("call_kind") == "compaction" and st.get("accepted"):
                best_pos = pos + 1
                break

    prior_steps = deepcopy(steps[:best_pos])
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0}
    usage.update(bootstrap.get("copied_usage") or {})
    last_in = None if compacted else bootstrap.get("copied_last_input_tokens")
    last_out = None if compacted else bootstrap.get("copied_last_output_tokens")
    for st in prior_steps:
        u = st.get("usage") or {}
        for k in usage:
            usage[k] += int(u.get(k, 0) or 0)
        if not compacted and st.get("call_kind") == "agent" and st.get("accepted"):
            last_in, last_out = int(u.get("input_tokens", 0) or 0), int(u.get("output_tokens", 0) or 0)

    active = segments[best_seg]
    return {
        "messages": deepcopy(active["messages"][:best_end]),
        "turns": boot_turns + done_turns,
        "tool_count": boot_tools + done_tools,
        "seen_tool_ids": sorted(seen_ids),
        "revision": int(active.get("context_revision", 0) or 0),
        "usage": usage,
        "last_input_tokens": last_in,
        "last_output_tokens": last_out,
        "prior_segments": deepcopy(segments[:best_seg]),
        "active_compaction": deepcopy(active.get("compaction")),
        "prior_steps": prior_steps,
        "prior_tools": deepcopy(record.get("tools") or []),
        "prior_other_events": [deepcopy(oe) for oe in (record.get("other_events") or []) if oe.get("event_type") in {"policy_bootstrap", "guidance_fallback"}],
    }


class EventRecorder(ABC):
    @abstractmethod
    def record(self, trajectory: dict[str, Any]) -> None: ...
    def trajectories(self) -> dict[str, dict[str, Any]]: return {}
    def trajectory_for(self, episode_id: str) -> dict[str, Any] | None: return self.trajectories().get(episode_id)
    def resume_state_for(self, episode_id: str) -> dict[str, Any] | None:
        return extract_resume_state(t) if (t := self.trajectory_for(episode_id)) is not None else None


class MemoryEventRecorder(EventRecorder):
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def record(self, trajectory: dict[str, Any]) -> None:
        with self._lock:
            self.events = [r for r in self.events if r.get("episode_id") != trajectory.get("episode_id")]
            self.events.append(deepcopy(trajectory))

    def trajectories(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {str(r["episode_id"]): deepcopy(r) for r in self.events if r.get("episode_id")}


class JsonlEventRecorder(EventRecorder):
    """线程安全、支持 fsync 的精简轨迹 JSONL 录制器（单 episode 单行落盘，重跑自动原地去重）。"""

    def __init__(self, path: str | Path, *, fsync: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fsync = fsync
        self._lock = threading.Lock()
        self._written_ids: set[str] = set()
        if self.path.suffix == ".gz":
            raise ValueError("compressed trajectories are read-only, choose a new .jsonl output")
        if self.path.exists():
            with self.path.open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not is_compact_trajectory(row):
                        raise ValueError("legacy event logs are read-only, choose a new .jsonl output")
                    self._written_ids.add(str(row["episode_id"]))

    def _write_lines(self, target: Path, mode: str, payloads: Iterable[dict[str, Any]]) -> None:
        with target.open(mode, encoding="utf-8") as stream:
            for item in payloads:
                stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            if self.fsync:
                os.fsync(stream.fileno())

    def record(self, trajectory: dict[str, Any]) -> None:
        ep_id = str(trajectory.get("episode_id", ""))
        with self._lock:
            existed = ep_id in self._written_ids
            self._write_lines(self.path, "a", [trajectory])
            self._written_ids.add(ep_id)
            if existed:
                tmp = self.path.with_name(self.path.name + ".tmp")
                self._write_lines(tmp, "w", load_trajectories(self.path, deduplicate=True))
                tmp.replace(self.path)

    def trajectories(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {str(r["episode_id"]): r for r in load_trajectories(self.path, deduplicate=True) if r.get("episode_id")}
