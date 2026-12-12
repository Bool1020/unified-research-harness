from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
import json
import os
from pathlib import Path
import threading
from typing import Any

from unified_harness.schemas.events import CanonicalEvent

from .trajectory_codec import (
    compact_episode_events,
    deduplicate_trajectory_file,
    expand_compact_trajectory,
    extract_resume_state,
    load_compact_trajectories,
    strip_in_memory_event_redundancy,
)


class EventRecorder(ABC):
    @abstractmethod
    def record(self, event: CanonicalEvent) -> None:
        ...

    def events_for(self, episode_id: str) -> list[dict[str, Any]]:
        return []

    def trajectory_for(self, episode_id: str) -> dict[str, Any] | None:
        return None

    def trajectories(self) -> dict[str, dict[str, Any]]:
        return {}

    def resume_state_for(
        self,
        episode_id: str,
        *,
        include_time_finalized: bool = False,
    ) -> dict[str, Any] | None:
        record = self.trajectory_for(episode_id)
        if record is None:
            return None
        return extract_resume_state(record, include_time_finalized=include_time_finalized)

    def flush_incomplete(self) -> int:
        return 0


class MemoryEventRecorder(EventRecorder):
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def record(self, event: CanonicalEvent) -> None:
        with self._lock:
            self.events.append(deepcopy(event.to_dict()))

    def events_for(self, episode_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [deepcopy(row) for row in self.events if row["episode_id"] == episode_id]

    def trajectory_for(self, episode_id: str) -> dict[str, Any] | None:
        rows = self.events_for(episode_id)
        if not rows:
            return None
        return compact_episode_events(rows)


class JsonlEventRecorder(EventRecorder):
    """线程安全、支持 fsync 的紧凑轨迹落盘录制器。

    落盘直接输出清洗后的 `compact-trajectory-v1` 格式（每条轨迹占 1 行）：
    - 去除逐轮滚动历史重复与 `request`/`provider_request`/`canonical_messages` 三份冗余；
    - 自动剔除 API 重试与报错请求事件并保持连续 `sequence`；
    - 同一 `episode_id` 重跑或断点续跑完成时自动原地去重覆盖旧失败/截断记录。
    """

    def __init__(self, path: str | Path, *, fsync: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fsync = fsync
        self._lock = threading.Lock()
        self._buffers: dict[str, list[dict[str, Any]]] = {}
        self._attempt_counts: dict[str, int] = {}
        self._written_ids: set[str] = set()
        if self.path.exists() and self.path.stat().st_size > 0:
            for rec in load_compact_trajectories(self.path, deduplicate=False):
                ep_id = str(rec.get("episode_id", ""))
                if ep_id:
                    self._written_ids.add(ep_id)
                    self._attempt_counts[ep_id] = self._attempt_counts.get(ep_id, 0) + 1

    def _write_compact_locked(self, episode_id: str, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        idx = self._attempt_counts.get(episode_id, 0)
        self._attempt_counts[episode_id] = idx + 1
        compact_row = compact_episode_events(events, attempt_index=idx, drop_error_events=True)
        line = json.dumps(compact_row, ensure_ascii=False, separators=(",", ":")) + "\n"
        already_existed = episode_id in self._written_ids
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()
            if self.fsync:
                os.fsync(stream.fileno())
        self._written_ids.add(episode_id)
        if already_existed:
            deduplicate_trajectory_file(self.path, fsync=self.fsync)

    def record(self, event: CanonicalEvent) -> None:
        row = strip_in_memory_event_redundancy(event.to_dict())
        ep_id = str(row.get("episode_id", ""))
        et = row.get("event_type")
        with self._lock:
            if et == "episode_started" and int(row.get("sequence", 0)) == 1 and self._buffers.get(ep_id):
                self._write_compact_locked(ep_id, self._buffers.pop(ep_id))
            buf = self._buffers.setdefault(ep_id, [])
            buf.append(row)
            if et in ("episode_finished", "episode_failed"):
                finished = self._buffers.pop(ep_id)
                self._write_compact_locked(ep_id, finished)

    def flush_incomplete(self) -> int:
        flushed = 0
        with self._lock:
            for ep_id in sorted(list(self._buffers.keys())):
                evs = self._buffers.pop(ep_id)
                if evs:
                    self._write_compact_locked(ep_id, evs)
                    flushed += 1
        return flushed

    def trajectories(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        with self._lock:
            rows = load_compact_trajectories(self.path, deduplicate=True)
        return {str(row.get("episode_id", "")): row for row in rows if row.get("episode_id")}

    def trajectory_for(self, episode_id: str) -> dict[str, Any] | None:
        saved = self.trajectories().get(episode_id)
        if saved is not None:
            return saved
        with self._lock:
            if self._buffers.get(episode_id):
                return compact_episode_events(deepcopy(self._buffers[episode_id]))
        return None

    def events_for(self, episode_id: str) -> list[dict[str, Any]]:
        rec = self.trajectory_for(episode_id)
        if rec is None:
            return []
        return expand_compact_trajectory(rec)
