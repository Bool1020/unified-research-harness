from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
import json
import os
from pathlib import Path
import threading
from typing import Any

from unified_harness.schemas.events import CanonicalEvent


class EventRecorder(ABC):
    @abstractmethod
    def record(self, event: CanonicalEvent) -> None:
        ...

    def events_for(self, episode_id: str) -> list[dict[str, Any]]:
        return []


class MemoryEventRecorder(EventRecorder):
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def record(self, event: CanonicalEvent) -> None:
        with self._lock:
            self.events.append(deepcopy(event.to_dict()))

    def events_for(self, episode_id: str) -> list[dict[str, Any]]:
        return [deepcopy(row) for row in self.events if row["episode_id"] == episode_id]


class JsonlEventRecorder(EventRecorder):
    """Append-only, fsync-backed event writer safe for multiple worker threads."""

    def __init__(self, path: str | Path, *, fsync: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fsync = fsync
        self._lock = threading.Lock()

    def record(self, event: CanonicalEvent) -> None:
        line = json.dumps(event.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()
            if self.fsync:
                os.fsync(stream.fileno())

    def events_for(self, episode_id: str) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows = []
        with self.path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    if row.get("episode_id") == episode_id:
                        rows.append(row)
        return rows
