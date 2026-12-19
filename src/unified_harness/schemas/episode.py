from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class EpisodeStatus(str, Enum):
    PAUSED = "paused"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    BUDGET_EXHAUSTED = "budget_exhausted"
    REJECTED = "rejected"


@dataclass(frozen=True)
class EpisodeInput:
    id: str
    query: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("episode id must not be empty")
        if not self.query.strip():
            raise ValueError("episode query must not be empty")


@dataclass
class EpisodeResult:
    episode_id: str
    status: EpisodeStatus
    runtime_config_hash: str
    final_response: str | None
    messages: list[dict[str, Any]]
    usage: dict[str, int] = field(default_factory=dict)
    turns: int = 0
    tool_calls: int = 0
    context_revision: int = 0
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["status"] = self.status.value
        return result
