from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ValidationResult:
    valid_for_step: bool
    valid_for_episode: bool
    reason_codes: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """Backward-compatible strict validity (safe for full episodes)."""
        return self.valid_for_episode


@dataclass
class SFTStep:
    episode_id: str
    sequence: int
    context_revision: int
    runtime_config_hash: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    assistant: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class SFTEpisode:
    episode_id: str
    runtime_config_hash: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class RejectedSample:
    episode_id: str
    runtime_config_hash: str | None
    export: str
    reason_codes: list[str]
    details: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

