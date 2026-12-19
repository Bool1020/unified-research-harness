from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Protocol

from unified_harness.schemas.episode import EpisodeInput


@dataclass(frozen=True)
class RuntimeSnapshot:
    episode: EpisodeInput
    messages: list[dict[str, Any]]
    turns: int
    tool_calls: int
    usage: dict[str, int]
    tools: list[dict[str, Any]]
    remaining_seconds: float | None = None


@dataclass
class BootstrapResult:
    messages: list[dict[str, Any]]
    copied_turns: int = 0
    copied_tool_calls: int = 0
    copied_usage: dict[str, int] = field(default_factory=dict)
    copied_context_revision: int = 0
    copied_last_input_tokens: int | None = None
    copied_last_output_tokens: int | None = None
    validation_mode: str = "assistant_tool_prefix"
    audit: dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnPlan:
    transient_messages: list[dict[str, Any]] = field(default_factory=list)
    retry_transient_messages: list[dict[str, Any]] = field(default_factory=list)
    max_candidates: int = 1
    tools_override: list[dict[str, Any]] | None = None
    tool_choice_override: str | None = None
    parallel_tool_calls_override: bool | None = None
    force_fallback: bool = False
    fallback_reason: str | None = None
    audit: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.max_candidates < 1:
            raise ValueError("max_candidates must be at least one")


@dataclass
class CandidateAssessment:
    safe: bool
    training_eligible: bool
    accept_immediately: bool
    quality_score: float = 0.0
    quality_warning: bool = False
    audit: dict[str, Any] = field(default_factory=dict)


@dataclass
class CandidateResolution:
    selected_index: int | None
    fallback: bool = False
    audit: dict[str, Any] = field(default_factory=dict)


class EpisodePolicy(Protocol):
    @property
    def identity(self) -> dict[str, Any]: ...

    def bootstrap(
        self,
        episode: EpisodeInput,
        base_messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> BootstrapResult: ...

    def prepare_turn(self, snapshot: RuntimeSnapshot) -> TurnPlan: ...

    def assess_candidate(
        self,
        snapshot: RuntimeSnapshot,
        plan: TurnPlan,
        candidate: dict[str, Any],
        attempt: int,
    ) -> CandidateAssessment: ...

    def resolve_candidates(self, assessments: list[CandidateAssessment]) -> CandidateResolution: ...

    def activate_fallback(self, snapshot: RuntimeSnapshot, resolution: CandidateResolution) -> dict[str, Any]: ...


class NoGuidancePolicy:
    """Default policy: preserve the standalone runtime's original behavior."""

    @property
    def identity(self) -> dict[str, Any]:
        return {}

    def bootstrap(
        self,
        episode: EpisodeInput,
        base_messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> BootstrapResult:
        return BootstrapResult(messages=deepcopy(base_messages))

    def prepare_turn(self, snapshot: RuntimeSnapshot) -> TurnPlan:
        return TurnPlan()

    def assess_candidate(
        self,
        snapshot: RuntimeSnapshot,
        plan: TurnPlan,
        candidate: dict[str, Any],
        attempt: int,
    ) -> CandidateAssessment:
        return CandidateAssessment(safe=True, training_eligible=True, accept_immediately=True)

    def resolve_candidates(self, assessments: list[CandidateAssessment]) -> CandidateResolution:
        return CandidateResolution(selected_index=0)

    def activate_fallback(self, snapshot: RuntimeSnapshot, resolution: CandidateResolution) -> dict[str, Any]:
        return {}
