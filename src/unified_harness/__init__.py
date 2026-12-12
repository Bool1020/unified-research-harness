"""Public API for the unified research harness."""

from .runtime.config import CompactionModelConfig, ContextPolicy, RetryPolicy, RuntimeConfig
from .runtime.model_adapter import OpenAICompatibleProvider, OpenAIResponsesProvider, ProviderResponse, provider_for_config
from .runtime.react_runtime import run_episode
from .runtime.recorder import EventRecorder, JsonlEventRecorder, MemoryEventRecorder
from .runtime.tool_registry import Tool, ToolRegistry
from .runtime.trajectory_codec import (
    COMPACT_TRAJECTORY_SCHEMA_VERSION,
    compact_episode_events,
    expand_compact_trajectory,
    extract_resume_state,
    is_compact_trajectory,
    load_compact_trajectories,
)
from .schemas.episode import EpisodeInput, EpisodeResult, EpisodeStatus

__all__ = [
    "COMPACT_TRAJECTORY_SCHEMA_VERSION",
    "CompactionModelConfig",
    "EpisodeInput",
    "EpisodeResult",
    "EpisodeStatus",
    "EventRecorder",
    "JsonlEventRecorder",
    "MemoryEventRecorder",
    "OpenAICompatibleProvider",
    "OpenAIResponsesProvider",
    "ProviderResponse",
    "provider_for_config",
    "ContextPolicy",
    "RetryPolicy",
    "RuntimeConfig",
    "Tool",
    "ToolRegistry",
    "compact_episode_events",
    "expand_compact_trajectory",
    "extract_resume_state",
    "is_compact_trajectory",
    "load_compact_trajectories",
    "run_episode",
]

