from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from typing import Any


UPSTREAM_COMMIT = "72e8a44737aadabc8c3f9e5c7ea76883b9c7032f"
DEFAULT_SYSTEM_PROMPT = (
    "You are a research agent. Use the available tools when evidence is needed. "
    "Do not invent tool results. Return a concise, grounded final answer."
)


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    initial_backoff_seconds: float = 0.5
    max_backoff_seconds: float = 8.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.initial_backoff_seconds < 0 or self.max_backoff_seconds < 0:
            raise ValueError("retry backoff must not be negative")
        if self.initial_backoff_seconds > self.max_backoff_seconds:
            raise ValueError("initial_backoff_seconds must not exceed max_backoff_seconds")


@dataclass(frozen=True)
class ContextPolicy:
    max_input_tokens: int = 128_000
    compact_trigger_tokens: int = 112_000
    recent_messages: int = 8
    summary_max_tokens: int = 2_048

    def __post_init__(self) -> None:
        if not 0 < self.compact_trigger_tokens <= self.max_input_tokens:
            raise ValueError("compact_trigger_tokens must be within max_input_tokens")
        if self.recent_messages < 1:
            raise ValueError("invalid context policy")


@dataclass(frozen=True)
class RuntimeConfig:
    model: str
    endpoint: str = "http://127.0.0.1:8000/v1"
    api_key_env: str = "OPENAI_API_KEY"
    api_protocol: str = "chat_completions"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    system_prompt_version: str = "v1"
    tool_registry_version: str = "v1"
    temperature: float = 0.0
    top_p: float = 1.0
    max_output_tokens: int = 4_096
    max_turns: int = 32
    max_tool_calls: int = 64
    max_total_tokens: int | None = None
    time_budget_seconds: float = 900.0
    model_timeout_seconds: float = 120.0
    tool_timeout_seconds: float = 60.0
    tool_choice: str = "auto"
    native_fc_only: bool = True
    parallel_tool_calls: bool = True
    context: ContextPolicy = field(default_factory=ContextPolicy)
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    upstream_commit: str = UPSTREAM_COMMIT
    runtime_version: str = "0.1.0"
    extra_body: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if not self.api_key_env.strip():
            raise ValueError("api_key_env must not be empty")
        if self.api_protocol not in {"chat_completions", "responses"}:
            raise ValueError("api_protocol must be 'chat_completions' or 'responses'")
        if self.max_turns < 1 or self.max_tool_calls < 0:
            raise ValueError("invalid runtime budget")
        if self.time_budget_seconds <= 0 or self.model_timeout_seconds <= 0 or self.tool_timeout_seconds <= 0:
            raise ValueError("runtime and request timeouts must be positive")
        if self.upstream_commit in {"", "unlocked"}:
            raise ValueError("upstream_commit must be locked")

    def canonical_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def config_hash(self) -> str:
        payload = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RuntimeConfig":
        data = dict(value)
        if isinstance(data.get("context"), dict):
            context_data = dict(data["context"])
            # Backward compatibility for configs created before usage-only
            # compaction; this estimate is deliberately no longer used.
            context_data.pop("chars_per_token", None)
            data["context"] = ContextPolicy(**context_data)
        if isinstance(data.get("retry"), dict):
            data["retry"] = RetryPolicy(**data["retry"])
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RuntimeConfig":
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("PyYAML is required to load YAML configuration") from exc
        config_path = Path(path).resolve()
        with config_path.open(encoding="utf-8") as stream:
            value = yaml.safe_load(stream) or {}
        data = dict(value.get("runtime", value))
        prompt_file = data.pop("system_prompt_file", None)
        if prompt_file is not None:
            if "system_prompt" in data:
                raise ValueError("configure either system_prompt or system_prompt_file, not both")
            prompt_path = Path(str(prompt_file))
            if not prompt_path.is_absolute():
                prompt_path = config_path.parent / prompt_path
            data["system_prompt"] = prompt_path.read_text(encoding="utf-8").strip()
        return cls.from_dict(data)
