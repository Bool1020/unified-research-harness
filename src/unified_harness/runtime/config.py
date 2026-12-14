from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from typing import Any


UPSTREAM_COMMIT = "72e8a44737aadabc8c3f9e5c7ea76883b9c7032f"
REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
PROVIDER_PROFILES = {"auto", "openai", "vllm", "generic"}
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
class CompactionModelConfig:
    """Independent model and parameter overrides for context compaction."""

    # 未指定的连接/模型字段自动继承自 RuntimeConfig，既可复用被测模型也可指定独立压缩模型
    model: str | None = None
    endpoint: str | None = None
    api_key_env: str | None = None
    api_protocol: str | None = None
    provider_profile: str = "auto"
    temperature: float = 0.0
    top_p: float | None = None
    max_output_tokens: int | None = None
    timeout_seconds: float | None = None
    retry: RetryPolicy | None = None
    # Unified reasoning controls. Providers translate these to their wire format:
    # Responses -> reasoning.{effort,summary}; Chat -> reasoning_effort;
    # vLLM additionally supports chat_template_kwargs and thinking_token_budget.
    reasoning_effort: str | None = None
    reasoning_summary: str | None = None
    thinking_enabled: bool | None = None
    thinking_budget_tokens: int | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.model is not None and not self.model.strip():
            raise ValueError("compaction model must not be empty when configured")
        if self.endpoint is not None and not self.endpoint.strip():
            raise ValueError("compaction endpoint must not be empty when configured")
        if self.api_key_env is not None and not self.api_key_env.strip():
            raise ValueError("compaction api_key_env must not be empty when configured")
        if self.api_protocol is not None and self.api_protocol not in {"chat_completions", "responses"}:
            raise ValueError("compaction api_protocol must be 'chat_completions' or 'responses'")
        if self.provider_profile not in PROVIDER_PROFILES:
            raise ValueError(f"compaction provider_profile must be one of {sorted(PROVIDER_PROFILES)}")
        if self.reasoning_effort is not None and self.reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"compaction reasoning_effort must be one of {sorted(REASONING_EFFORTS)}")
        if self.reasoning_summary is not None and not self.reasoning_summary.strip():
            raise ValueError("compaction reasoning_summary must not be empty when configured")
        if self.thinking_budget_tokens is not None and self.thinking_budget_tokens < 1:
            raise ValueError("compaction thinking_budget_tokens must be positive")
        if self.max_output_tokens is not None and self.max_output_tokens < 1:
            raise ValueError("compaction max_output_tokens must be positive")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ValueError("compaction timeout_seconds must be positive")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "CompactionModelConfig":
        data = dict(value)
        if isinstance(data.get("retry"), dict):
            data["retry"] = RetryPolicy(**data["retry"])
        return cls(**data)

    @property
    def effective_provider_profile(self) -> str:
        if self.provider_profile != "auto":
            return self.provider_profile
        endpoint = (self.endpoint or "").casefold()
        return "openai" if "api.openai.com" in endpoint else "generic"


@dataclass(frozen=True)
class ContextPolicy:
    max_input_tokens: int = 128_000
    compact_trigger_tokens: int = 112_000
    recent_messages: int = 8
    summary_max_tokens: int = 16_384
    compaction_model: CompactionModelConfig | None = None

    def __post_init__(self) -> None:
        if not 0 < self.compact_trigger_tokens <= self.max_input_tokens:
            raise ValueError("compact_trigger_tokens must be within max_input_tokens")
        if self.recent_messages < 1:
            raise ValueError("invalid context policy")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ContextPolicy":
        context_data = dict(value)
        # 兼容历史配置中遗留的 chars_per_token 字段，不再用于触发估算
        context_data.pop("chars_per_token", None)
        raw_compaction = context_data.get("compaction_model")
        if isinstance(raw_compaction, str):
            context_data["compaction_model"] = CompactionModelConfig(model=raw_compaction)
        elif isinstance(raw_compaction, dict):
            context_data["compaction_model"] = CompactionModelConfig.from_dict(raw_compaction)
        return cls(**context_data)


@dataclass(frozen=True)
class RuntimeConfig:
    model: str
    endpoint: str = "http://127.0.0.1:8000/v1"
    api_key_env: str = "OPENAI_API_KEY"
    api_protocol: str = "chat_completions"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    system_prompt_version: str = "v1"
    temperature: float = 0.0
    top_p: float = 1.0
    max_output_tokens: int = 65_536
    max_turns: int = 50
    max_tool_calls: int | None = None
    max_total_tokens: int | None = None
    # 默认不限制单题总时长与模型请求超时（设为 null）；若显式设置总时长则预留末尾 5 分钟强制收尾
    time_budget_seconds: float | None = None
    finalization_reserve_seconds: float = 300.0
    model_timeout_seconds: float | None = None
    tool_timeout_seconds: float = 120.0
    tool_choice: str = "auto"
    native_fc_only: bool = True
    parallel_tool_calls: bool = True
    context: ContextPolicy = field(default_factory=ContextPolicy)
    retry: RetryPolicy = field(
        default_factory=lambda: RetryPolicy(max_attempts=5, initial_backoff_seconds=2.0, max_backoff_seconds=30.0)
    )
    tool_retry: RetryPolicy = field(
        default_factory=lambda: RetryPolicy(max_attempts=3, initial_backoff_seconds=1.0, max_backoff_seconds=10.0)
    )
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
        if self.max_turns < 1 or (self.max_tool_calls is not None and self.max_tool_calls < 0):
            raise ValueError("invalid runtime budget")
        if (
            (self.time_budget_seconds is not None and self.time_budget_seconds <= 0)
            or (self.model_timeout_seconds is not None and self.model_timeout_seconds <= 0)
            or self.tool_timeout_seconds <= 0
        ):
            raise ValueError("runtime and request timeouts must be positive")
        if self.finalization_reserve_seconds < 0:
            raise ValueError("finalization_reserve_seconds must not be negative")
        if self.time_budget_seconds is not None and self.finalization_reserve_seconds >= self.time_budget_seconds:
            raise ValueError("finalization_reserve_seconds must be less than time_budget_seconds")
        if self.upstream_commit in {"", "unlocked"}:
            raise ValueError("upstream_commit must be locked")

    def resolved_compaction_config(self) -> CompactionModelConfig:
        """Return a fully populated compaction config inheriting unset fields from RuntimeConfig."""
        override = self.context.compaction_model
        return CompactionModelConfig(
            model=(override.model if override and override.model is not None else self.model),
            endpoint=(override.endpoint if override and override.endpoint is not None else self.endpoint),
            api_key_env=(override.api_key_env if override and override.api_key_env is not None else self.api_key_env),
            api_protocol=(override.api_protocol if override and override.api_protocol is not None else self.api_protocol),
            provider_profile=(override.provider_profile if override is not None else "auto"),
            temperature=(override.temperature if override is not None else 0.0),
            top_p=(override.top_p if override is not None else None),
            max_output_tokens=(
                override.max_output_tokens
                if override and override.max_output_tokens is not None
                else self.context.summary_max_tokens
            ),
            timeout_seconds=(
                override.timeout_seconds
                if override and override.timeout_seconds is not None
                else self.model_timeout_seconds
            ),
            retry=(override.retry if override and override.retry is not None else self.retry),
            reasoning_effort=(override.reasoning_effort if override is not None else None),
            reasoning_summary=(override.reasoning_summary if override is not None else None),
            thinking_enabled=(override.thinking_enabled if override is not None else None),
            thinking_budget_tokens=(override.thinking_budget_tokens if override is not None else None),
            extra_body=(dict(override.extra_body) if override is not None else {}),
        )

    @property
    def uses_separate_compaction_provider(self) -> bool:
        resolved = self.resolved_compaction_config()
        return (
            resolved.endpoint != self.endpoint
            or resolved.api_key_env != self.api_key_env
            or resolved.api_protocol != self.api_protocol
        )

    def canonical_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def config_hash(self) -> str:
        payload = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RuntimeConfig":
        data = dict(value)
        data.pop("tool_registry_version", None)  # Legacy YAML
        if isinstance(data.get("context"), dict):
            data["context"] = ContextPolicy.from_dict(data["context"])
        if isinstance(data.get("retry"), dict):
            data["retry"] = RetryPolicy(**data["retry"])
        if isinstance(data.get("tool_retry"), dict):
            data["tool_retry"] = RetryPolicy(**data["tool_retry"])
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
