from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from unified_harness.runtime.config import RetryPolicy


@dataclass(frozen=True)
class GuidanceCallConfig:
    model: str
    endpoint: str
    api_key_env: str = "OPENAI_API_KEY"
    api_protocol: str = "chat_completions"
    temperature: float = 0.0
    max_output_tokens: int = 2_048
    timeout_seconds: float | None = None
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    extra_body: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.model or not self.endpoint or not self.api_key_env:
            raise ValueError("guidance model, endpoint, and api_key_env are required")
        if self.api_protocol not in {"chat_completions", "responses"}:
            raise ValueError("unsupported guidance api_protocol")
        if self.max_output_tokens < 1 or (self.timeout_seconds is not None and self.timeout_seconds <= 0):
            raise ValueError("invalid guidance request budget")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "GuidanceCallConfig":
        data = dict(value)
        if isinstance(data.get("retry"), dict):
            data["retry"] = RetryPolicy(**data["retry"])
        return cls(**data)


@dataclass(frozen=True)
class ExperimentConfig:
    method: str
    artifact_root: str
    expected_effort: str | None = None
    reminder_role: str = "system"
    max_guided_candidates: int = 3
    controller: GuidanceCallConfig | None = None
    guard: GuidanceCallConfig | None = None

    def __post_init__(self) -> None:
        methods = {"teacher_prefix_only", "trajectory_funnel_teacher_prefix", "saved_context_resume"}
        if self.method not in methods:
            raise ValueError(f"experiment method must be one of {sorted(methods)}")
        if self.reminder_role not in {"system", "developer", "user"}:
            raise ValueError("reminder_role must be system, developer, or user")
        if not 1 <= self.max_guided_candidates <= 3:
            raise ValueError("max_guided_candidates must be between one and three")
        if self.method == "trajectory_funnel_teacher_prefix" and (self.controller is None or self.guard is None):
            raise ValueError("trajectory_funnel_teacher_prefix requires controller and guard configs")

    def canonical_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # Storage location is operational, not experimental semantics. The
        # factory separately fingerprints artifact contents.
        data["artifact_root"] = "<artifact-root>"
        return data

    @property
    def config_hash(self) -> str:
        raw = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return sha256(raw.encode("utf-8")).hexdigest()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is required to load YAML configuration") from exc
        source = Path(path).resolve()
        value = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
        data = dict(value.get("experiment", value))
        data.pop("tool_registry_version", None)  # Legacy YAML
        root = Path(str(data["artifact_root"]))
        if not root.is_absolute():
            root = (source.parent / root).resolve()
        data["artifact_root"] = str(root)
        for key in ("controller", "guard"):
            if isinstance(data.get(key), dict):
                data[key] = GuidanceCallConfig.from_dict(data[key])
        return cls(**data)
