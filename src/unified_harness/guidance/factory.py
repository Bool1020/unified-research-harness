from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Callable
from urllib.parse import quote

from unified_harness.runtime.policy import EpisodePolicy
from unified_harness.runtime.tool_registry import ToolRegistry
from unified_harness.schemas.episode import EpisodeInput

from .config import ExperimentConfig
from .policies import SavedContextResumePolicy, TeacherPrefixOnlyPolicy, TrajectoryFunnelPolicy
from .saved_context import load_saved_context_artifact
from .teacher_prefix import load_teacher_artifact
from .teacher_continuation import TeacherContinuation


def combined_run_hash(runtime_config_hash: str, experiment_config_hash: str | None = None) -> str:
    if not experiment_config_hash:
        return runtime_config_hash
    return sha256(f"{runtime_config_hash}:{experiment_config_hash}".encode("utf-8")).hexdigest()


def artifact_filename(episode_id: str) -> str:
    return quote(episode_id, safe="") + ".json"


class ExperimentPolicyFactory:
    def __init__(
        self, config: ExperimentConfig, *, tools_factory: Callable[[], ToolRegistry] | None = None,
        checkpoint_root: Path | None = None,
    ):
        self.config = config
        self.tools_factory = tools_factory
        self.checkpoint_root = checkpoint_root
        if config.teacher_runtime and tools_factory is None:
            raise ValueError("teacher_runtime_config requires tools_factory")
        root = Path(config.artifact_root)
        if not root.is_dir():
            raise FileNotFoundError(f"teacher artifact directory does not exist: {root}")
        digest = sha256()
        for path in sorted(root.glob("*.json"), key=lambda item: item.name):
            digest.update(path.name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
        self.artifact_set_hash = digest.hexdigest()

    @property
    def config_hash(self) -> str:
        return sha256(
            f"{self.config.config_hash}:{self.artifact_set_hash}".encode("utf-8")
        ).hexdigest()

    def __call__(self, episode: EpisodeInput) -> EpisodePolicy:
        sample_id = str(episode.metadata.get("sample_id") or episode.id)
        root = Path(self.config.artifact_root)
        candidates = [root / artifact_filename(sample_id), root / f"{sample_id}.json"]
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"no teacher artifact for {sample_id!r} under {root}")
        if self.config.method == "saved_context_resume":
            artifact = load_saved_context_artifact(path)
            return SavedContextResumePolicy(artifact, self.config)
        artifact = load_teacher_artifact(path)
        if self.config.method == "teacher_prefix_only":
            return TeacherPrefixOnlyPolicy(artifact, self.config)
        continuation = None
        if self.config.teacher_runtime is not None:
            assert self.tools_factory is not None
            checkpoint = None
            if self.checkpoint_root is not None:
                checkpoint = self.checkpoint_root / self.config_hash / artifact_filename(episode.id)
            continuation = TeacherContinuation(
                artifact, self.config.teacher_runtime, self.tools_factory(), checkpoint=checkpoint,
            )
        return TrajectoryFunnelPolicy(artifact, self.config, continuation=continuation)
