from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from urllib.parse import quote

from unified_harness.runtime.policy import EpisodePolicy
from unified_harness.schemas.episode import EpisodeInput

from .config import ExperimentConfig
from .policies import SavedContextResumePolicy, TeacherPrefixOnlyPolicy, TrajectoryFunnelPolicy
from .saved_context import load_saved_context_artifact
from .teacher_prefix import load_teacher_artifact


def combined_run_hash(runtime_config_hash: str, experiment_config_hash: str | None = None) -> str:
    if not experiment_config_hash:
        return runtime_config_hash
    return sha256(f"{runtime_config_hash}:{experiment_config_hash}".encode("utf-8")).hexdigest()


def artifact_filename(episode_id: str) -> str:
    return quote(episode_id, safe="") + ".json"


class ExperimentPolicyFactory:
    def __init__(self, config: ExperimentConfig):
        self.config = config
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
        return TrajectoryFunnelPolicy(artifact, self.config)
