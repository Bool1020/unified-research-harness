from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable

from unified_harness.runtime.config import RuntimeConfig
from unified_harness.runtime.model_adapter import ModelProvider
from unified_harness.runtime.policy import EpisodePolicy
from unified_harness.runtime.react_runtime import run_episode
from unified_harness.runtime.recorder import EventRecorder
from unified_harness.runtime.tool_registry import ToolRegistry
from unified_harness.schemas.episode import EpisodeInput

from .manifest import Manifest


class BatchRunner:
    def __init__(
        self,
        *,
        config: RuntimeConfig,
        tools_factory: Callable[[], ToolRegistry],
        provider_factory: Callable[[], ModelProvider],
        recorder: EventRecorder,
        manifest: Manifest,
        workers: int = 1,
        max_attempts: int = 3,
        policy_factory: Callable[[EpisodeInput], EpisodePolicy] | None = None,
        run_config_hash: str | None = None,
    ) -> None:
        self.config = config
        self.tools_factory = tools_factory
        self.provider_factory = provider_factory
        self.recorder = recorder
        self.manifest = manifest
        self.workers = workers
        self.max_attempts = max_attempts
        self.policy_factory = policy_factory
        self.run_config_hash = run_config_hash or config.config_hash

    def run(self, episodes: Iterable[EpisodeInput], *, rollouts: int = 1) -> dict[str, int]:
        self.manifest.seed(episodes, self.run_config_hash, rollouts=rollouts)
        self.manifest.recover_interrupted(self.run_config_hash)

        def worker() -> None:
            provider = self.provider_factory()
            tools = self.tools_factory()
            while True:
                job = self.manifest.claim(self.run_config_hash, max_attempts=self.max_attempts)
                if job is None:
                    return
                policy = self.policy_factory(job.episode) if self.policy_factory else None
                result = run_episode(job.episode, self.config, tools, self.recorder, provider, policy)
                self.manifest.complete(
                    job,
                    result,
                    retry_failed=result.status.value != "succeeded" and job.attempts < self.max_attempts,
                )

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = [pool.submit(worker) for _ in range(self.workers)]
            for future in futures:
                future.result()
        return self.manifest.counts(self.run_config_hash)
