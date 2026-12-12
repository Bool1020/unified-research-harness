from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import queue
from typing import Any, Callable, Iterable

from unified_harness.benchmarks.base import JsonlSink
from unified_harness.runtime.config import RuntimeConfig
from unified_harness.runtime.model_adapter import ModelProvider
from unified_harness.runtime.policy import EpisodePolicy
from unified_harness.runtime.react_runtime import run_episode
from unified_harness.runtime.recorder import EventRecorder
from unified_harness.runtime.tool_registry import ToolRegistry
from unified_harness.schemas.episode import EpisodeInput, EpisodeResult

from .manifest import Manifest, ManifestJob


_SENTINEL = object()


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
        samples_output: str | Path | None = None,
        judge_fn: Callable[[ManifestJob, EpisodeResult], dict[str, Any]] | None = None,
        judge_workers: int = 1,
        judgments_output: str | Path | None = None,
    ) -> None:
        if workers < 1:
            raise ValueError("workers must be at least 1")
        if judge_workers < 1:
            raise ValueError("judge_workers must be at least 1")
        self.config = config
        self.tools_factory = tools_factory
        self.provider_factory = provider_factory
        self.recorder = recorder
        self.manifest = manifest
        self.workers = workers
        self.max_attempts = max_attempts
        self.policy_factory = policy_factory
        self.run_config_hash = run_config_hash or config.config_hash
        self.samples_output = samples_output
        self.judge_fn = judge_fn
        self.judge_workers = judge_workers
        self.judgments_output = judgments_output

    def run(self, episodes: Iterable[EpisodeInput], *, rollouts: int = 1) -> dict[str, int]:
        self.manifest.seed(episodes, self.run_config_hash, rollouts=rollouts)
        self.manifest.recover_interrupted(self.run_config_hash)

        sample_sink = JsonlSink(self.samples_output) if self.samples_output is not None else None
        judgment_sink = JsonlSink(self.judgments_output) if self.judgments_output is not None else None
        judge_queue: queue.Queue[Any] | None = queue.Queue() if self.judge_fn is not None else None

        def judge_consumer() -> None:
            assert judge_queue is not None and self.judge_fn is not None
            while True:
                item = judge_queue.get()
                if item is _SENTINEL:
                    judge_queue.task_done()
                    return
                job, result = item
                try:
                    try:
                        judgment = self.judge_fn(job, result)
                    except Exception as exc:
                        judgment = {
                            "score": 0.0,
                            "matched": False,
                            "judge_error": f"{type(exc).__name__}: {exc}",
                        }
                    if judgment_sink is not None:
                        judgment_sink.write({
                            "sample_id": job.sample_id,
                            "rollout_id": job.rollout_id,
                            "episode_id": result.episode_id,
                            "status": result.status.value,
                            "runtime_config_hash": result.runtime_config_hash,
                            "answer": result.final_response,
                            "judgment": judgment,
                        })
                finally:
                    judge_queue.task_done()

        def worker() -> None:
            provider = self.provider_factory()
            tools = self.tools_factory()
            while True:
                job = self.manifest.claim(self.run_config_hash, max_attempts=self.max_attempts)
                if job is None:
                    return
                policy = self.policy_factory(job.episode) if self.policy_factory else None
                rstate = self.recorder.resume_state_for(job.episode.id) if job.attempts > 1 else None
                result = run_episode(
                    job.episode,
                    self.config,
                    tools,
                    self.recorder,
                    provider,
                    policy,
                    resume_state=rstate,
                )
                retry_failed = result.status.value != "succeeded" and job.attempts < self.max_attempts
                self.manifest.complete(job, result, retry_failed=retry_failed)
                # 终态轨迹（成功或不再重试）立即落盘并异步入队 Judge 消费者
                if not retry_failed:
                    if sample_sink is not None:
                        sample_sink.write({
                            "sample_id": job.sample_id,
                            "rollout_id": job.rollout_id,
                            "episode_id": result.episode_id,
                            "status": result.status.value,
                            "answer": result.final_response,
                            "error": result.error,
                            "turns": result.turns,
                            "tool_calls": result.tool_calls,
                            "usage": dict(result.usage),
                            "runtime_config_hash": result.runtime_config_hash,
                            "query": job.episode.query,
                            "metadata": dict(result.metadata),
                        })
                    if judge_queue is not None:
                        judge_queue.put((job, result))

        producer_error: BaseException | None = None
        if judge_queue is not None:
            with ThreadPoolExecutor(max_workers=self.judge_workers, thread_name_prefix="prod-judge") as judge_pool:
                consumer_futures = [judge_pool.submit(judge_consumer) for _ in range(self.judge_workers)]
                try:
                    with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="prod-sample") as pool:
                        futures = [pool.submit(worker) for _ in range(self.workers)]
                        for future in futures:
                            future.result()
                except BaseException as exc:
                    producer_error = exc
                finally:
                    for _ in range(self.judge_workers):
                        judge_queue.put(_SENTINEL)
                    for future in consumer_futures:
                        future.result()
        else:
            with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="prod-sample") as pool:
                futures = [pool.submit(worker) for _ in range(self.workers)]
                for future in futures:
                    future.result()

        if producer_error is not None:
            raise producer_error
        return self.manifest.counts(self.run_config_hash)
