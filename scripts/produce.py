#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from unified_harness.production import BatchRunner, Manifest, load_queries
from unified_harness.guidance import ExperimentConfig, ExperimentPolicyFactory, combined_run_hash
from unified_harness.runtime import JsonlEventRecorder, RuntimeConfig, provider_for_config
from unified_harness.tools import tools_from_yaml


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Produce research trajectories with crash-safe resume.")
    parser.add_argument("input", help="JSONL containing id/query/metadata")
    parser.add_argument("--config", default="configs/runtime.yaml")
    parser.add_argument("--tools-config", default="configs/tools.yaml")
    parser.add_argument("--experiment-config", help="Optional group-2/group-3 experiment YAML.")
    parser.add_argument("--events", default="runs/events.jsonl")
    parser.add_argument("--manifest", default="runs/manifest.sqlite3")
    parser.add_argument("--samples-output", help="Optional incremental JSONL written as each trajectory finishes.")
    parser.add_argument(
        "--workers",
        "--sample-workers",
        dest="workers",
        type=int,
        default=1,
        help="Concurrent worker threads for trajectory production.",
    )
    parser.add_argument("--judge-workers", type=int, default=1, help="Concurrent consumer threads when judging hook is attached.")
    parser.add_argument("--rollouts", type=int, default=1)
    parser.add_argument(
        "--no-recover-interrupted",
        action="store_true",
        help="Do not reset running jobs; use when adding workers to an active manifest.",
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.judge_workers < 1:
        parser.error("--judge-workers must be positive")

    config = RuntimeConfig.from_yaml(args.config)
    experiment = ExperimentConfig.from_yaml(args.experiment_config) if args.experiment_config else None
    policy_factory = ExperimentPolicyFactory(
        experiment, tools_factory=lambda: tools_from_yaml(args.tools_config),
        checkpoint_root=Path(str(args.events) + ".teacher"),
    ) if experiment else None
    runner = BatchRunner(
        config=config,
        tools_factory=lambda: tools_from_yaml(args.tools_config),
        provider_factory=lambda: provider_for_config(config),
        recorder=JsonlEventRecorder(args.events),
        manifest=Manifest(args.manifest),
        workers=args.workers,
        policy_factory=policy_factory,
        run_config_hash=combined_run_hash(config.config_hash, policy_factory.config_hash if policy_factory else None),
        samples_output=args.samples_output,
        judge_workers=args.judge_workers,
    )
    queries = load_queries(args.input, shard_index=args.shard_index, shard_count=args.shard_count)
    print(json.dumps(runner.run(
        queries,
        rollouts=args.rollouts,
        recover_interrupted=not args.no_recover_interrupted,
    ), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
