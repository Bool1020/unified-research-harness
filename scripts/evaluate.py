#!/usr/bin/env python3
from __future__ import annotations

import argparse
from itertools import islice
import json
from pathlib import Path

from dotenv import load_dotenv

from unified_harness.benchmarks import (
    BrowseCompAdapter,
    DeepSearchQAAdapter,
    LLMJudgeConfig,
    WideSearchAdapter,
    XBenchSearchAdapter,
    build_official_judge,
    evaluate,
)
from unified_harness.guidance import ExperimentConfig, ExperimentPolicyFactory
from unified_harness.runtime import JsonlEventRecorder, RuntimeConfig, provider_for_config
from unified_harness.tools import tools_from_yaml


ADAPTERS = {
    "browsecomp": BrowseCompAdapter,
    "deepsearchqa": DeepSearchQAAdapter,
    "widesearch": WideSearchAdapter,
    "xbench-search": XBenchSearchAdapter,
}


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Evaluate a benchmark through the production-identical runtime.")
    parser.add_argument("benchmark", choices=sorted(ADAPTERS))
    parser.add_argument("dataset")
    parser.add_argument("--config", default="configs/runtime.yaml")
    parser.add_argument("--tools-config", default="configs/tools.yaml")
    parser.add_argument("--experiment-config", help="Optional group-2/group-3 experiment YAML.")
    parser.add_argument("--judge-config", help="Optional official semantic LLM Judge YAML.")
    parser.add_argument("--gold-dir", help="Directory containing <instance_id>.csv gold tables (for WideSearch).")
    parser.add_argument("--events", default="runs/evaluation-events.jsonl")
    parser.add_argument("--output", default="runs/evaluation-report.json")
    parser.add_argument(
        "--samples-output",
        help="Incremental JSONL written as each episode finishes (defaults to <output>.samples.jsonl).",
    )
    parser.add_argument(
        "--no-samples-output",
        action="store_true",
        help="Disable automatic incremental sample JSONL persistence.",
    )
    parser.add_argument(
        "--judgments-output",
        help="Optional incremental JSONL written as each judgment finishes.",
    )
    parser.add_argument("--skip-judge", action="store_true", help="Only run sampling and defer judging to offline re-grading.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing compact trajectories and incremental outputs.")
    parser.add_argument(
        "--sample-workers",
        "--workers",
        dest="sample_workers",
        type=int,
        default=1,
        help="Concurrent worker threads for episode sampling.",
    )
    parser.add_argument(
        "--judge-workers",
        type=int,
        default=1,
        help="Concurrent consumer threads for asynchronous judging.",
    )
    parser.add_argument("--production-config-hash")
    parser.add_argument("--sample-id", help="Run only the benchmark sample with this ID.")
    parser.add_argument("--limit", type=int, help="Run at most this many selected samples.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.sample_workers < 1:
        parser.error("--sample-workers must be positive")
    if args.judge_workers < 1:
        parser.error("--judge-workers must be positive")

    config = RuntimeConfig.from_yaml(args.config)
    experiment = ExperimentConfig.from_yaml(args.experiment_config) if args.experiment_config else None
    policy_factory = ExperimentPolicyFactory(
        experiment, tools_factory=lambda: tools_from_yaml(args.tools_config),
        checkpoint_root=Path(str(args.events) + ".teacher"),
    ) if experiment else None

    judge_fn = None
    judge_client = None
    judge_cfg = None
    if args.judge_config and not args.skip_judge:
        judge_cfg = LLMJudgeConfig.from_yaml(args.judge_config)
        judge_fn, judge_client = build_official_judge(
            args.benchmark,
            judge_cfg,
            gold_dir=args.gold_dir,
        )

    adapter = ADAPTERS[args.benchmark](judge=judge_fn)
    records = adapter.load(args.dataset)
    if args.sample_id is not None:
        records = (record for record in records if record.episode.id == args.sample_id)
    if args.limit is not None:
        records = islice(records, args.limit)

    destination = Path(args.output)
    # 默认自动落盘逐条采样 JSONL，确保中途异常不丢轨迹且可直接用于离线重评
    if args.no_samples_output:
        samples_output = None
    elif args.samples_output:
        samples_output = Path(args.samples_output)
    else:
        samples_output = destination.with_suffix(".samples.jsonl")

    report = evaluate(
        adapter,
        records,
        config=config,
        tools_factory=lambda: tools_from_yaml(args.tools_config),
        recorder=JsonlEventRecorder(args.events),
        provider_factory=lambda: provider_for_config(config),
        expected_config_hash=args.production_config_hash,
        policy_factory=policy_factory,
        sample_workers=args.sample_workers,
        judge_workers=args.judge_workers,
        samples_output=samples_output,
        judgments_output=args.judgments_output,
        skip_judge=args.skip_judge,
        resume=args.resume,
        judge_model=judge_cfg.model if judge_cfg else None,
        judge_config_hash=judge_cfg.config_hash if judge_cfg else None,
        judge_accounting=judge_client.accounting if judge_client else None,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_line = {
        "score": report.score,
        "total": report.total,
        "config_hash": report.runtime_config_hash,
    }
    if report.summary:
        summary_line["summary"] = report.summary
    if samples_output is not None:
        summary_line["samples_output"] = str(samples_output)
    print(json.dumps(summary_line, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
