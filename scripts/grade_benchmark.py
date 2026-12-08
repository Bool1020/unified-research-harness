#!/usr/bin/env python3
from __future__ import annotations

import argparse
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
    grade_saved_responses,
    load_saved_response_records,
)


ADAPTERS = {
    "browsecomp": BrowseCompAdapter,
    "deepsearchqa": DeepSearchQAAdapter,
    "widesearch": WideSearchAdapter,
    "xbench-search": XBenchSearchAdapter,
}


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Offline re-grading entrypoint using official semantic LLM Judge protocols."
    )
    parser.add_argument("benchmark", choices=sorted(ADAPTERS))
    parser.add_argument("--dataset", required=True, help="Benchmark dataset JSONL.")
    parser.add_argument(
        "--responses",
        required=True,
        nargs="+",
        help="One or more evaluate.py report JSON files or incremental .samples.jsonl files.",
    )
    parser.add_argument("--judge-config", required=True, help="Official semantic LLM Judge YAML.")
    parser.add_argument("--gold-dir", help="Directory containing <instance_id>.csv gold tables (required for widesearch).")
    parser.add_argument(
        "--judge-workers",
        "--workers",
        dest="judge_workers",
        type=int,
        default=1,
        help="Concurrent worker threads for LLM judging.",
    )
    parser.add_argument("--incremental-output", help="Optional crash-safe JSONL checkpoint path.")
    parser.add_argument("--resume", action="store_true", help="Resume from --incremental-output without re-judging completed items.")
    parser.add_argument("--output", required=True, help="Output JSON report path.")
    args = parser.parse_args()
    if args.judge_workers < 1:
        parser.error("--judge-workers must be positive")
    if args.benchmark == "widesearch" and not args.gold_dir:
        parser.error("--gold-dir is required for widesearch")

    adapter = ADAPTERS[args.benchmark]()
    dataset_records = {record.episode.id: record for record in adapter.load(args.dataset)}
    response_records = load_saved_response_records(args.responses)
    judge_config = LLMJudgeConfig.from_yaml(args.judge_config)
    judge_fn, judge_client = build_official_judge(
        args.benchmark,
        judge_config,
        gold_dir=args.gold_dir,
    )
    output = grade_saved_responses(
        args.benchmark,
        dataset_records=dataset_records,
        response_records=response_records,
        judge=judge_fn,
        judge_model=judge_config.model,
        judge_config_hash=judge_config.config_hash,
        judge_accounting=judge_client.accounting,
        judge_workers=args.judge_workers,
        incremental_output=args.incremental_output,
        resume=args.resume,
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "benchmark": args.benchmark,
        "summary": output["summary"],
        "judge_usage": {
            "calls": judge_client.accounting.calls,
            "retries": judge_client.accounting.retries,
            "total_tokens": judge_client.accounting.total_tokens,
        },
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
