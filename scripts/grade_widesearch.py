#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from unified_harness.benchmarks import (
    WideSearchAdapter,
    WideSearchJudgeClient,
    WideSearchJudgeConfig,
    WideSearchLLMJudge,
    grade_saved_responses,
    load_saved_response_records,
)


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Grade saved WideSearch answers with the official table protocol.")
    parser.add_argument("--dataset", required=True, help="Official WideSearch query JSONL.")
    parser.add_argument("--gold-dir", required=True, help="Directory containing <instance_id>.csv gold tables.")
    parser.add_argument(
        "--responses",
        required=True,
        nargs="+",
        help="One or more evaluate.py report JSON files or incremental .samples.jsonl files.",
    )
    parser.add_argument("--judge-config", required=True)
    parser.add_argument(
        "--judge-workers",
        "--workers",
        dest="judge_workers",
        type=int,
        default=1,
        help="Concurrent worker threads for WideSearch table judging.",
    )
    parser.add_argument("--incremental-output", help="Optional crash-safe JSONL checkpoint path.")
    parser.add_argument("--resume", action="store_true", help="Resume from --incremental-output without re-judging completed items.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.judge_workers < 1:
        parser.error("--judge-workers must be positive")

    adapter = WideSearchAdapter()
    dataset_records = {record.episode.id: record for record in adapter.load(args.dataset)}
    response_records = load_saved_response_records(args.responses)
    config = WideSearchJudgeConfig.from_yaml(args.judge_config)
    judge_client = WideSearchJudgeClient(config)
    judge_fn = WideSearchLLMJudge(judge_client, gold_dir=args.gold_dir)

    output = grade_saved_responses(
        "widesearch",
        dataset_records=dataset_records,
        response_records=response_records,
        judge=judge_fn,
        judge_model=config.model,
        judge_config_hash=config.config_hash,
        judge_accounting=judge_client.accounting,
        judge_workers=args.judge_workers,
        incremental_output=args.incremental_output,
        resume=args.resume,
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": output["summary"], "judge_usage": {
        "calls": judge_client.accounting.calls,
        "retries": judge_client.accounting.retries,
        "total_tokens": judge_client.accounting.total_tokens,
    }}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
