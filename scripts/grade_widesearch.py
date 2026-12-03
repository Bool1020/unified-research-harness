#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from unified_harness.benchmarks.base import iter_jsonl
from unified_harness.benchmarks.widesearch_grader import (
    WideSearchJudgeClient,
    WideSearchJudgeConfig,
    grade_widesearch_response,
    load_gold_csv,
)


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Grade saved WideSearch answers with the official table protocol.")
    parser.add_argument("--dataset", required=True, help="Official WideSearch query JSONL.")
    parser.add_argument("--gold-dir", required=True, help="Directory containing <instance_id>.csv gold tables.")
    parser.add_argument("--responses", required=True, nargs="+", help="One or more evaluate.py report JSON files.")
    parser.add_argument("--judge-config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    dataset = {str(row["instance_id"]): row for row in iter_jsonl(args.dataset)}
    config = WideSearchJudgeConfig.from_yaml(args.judge_config)
    judge = WideSearchJudgeClient(config)
    records = []

    for response_path_value in args.responses:
        response_path = Path(response_path_value)
        report = json.loads(response_path.read_text(encoding="utf-8"))
        for record in report.get("records", []):
            episode_id = str(record["episode_id"])
            source = dataset.get(episode_id)
            if source is None:
                raise ValueError(f"episode {episode_id!r} is not in {args.dataset}")
            evaluation = source["evaluation"]
            if isinstance(evaluation, str):
                evaluation = json.loads(evaluation)
            required = [str(column).strip().lower().replace(" ", "") for column in evaluation["required"]]
            gold_path = Path(args.gold_dir) / f"{episode_id}.csv"
            gold = load_gold_csv(gold_path, required)
            judgment = grade_widesearch_response(str(record.get("answer") or ""), evaluation, gold, judge)
            records.append({
                "source": str(response_path),
                "runtime_config_hash": report.get("runtime_config_hash"),
                "episode_id": episode_id,
                "agent_status": record.get("status"),
                "judgment": judgment,
            })

    metric_names = [
        "score", "precision_by_row", "recall_by_row", "f1_by_row",
        "precision_by_item", "recall_by_item", "f1_by_item",
    ]
    summary = {
        name: sum(float(record["judgment"].get(name, 0.0)) for record in records) / len(records)
        if records else 0.0
        for name in metric_names
    }
    output = {
        "benchmark": "widesearch",
        "judge_model": config.model,
        "judge_config_hash": config.config_hash,
        "summary": summary,
        "judge_accounting": judge.accounting.to_dict(),
        "records": records,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "judge_usage": {
        "calls": judge.accounting.calls,
        "retries": judge.accounting.retries,
        "total_tokens": judge.accounting.total_tokens,
    }}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

