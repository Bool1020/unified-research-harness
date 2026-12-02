#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from unified_harness.benchmarks import BrowseCompAdapter, DeepSearchQAAdapter, WideSearchAdapter, evaluate
from unified_harness.runtime import JsonlEventRecorder, RuntimeConfig, provider_for_config
from unified_harness.tools import tools_from_yaml


ADAPTERS = {"browsecomp": BrowseCompAdapter, "deepsearchqa": DeepSearchQAAdapter, "widesearch": WideSearchAdapter}


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Evaluate a benchmark through the production-identical runtime.")
    parser.add_argument("benchmark", choices=sorted(ADAPTERS))
    parser.add_argument("dataset")
    parser.add_argument("--config", default="configs/runtime.yaml")
    parser.add_argument("--tools-config", default="configs/tools.yaml")
    parser.add_argument("--events", default="runs/evaluation-events.jsonl")
    parser.add_argument("--output", default="runs/evaluation-report.json")
    parser.add_argument("--production-config-hash")
    args = parser.parse_args()
    config = RuntimeConfig.from_yaml(args.config)
    adapter = ADAPTERS[args.benchmark]()
    report = evaluate(
        adapter, adapter.load(args.dataset), config=config, tools=tools_from_yaml(args.tools_config),
        recorder=JsonlEventRecorder(args.events),
        provider=provider_for_config(config),
        expected_config_hash=args.production_config_hash,
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"score": report.score, "total": report.total, "config_hash": report.runtime_config_hash}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
