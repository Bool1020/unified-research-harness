#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
from itertools import islice
from pathlib import Path
from urllib.request import urlopen

from unified_harness.exporters.rejected import write_jsonl


RELEASES = {"2505": "DeepSearch", "2510": "DeepSearch-2510"}


def decrypt(value: str, canary: str) -> str:
    encrypted = base64.b64decode(value, validate=True)
    # xbench uses the UTF-8 canary bytes directly as the repeating XOR key.
    key = canary.encode("utf-8")
    if not key:
        raise ValueError("missing xbench canary")
    return bytes(byte ^ key[index % len(key)] for index, byte in enumerate(encrypted)).decode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare local xbench-DeepSearch evaluation and sampling JSONL.")
    parser.add_argument("--release", choices=RELEASES, default="2510")
    parser.add_argument("--csv", type=Path, help="Read a local encrypted official CSV.")
    parser.add_argument("--output-dir", type=Path, help="Defaults to benchmarks/xbench-search/<release>.")
    parser.add_argument("--limit", type=int, help="Prepare only the first N questions.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    name = RELEASES[args.release]
    if args.csv is None:
        url = f"https://huggingface.co/datasets/xbench/{name}/resolve/main/{name}.csv"
        with urlopen(url, timeout=30) as response:
            content = response.read().decode("utf-8-sig")
    else:
        content = args.csv.read_text(encoding="utf-8-sig")

    reader = csv.DictReader(io.StringIO(content))
    if not {"id", "prompt", "answer", "canary"}.issubset(reader.fieldnames or []):
        raise ValueError("expected official xbench CSV with id, prompt, answer, and canary")
    dataset = []
    for row in islice(reader, args.limit):
        dataset.append({
            "id": row["id"],
            "query": decrypt(row["prompt"], row["canary"]),
            "answer": decrypt(row["answer"], row["canary"]),
        })
    if not dataset:
        raise ValueError("xbench CSV contains no questions")
    destination = args.output_dir or Path("benchmarks/xbench-search") / args.release
    write_jsonl(destination / "eval.jsonl", dataset)
    write_jsonl(destination / "queries.jsonl", ({"id": row["id"], "query": row["query"]} for row in dataset))
    print(json.dumps({"release": args.release, "samples": len(dataset), "output_dir": str(destination)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
