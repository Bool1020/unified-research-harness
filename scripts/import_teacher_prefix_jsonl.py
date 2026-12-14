#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from unified_harness.guidance.factory import artifact_filename
from unified_harness.runtime import RuntimeConfig


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(value)
    return rows


def _rounds(prefix: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rounds: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    index = 0
    while index < len(prefix):
        assistant = prefix[index]
        if assistant.get("role") != "assistant":
            raise ValueError("prefix may contain only complete assistant/tool rounds")
        calls = assistant.get("tool_calls") or []
        if not isinstance(calls, list) or not calls:
            raise ValueError("prefix cannot contain a terminal assistant answer")
        index += 1
        tool_messages: list[dict[str, Any]] = []
        actions: list[dict[str, Any]] = []
        for call in calls:
            function = call.get("function") or {}
            call_id = str(call.get("id") or "")
            name = str(function.get("name") or "")
            arguments = function.get("arguments", "{}")
            if not call_id or not name or call_id in seen_ids:
                raise ValueError("prefix contains a malformed or duplicate tool call")
            parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
            if not isinstance(parsed, dict):
                raise ValueError("prefix tool arguments must be JSON objects")
            if index >= len(prefix):
                raise ValueError("prefix ends before all tool results")
            tool_message = prefix[index]
            if tool_message.get("role") != "tool" or str(tool_message.get("tool_call_id") or "") != call_id:
                raise ValueError("prefix tool results are missing or out of order")
            tool_messages.append(deepcopy(tool_message))
            actions.append({"name": name, "arguments": arguments})
            seen_ids.add(call_id)
            index += 1
        rounds.append({
            "response_id": None,
            "assistant": deepcopy(assistant),
            "tool_messages": tool_messages,
            "has_reasoning": False,
            "tool_actions": actions,
            "sequence": None,
            "terminal": False,
        })
    return rounds


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Import an external JSONL of complete reasoning-free teacher prefixes."
    )
    parser.add_argument("prefixes", type=Path)
    parser.add_argument("--dataset", type=Path, required=True, help="Benchmark JSONL containing id and query.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--filtered-dataset-output",
        type=Path,
        help="Optionally write the benchmark subset for which artifacts were emitted.",
    )
    parser.add_argument("--runtime-config", type=Path, help="Validate the embedded system prompt against this runtime.")
    parser.add_argument(
        "--responses-reasoning-placeholder",
        help=(
            "Add a minimal reasoning_text item before each imported function_call. "
            "This is only for thinking-mode Responses providers that reject cross-model tool history."
        ),
    )
    parser.add_argument("--expected-effort", default="medium")
    parser.add_argument("--tool-registry-version", default="v3")
    parser.add_argument(
        "--include-empty",
        action="store_true",
        help="Also emit rows whose leading_reasoning_free_rounds is zero.",
    )
    args = parser.parse_args()

    dataset: dict[str, dict[str, Any]] = {}
    for row in _load_jsonl(args.dataset):
        sample_id = str(row["id"])
        if sample_id in dataset:
            raise ValueError(f"duplicate benchmark id: {sample_id!r}")
        dataset[sample_id] = row

    expected_system = None
    if args.runtime_config:
        expected_system = RuntimeConfig.from_yaml(args.runtime_config).system_prompt

    args.output_dir.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()
    skipped_empty = 0
    total_tool_calls = 0
    for row in _load_jsonl(args.prefixes):
        sample_id = str(row["episode_id"])
        if sample_id in written:
            raise ValueError(f"duplicate prefix episode_id: {sample_id!r}")
        benchmark = dataset.get(sample_id)
        if benchmark is None:
            raise ValueError(f"prefix episode {sample_id!r} is absent from the benchmark dataset")
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError(f"prefix episode {sample_id!r} has no system/user base messages")
        if messages[0].get("role") != "system" or messages[1].get("role") != "user":
            raise ValueError(f"prefix episode {sample_id!r} does not begin with system and user")
        if messages[1].get("content") != benchmark.get("query"):
            raise ValueError(f"prefix episode {sample_id!r} query does not match the benchmark")
        if expected_system is not None and messages[0].get("content") != expected_system:
            raise ValueError(f"prefix episode {sample_id!r} system prompt does not match the runtime")

        leading_rounds = int(row.get("leading_reasoning_free_rounds", 0) or 0)
        if leading_rounds == 0 and not args.include_empty:
            skipped_empty += 1
            continue
        prefix = deepcopy(messages[2:])
        if args.responses_reasoning_placeholder is not None:
            for message in prefix:
                if message.get("role") != "assistant":
                    continue
                response_items: list[dict[str, Any]] = [{
                    "type": "reasoning",
                    "status": "completed",
                    "content": [{
                        "type": "reasoning_text",
                        "text": args.responses_reasoning_placeholder,
                    }],
                    "summary": [],
                }]
                for call in message.get("tool_calls") or []:
                    function = call.get("function") or {}
                    response_items.append({
                        "type": "function_call",
                        "call_id": str(call.get("id") or ""),
                        "name": str(function.get("name") or ""),
                        "arguments": function.get("arguments") or "{}",
                        "status": "completed",
                    })
                message["response_items"] = response_items
        teacher_rounds = _rounds(prefix)
        if len(teacher_rounds) != leading_rounds:
            raise ValueError(
                f"prefix episode {sample_id!r} declares {leading_rounds} rounds but contains {len(teacher_rounds)}"
            )
        total_tool_calls += sum(len(item["tool_actions"]) for item in teacher_rounds)
        artifact = {
            "schema_version": "teacher-prefix-v1",
            "episode_id": sample_id,
            "teacher_episode_id": sample_id,
            "query": benchmark["query"],
            "runtime_config_hash": None,
            "tool_registry_version": args.tool_registry_version,
            "expected_effort": args.expected_effort,
            "teacher_effort": row.get("teacher_effort"),
            "teacher_rounds": teacher_rounds,
            "prefix_messages": prefix,
            "leading_reasoning_free_rounds": leading_rounds,
            "teacher_round_count": leading_rounds,
            "teacher_complete": False,
            "boundary_response_id": None,
            "copied_response_ids": [],
            "legacy_forced_final_removed": False,
            "protocol_bridge": (
                "responses_reasoning_text_placeholder"
                if args.responses_reasoning_placeholder is not None else None
            ),
            "requirements": deepcopy((benchmark.get("metadata") or {}).get("requirements") or []),
        }
        destination = args.output_dir / artifact_filename(sample_id)
        destination.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written.add(sample_id)

    print(json.dumps({
        "built": len(written),
        "skipped_empty": skipped_empty,
        "total_tool_calls": total_tool_calls,
        "output_dir": str(args.output_dir),
    }, ensure_ascii=False))
    if args.filtered_dataset_output:
        args.filtered_dataset_output.parent.mkdir(parents=True, exist_ok=True)
        with args.filtered_dataset_output.open("w", encoding="utf-8") as stream:
            for sample_id, row in dataset.items():
                if sample_id in written:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
