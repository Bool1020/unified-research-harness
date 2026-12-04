#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from unified_harness.exporters import group_events, load_events
from unified_harness.guidance.factory import artifact_filename
from unified_harness.guidance.teacher_prefix import build_teacher_artifact


def main() -> int:
    parser = argparse.ArgumentParser(description="Build shared reasoning-free GPT teacher-prefix artifacts.")
    parser.add_argument("events", help="Canonical teacher events JSONL")
    parser.add_argument("--output-dir", default="artifacts/teacher")
    parser.add_argument("--expected-effort")
    parser.add_argument("--tool-registry-version")
    args = parser.parse_args()
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    built = 0
    written: set[str] = set()
    for episode_id, rows in group_events(load_events(args.events)).items():
        artifact = build_teacher_artifact(
            rows, expected_effort=args.expected_effort,
            tool_registry_version=args.tool_registry_version,
        )
        artifact_id = str(artifact["episode_id"])
        if artifact_id in written:
            raise ValueError(
                f"multiple teacher episodes map to sample {artifact_id!r}; build artifacts from one rollout per sample"
            )
        written.add(artifact_id)
        path = destination / artifact_filename(artifact_id)
        path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        built += 1
    print(json.dumps({"built": built, "output_dir": str(destination)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
