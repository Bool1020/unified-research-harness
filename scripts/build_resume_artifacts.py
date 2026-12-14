#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from unified_harness.guidance.factory import artifact_filename
from unified_harness.guidance.saved_context import build_saved_context_artifact


def main() -> int:
    parser = argparse.ArgumentParser(description="Build saved-context resume artifacts from canonical events JSONL.")
    parser.add_argument("--events", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--expected-effort")
    parser.add_argument("--tool-registry-version")
    args = parser.parse_args()

    requested = {str(value) for value in args.ids}
    grouped: dict[str, list[dict]] = {episode_id: [] for episode_id in requested}
    with Path(args.events).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            event = json.loads(line)
            episode_id = str(event.get("episode_id") or "")
            if episode_id in grouped:
                grouped[episode_id].append(event)
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for episode_id in sorted(requested):
        artifact = build_saved_context_artifact(
            grouped[episode_id], expected_effort=args.expected_effort,
            tool_registry_version=args.tool_registry_version,
        )
        (destination / artifact_filename(episode_id)).write_text(
            json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
    print(json.dumps({"artifacts": len(requested), "output_dir": str(destination)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
