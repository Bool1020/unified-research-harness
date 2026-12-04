#!/usr/bin/env python3
from __future__ import annotations

import argparse

from unified_harness.exporters import export_episode_samples, export_step_samples, group_events, load_events
from unified_harness.exporters.rejected import write_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description="Export canonical events to faithful SFT JSONL.")
    parser.add_argument("events")
    parser.add_argument("--output-dir", default="exports")
    args = parser.parse_args()
    grouped = group_events(load_events(args.events))
    steps, episodes, rejected = [], [], []
    for rows in grouped.values():
        step_rows, step_rejection = export_step_samples(rows)
        episode_rows, episode_rejection = export_episode_samples(rows)
        steps.extend(step_rows)
        episodes.extend(episode_rows)
        if step_rejection:
            rejected.append({"export": "step", **step_rejection})
        if episode_rejection:
            rejected.append({"export": "episode", **episode_rejection})
    write_jsonl(f"{args.output_dir}/sft_step.jsonl", steps)
    write_jsonl(f"{args.output_dir}/sft_step_eligible.jsonl", [row for row in steps if row.get("training_eligible", True)])
    write_jsonl(f"{args.output_dir}/sft_episode.jsonl", episodes)
    write_jsonl(f"{args.output_dir}/rejected.jsonl", rejected)
    print(f"step={len(steps)} episode={len(episodes)} rejected={len(rejected)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
