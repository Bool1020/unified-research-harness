#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from unified_harness.exporters import group_events, load_events, validate_episode


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate canonical event logs.")
    parser.add_argument("events")
    args = parser.parse_args()
    invalid = 0
    for episode_id, rows in group_events(load_events(args.events)).items():
        result = validate_episode(rows)
        if not result.valid_for_step:
            invalid += 1
            print(json.dumps({"episode_id": episode_id, "reasons": result.reason_codes, "details": result.details}, ensure_ascii=False))
    return int(invalid > 0)


if __name__ == "__main__":
    raise SystemExit(main())
