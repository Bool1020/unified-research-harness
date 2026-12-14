from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from unified_harness.schemas.episode import EpisodeInput


def load_queries(path: str | Path, *, shard_index: int = 0, shard_count: int = 1) -> Iterable[EpisodeInput]:
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("invalid shard selection")
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(
                row.get("id")
                or row.get("sample_id")
                or row.get("instance_id")
                or line_number
            )
            if _stable_shard(sample_id, shard_count) != shard_index:
                continue
            query = row.get("query", row.get("question"))
            if not isinstance(query, str):
                raise ValueError(f"line {line_number}: missing string query/question")
            metadata = dict(row.get("metadata") or {})
            if not isinstance(metadata, dict):
                raise ValueError(f"line {line_number}: metadata must be an object")
            for key in ("evaluation", "language"):
                if key in row and key not in metadata:
                    metadata[key] = row[key]
            yield EpisodeInput(id=sample_id, query=query, metadata=metadata)


def _stable_shard(sample_id: str, shard_count: int) -> int:
    import hashlib
    return int(hashlib.sha256(sample_id.encode()).hexdigest()[:16], 16) % shard_count
