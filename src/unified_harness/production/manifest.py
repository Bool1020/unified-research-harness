from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterable

from unified_harness.schemas.episode import EpisodeInput, EpisodeResult


@dataclass(frozen=True)
class ManifestJob:
    sample_id: str
    rollout_id: int
    config_hash: str
    episode: EpisodeInput
    attempts: int


class Manifest:
    """SQLite-backed atomic work queue and completion manifest."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    sample_id TEXT NOT NULL,
                    rollout_id INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    query TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    state TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    result_json TEXT,
                    error TEXT,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (sample_id, rollout_id, config_hash)
                )
            """)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        # 高并发多 worker 抢占任务时设置 SQLite 忙等待超时，减少锁冲突异常
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    def seed(self, episodes: Iterable[EpisodeInput], config_hash: str, *, rollouts: int = 1) -> None:
        if rollouts < 1:
            raise ValueError("rollouts must be at least 1")
        rows = [
            (episode.id, rollout, config_hash, episode.query, json.dumps(episode.metadata, ensure_ascii=False))
            for episode in episodes for rollout in range(rollouts)
        ]
        with self._connect() as connection:
            connection.executemany("""
                INSERT OR IGNORE INTO jobs
                (sample_id, rollout_id, config_hash, query, metadata_json)
                VALUES (?, ?, ?, ?, ?)
            """, rows)

    def recover_interrupted(self, config_hash: str) -> int:
        with self._connect() as connection:
            cursor = connection.execute("""
                UPDATE jobs SET state='pending', updated_at=CURRENT_TIMESTAMP
                WHERE config_hash=? AND state='running'
            """, (config_hash,))
            return cursor.rowcount

    def claim(self, config_hash: str, *, max_attempts: int = 3) -> ManifestJob | None:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("""
                SELECT * FROM jobs WHERE config_hash=? AND state='pending' AND attempts < ?
                ORDER BY sample_id, rollout_id LIMIT 1
            """, (config_hash, max_attempts)).fetchone()
            if row is None:
                connection.execute("COMMIT")
                return None
            connection.execute("""
                UPDATE jobs SET state='running', attempts=attempts+1, updated_at=CURRENT_TIMESTAMP
                WHERE sample_id=? AND rollout_id=? AND config_hash=?
            """, (row["sample_id"], row["rollout_id"], row["config_hash"]))
            connection.execute("COMMIT")
            metadata = json.loads(row["metadata_json"])
            metadata["rollout_id"] = row["rollout_id"]
            metadata["sample_id"] = row["sample_id"]
            return ManifestJob(
                sample_id=row["sample_id"], rollout_id=row["rollout_id"], config_hash=row["config_hash"],
                episode=EpisodeInput(id=f"{row['sample_id']}:{row['rollout_id']}", query=row["query"], metadata=metadata),
                attempts=int(row["attempts"]) + 1,
            )
        except Exception:
            connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()

    def complete(self, job: ManifestJob, result: EpisodeResult, *, retry_failed: bool = False) -> None:
        state = "succeeded" if result.status.value == "succeeded" else ("pending" if retry_failed else "failed")
        with self._connect() as connection:
            connection.execute("""
                UPDATE jobs SET state=?, result_json=?, error=?, updated_at=CURRENT_TIMESTAMP
                WHERE sample_id=? AND rollout_id=? AND config_hash=?
            """, (state, json.dumps(result.to_dict(), ensure_ascii=False), result.error,
                  job.sample_id, job.rollout_id, job.config_hash))

    def counts(self, config_hash: str) -> dict[str, int]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT state, COUNT(*) AS n FROM jobs WHERE config_hash=? GROUP BY state", (config_hash,)
            ).fetchall()
        return {row["state"]: int(row["n"]) for row in rows}

    def results(self, config_hash: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT result_json FROM jobs WHERE config_hash=? AND result_json IS NOT NULL", (config_hash,)
            ).fetchall()
        return [json.loads(row["result_json"]) for row in rows]
