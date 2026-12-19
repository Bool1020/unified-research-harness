"""Advance a private tool-using teacher by one round, independently of the executor."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from unified_harness.runtime.config import RuntimeConfig
from unified_harness.runtime.model_adapter import ModelProvider
from unified_harness.runtime.policy import NoGuidancePolicy, RuntimeSnapshot, TurnPlan
from unified_harness.runtime.react_runtime import run_episode
from unified_harness.runtime.recorder import MemoryEventRecorder, extract_resume_state
from unified_harness.runtime.tool_registry import ToolRegistry
from unified_harness.schemas.episode import EpisodeInput, EpisodeStatus


class _ResearchStep(NoGuidancePolicy):
    def prepare_turn(self, snapshot: RuntimeSnapshot) -> TurnPlan:
        return TurnPlan(tool_choice_override="required", transient_messages=[{
            "role": "user",
            "content": (
                "Continue independent research for one more tool round. Choose the most useful "
                "remaining verification or independent cross-check. Do not give a final answer."
            ),
        }])


class TeacherContinuation:
    def __init__(
        self, artifact: dict[str, Any], runtime: RuntimeConfig, tools: ToolRegistry,
        *, checkpoint: Path | None = None, provider: ModelProvider | None = None,
    ):
        self.runtime = runtime
        self.tools = tools
        self.provider = provider
        self.checkpoint = checkpoint
        self.artifact = artifact
        self.rounds = [r for r in artifact["teacher_rounds"] if r.get("tool_actions")]
        self.original_count = len(self.rounds)
        self.state: dict[str, Any] | None = None
        self.loaded = False

    def _start(self, episode: EpisodeInput) -> None:
        if self.checkpoint and self.checkpoint.exists():
            record = json.loads(self.checkpoint.read_text(encoding="utf-8"))
            if record["episode_id"] != episode.id or record["started"]["episode"]["query"] != episode.query:
                raise ValueError("teacher checkpoint episode mismatch")
            self.state = extract_resume_state(record)
            if self.state is None:
                raise ValueError("invalid private teacher checkpoint")
            for step in self.state["prior_steps"]:
                if step["call_kind"] == "agent" and step["accepted"]:
                    messages = record["segments"][step["segment_idx"]]["messages"]
                    self._append(messages[step["response_msg_idx"]], step["usage"])
            if len(self.rounds) != self.state["turns"]:
                raise ValueError("teacher checkpoint turn mismatch")
            return

        ctx = self.artifact.get("continuation_context") or {}
        if ctx and ctx["turns"] != self.original_count:
            raise ValueError("teacher history does not match the closed tool boundary")
        history = ctx.get("messages")
        if history is None:
            history = [m for row in self.rounds for m in [row["assistant"], *row["tool_messages"]]]
        messages = [
            {"role": "system", "content": self.runtime.system_prompt},
            {"role": "user", "content": episode.query}, *history,
        ]
        ids = [m["tool_call_id"] for row in self.rounds for m in row["tool_messages"]]
        self.state = {
            "messages": messages, "turns": self.original_count, "tool_count": len(ids),
            "seen_tool_ids": ids, "revision": ctx.get("revision", 0),
            "last_input_tokens": ctx.get("last_input_tokens"),
            "last_output_tokens": ctx.get("last_output_tokens"),
            "prior_other_events": [{
                "event_type": "policy_bootstrap", "msg_end": len(messages),
                "copied_turns": self.original_count, "copied_tool_calls": len(ids),
            }],
        }

    def _append(self, message: dict[str, Any], usage: dict[str, int]) -> None:
        self.rounds.append({
            "tool_actions": [call["function"] for call in message["tool_calls"]],
            "usage": usage,
        })

    def advance(self, snapshot: RuntimeSnapshot) -> None:
        episode = EpisodeInput(snapshot.episode.id, snapshot.episode.query)
        if self.artifact["query"] != episode.query:
            raise ValueError("teacher query mismatch")
        if not self.loaded:
            self._start(episode)
            self.loaded = True
        if len(self.rounds) > snapshot.turns:
            return
        if len(self.rounds) < snapshot.turns:
            raise ValueError("missing private teacher checkpoint for resumed executor")
        if not self.tools.schemas():
            raise ValueError("teacher continuation requires tools")
        config = self.runtime
        if snapshot.remaining_seconds is not None:
            limit = min(snapshot.remaining_seconds, config.time_budget_seconds or snapshot.remaining_seconds)
            if limit <= 0:
                raise TimeoutError("no time remaining for teacher continuation")
            config = replace(config, time_budget_seconds=limit, finalization_reserve_seconds=0)
        recorder = MemoryEventRecorder()
        result = run_episode(
            episode, config, self.tools, recorder, self.provider, _ResearchStep(),
            resume_state=self.state, pause_after_tool_round=True,
        )
        if result.status != EpisodeStatus.PAUSED:
            raise RuntimeError(f"teacher did not complete a tool round ({result.status.value})")
        record = recorder.events[0]
        self.state = extract_resume_state(record)
        if self.state is None or self.state["turns"] != len(self.rounds) + 1:
            raise ValueError("teacher tool round is incomplete")
        step = record["steps"][-1]
        self._append(result.messages[step["response_msg_idx"]], step["usage"])
        if self.checkpoint:
            self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.checkpoint.parent, delete=False) as tmp:
                json.dump(record, tmp, ensure_ascii=False)
            Path(tmp.name).replace(self.checkpoint)
