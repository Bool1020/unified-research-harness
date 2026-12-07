from __future__ import annotations

from copy import deepcopy
import json
from typing import Any

from .config import CompactionModelConfig, ContextPolicy


MEMORY_PREFIX = "Runtime memory summary from earlier turns.\n\n"


class InsufficientHistoryError(ValueError):
    """The current history has no safe, complete prefix to compact."""


class ContextManager:
    """ResearchHarness-style rolling summary with explicit revision boundaries."""

    def __init__(self, policy: ContextPolicy) -> None:
        self.policy = policy

    def should_compact(
        self,
        last_input_tokens: int | None = None,
        last_output_tokens: int | None = None,
    ) -> bool:
        """Trigger from provider-reported input plus output, never character estimates."""
        if last_input_tokens is None:
            return False
        measured_tokens = last_input_tokens + int(last_output_tokens or 0)
        return measured_tokens >= self.policy.compact_trigger_tokens

    def build_summary_request(
        self,
        messages: list[dict[str, Any]],
        model: str,
        *,
        compaction_config: CompactionModelConfig | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if len(messages) <= 2 + self.policy.recent_messages:
            raise InsufficientHistoryError("not enough history to compact")
        split = max(2, len(messages) - self.policy.recent_messages)
        # Never split an assistant tool-call message from any of its tool
        # results. Expand the retained suffix back to the owning assistant.
        while split > 2 and messages[split].get("role") == "tool":
            split -= 1
        if split <= 2:
            raise InsufficientHistoryError("not enough complete turn groups to compact")
        older = deepcopy(messages[2:split])
        request_messages = [
            {
                "role": "system",
                "content": (
                    "Compress older tool-using agent history into faithful working memory. "
                    "Return plain text only, never call tools, and do not invent facts."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Summarize the history below under Goal, Constraints, Evidence, Artifacts, "
                    "Open issues, and Next actions. Preserve paths, numbers, and uncertainty.\n\n"
                    + json.dumps(older, ensure_ascii=False)
                ),
            },
        ]
        compaction = compaction_config or self.policy.compaction_model
        # 优先使用 ContextPolicy 独立配置的压缩模型与采样参数，未配置时回退到被测模型
        summary_model = compaction.model if compaction and compaction.model is not None else model
        summary_max_tokens = (
            compaction.max_output_tokens
            if compaction and compaction.max_output_tokens is not None
            else self.policy.summary_max_tokens
        )
        temperature = compaction.temperature if compaction is not None and compaction.temperature is not None else 1.0
        request: dict[str, Any] = {
            **deepcopy(compaction.extra_body if compaction is not None else {}),
            "model": summary_model,
            "messages": request_messages,
            "temperature": temperature,
            "max_tokens": summary_max_tokens,
        }
        # Context compaction never uses tools. Remove stale tool fields from
        # extra_body as well to preserve OpenAI/vLLM empty-tools compatibility.
        request.pop("tools", None)
        request.pop("tool_choice", None)
        request.pop("parallel_tool_calls", None)
        if compaction is not None:
            raw_effort = request.get("reasoning_effort")
            if (
                compaction.reasoning_effort is not None
                and raw_effort is not None
                and raw_effort != compaction.reasoning_effort
            ):
                raise ValueError("compaction reasoning_effort conflicts with extra_body.reasoning_effort")
            has_reasoning_controls = any(value is not None for value in (
                compaction.reasoning_effort,
                compaction.reasoning_summary,
                compaction.thinking_enabled,
                compaction.thinking_budget_tokens,
            ))
            if compaction.reasoning_effort is not None:
                request["reasoning_effort"] = compaction.reasoning_effort
            if compaction.reasoning_summary is not None:
                request["_harness_reasoning_summary"] = compaction.reasoning_summary
            if compaction.thinking_enabled is not None:
                request["_harness_thinking_enabled"] = compaction.thinking_enabled
            if compaction.thinking_budget_tokens is not None:
                request["_harness_thinking_budget_tokens"] = compaction.thinking_budget_tokens
            if has_reasoning_controls:
                request["_harness_provider_profile"] = compaction.effective_provider_profile
        if compaction is not None and compaction.top_p is not None:
            request["top_p"] = compaction.top_p
        return request, deepcopy(messages[split:])

    def apply_summary(
        self,
        pre_messages: list[dict[str, Any]],
        recent_messages: list[dict[str, Any]],
        summary: str,
    ) -> list[dict[str, Any]]:
        return deepcopy(pre_messages[:2]) + [
            {"role": "user", "content": MEMORY_PREFIX + summary.strip()}
        ] + deepcopy(recent_messages)
