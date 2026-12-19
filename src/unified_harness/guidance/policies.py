from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import time
from typing import Any

from unified_harness.runtime.model_adapter import ModelProvider, ProviderError, provider_for_config
from unified_harness.runtime.policy import (
    BootstrapResult, CandidateAssessment, CandidateResolution, NoGuidancePolicy,
    RuntimeSnapshot, TurnPlan,
)
from unified_harness.schemas.episode import EpisodeInput

from .config import ExperimentConfig, GuidanceCallConfig
from .prompts import AUTONOMY_REPAIR, FUNNEL_PROMPT, GUARD_PROMPT, SYNTHESIS_REQUEST
from .teacher_continuation import TeacherContinuation


EVIDENCE_STATES = ("uncovered", "broad_leads", "candidate_found", "snippet_only", "primary_text", "corroborated", "conflicted", "sufficient")
NEXT_OPERATIONS = ("broad_discovery", "narrow_candidates", "retrieve_candidate", "verify_primary", "verify_metadata", "cross_check_independent", "resolve_conflict", "quantify_evidence", "synthesize")
SOURCE_CLASSES = ("best_available", "official", "first_party", "primary_research", "registry_database", "authoritative_secondary", "independent_source")
CANDIDATE_POLICIES = ("expand", "hold", "narrow", "do_not_expand")
FUNNEL_MODES = ("reconnaissance", "candidate_narrowing", "source_escalation", "cross_verification", "conflict_resolution", "synthesis")
COMPLETION_RULES = ("continue_until_covered", "answer_after_current_checks", "answer_now")
TASK_TYPES = ("identification", "fact_lookup", "literature", "legal", "comparison", "quantitative", "open_research")

MODE_TEXT = {
    "reconnaissance": "目前仍处于初步摸排：可靠材料集中在少数关键缺口，现阶段还不足以形成结论。",
    "candidate_narrowing": "目前已有候选线索，研究重点已经从扩张范围转向收窄候选。",
    "source_escalation": "目前的搜索线索仍需要落实为可引用的一手或权威正文。",
    "cross_verification": "目前候选范围已经较小，剩余价值主要来自独立印证而不是重复搜索。",
    "conflict_resolution": "目前仍有可能改变答案的来源冲突，综合条件尚未满足。",
    "synthesis": "现有材料已经围绕原问题收敛，可以准备回答。",
}
STATE_TEXT = {
    "uncovered": "仍缺少可用材料", "broad_leads": "已有宽泛线索，但还没有收敛到可靠候选",
    "candidate_found": "已经出现候选，需要确认是否真正匹配", "snippet_only": "目前主要依据仍是搜索摘要，需要落实到正文",
    "primary_text": "已经取得一手正文，还需要判断是否足以支撑结论", "corroborated": "已有一手材料和独立印证",
    "conflicted": "现有材料之间存在可能改变结论的冲突", "sufficient": "现有证据已足够支撑回答",
}
OPERATION_TEXT = {
    "broad_discovery": "寻找少量高信息量的候选线索", "narrow_candidates": "收窄候选，不再无边界扩张",
    "retrieve_candidate": "打开最有希望的候选正文，而不是继续改写搜索词", "verify_primary": "用一手或官方材料核验当前候选",
    "verify_metadata": "核对身份、时间和出版元数据", "cross_check_independent": "增加一个真正独立的来源进行交叉确认",
    "resolve_conflict": "直接核对造成分歧的原始材料", "quantify_evidence": "寻找口径明确、可追溯的量化依据",
    "synthesize": "停止扩张检索并组织已有证据",
}
SOURCE_TEXT = {
    "best_available": "优先使用最能直接回答问题的材料", "official": "优先官方来源",
    "first_party": "优先当事方或品牌的一手材料", "primary_research": "优先原始研究正文",
    "registry_database": "优先可核验的注册库或元数据库", "authoritative_secondary": "必要时使用权威二手来源补充",
    "independent_source": "选择与现有材料不共用同一信息源的独立来源",
}
CANDIDATE_TEXT = {
    "expand": "当前可以适度补充候选", "hold": "先保持现有候选范围",
    "narrow": "只保留最有希望的少量候选", "do_not_expand": "不要继续增加候选",
}
COMPLETION_TEXT = {
    "continue_until_covered": "核心要求仍有证据缺口，当前尚未达到综合条件。",
    "answer_after_current_checks": "只剩上述少量核验；若没有会改变结论的新冲突，现有材料即可综合。",
    "answer_now": "现有材料已经足以回答，未确认的次要细节属于答案中的限制而不是新的搜索方向。",
}


def _json_content(message: dict[str, Any]) -> dict[str, Any]:
    content = str(message.get("content") or "").strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    value = json.loads(content)
    if not isinstance(value, dict):
        raise ValueError("guidance model must return a JSON object")
    return value


def _visible_history(messages: list[dict[str, Any]]) -> str:
    # Provider replay items can contain encrypted reasoning. Only the executor needs them.
    return json.dumps([{k: v for k, v in m.items() if k != "response_items"} for m in messages], ensure_ascii=False)


def _guidance_request(config: GuidanceCallConfig, prompt: str) -> dict[str, Any]:
    # 引导/审校请求不调用工具，直接省略工具相关字段以兼容 vLLM 参数校验
    payload = {
        "model": config.model,
        "messages": [{"role": "system", "content": "Return only strict JSON."}, {"role": "user", "content": prompt}],
        "temperature": config.temperature,
        "max_tokens": config.max_output_tokens, **deepcopy(config.extra_body),
    }
    payload.pop("tools", None)
    payload.pop("tool_choice", None)
    payload.pop("parallel_tool_calls", None)
    return payload


def _call(provider: ModelProvider, config: GuidanceCallConfig, prompt: str) -> dict[str, Any]:
    request = _guidance_request(config, prompt)
    for attempt in range(1, config.retry.max_attempts + 1):
        try:
            response = provider.complete(deepcopy(request), timeout=config.timeout_seconds)
            return {
                "response": response.message,
                "usage": response.usage,
                "attempt": attempt,
                "parsed": _json_content(response.message),
            }
        except Exception as exc:
            retryable = exc.retryable if isinstance(exc, ProviderError) else isinstance(exc, (TimeoutError, ConnectionError))
            if not retryable or attempt >= config.retry.max_attempts:
                raise
            delay = min(config.retry.max_backoff_seconds, config.retry.initial_backoff_seconds * 2 ** (attempt - 1))
            if delay:
                time.sleep(delay)
    raise AssertionError("unreachable")


class TeacherPrefixOnlyPolicy(NoGuidancePolicy):
    def __init__(self, artifact: dict[str, Any], experiment: ExperimentConfig):
        self.artifact = deepcopy(artifact)
        self.experiment = experiment

    @property
    def identity(self) -> dict[str, Any]:
        artifact_raw = json.dumps(self.artifact, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return {
            "experiment_method": self.experiment.method,
            "experiment_config_hash": self.experiment.config_hash,
            "teacher_artifact_hash": sha256(artifact_raw.encode("utf-8")).hexdigest(),
        }

    def bootstrap(self, episode: EpisodeInput, base_messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> BootstrapResult:
        sample_id = str(episode.metadata.get("sample_id") or episode.id)
        if self.artifact.get("episode_id") not in {episode.id, sample_id}:
            raise ValueError("teacher artifact episode_id does not match episode")
        if self.artifact.get("query") != episode.query:
            raise ValueError("teacher artifact query does not match episode")
        if self.experiment.expected_effort and self.artifact.get("expected_effort") != self.experiment.expected_effort:
            raise ValueError("teacher artifact effort mismatch")
        prefix = deepcopy(self.artifact.get("prefix_messages") or [])
        copied_tools = sum(len(message.get("tool_calls") or []) for message in prefix if message.get("role") == "assistant")
        copied_turns = sum(1 for message in prefix if message.get("role") == "assistant")
        return BootstrapResult(
            messages=deepcopy(base_messages) + prefix, copied_turns=copied_turns,
            copied_tool_calls=copied_tools,
            audit={
                "leading_reasoning_free_rounds": self.artifact.get("leading_reasoning_free_rounds", 0),
                "boundary_response_id": self.artifact.get("boundary_response_id"),
                "copied_response_ids": deepcopy(self.artifact.get("copied_response_ids") or []),
                "teacher_complete": bool(self.artifact.get("teacher_complete")),
            },
        )


class SavedContextResumePolicy(NoGuidancePolicy):
    """Resume a saved, possibly compacted context after removing forced finalization."""

    def __init__(self, artifact: dict[str, Any], experiment: ExperimentConfig):
        self.artifact = deepcopy(artifact)
        self.experiment = experiment

    @property
    def identity(self) -> dict[str, Any]:
        artifact_raw = json.dumps(self.artifact, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return {
            "experiment_method": self.experiment.method,
            "experiment_config_hash": self.experiment.config_hash,
            "resume_artifact_hash": sha256(artifact_raw.encode("utf-8")).hexdigest(),
        }

    def bootstrap(self, episode: EpisodeInput, base_messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> BootstrapResult:
        sample_id = str(episode.metadata.get("sample_id") or episode.id)
        if self.artifact.get("episode_id") not in {episode.id, sample_id}:
            raise ValueError("saved context artifact episode_id does not match episode")
        if self.artifact.get("query") != episode.query:
            raise ValueError("saved context artifact query does not match episode")
        if self.experiment.expected_effort and self.artifact.get("expected_effort") != self.experiment.expected_effort:
            raise ValueError("saved context artifact effort mismatch")
        return BootstrapResult(
            messages=deepcopy(base_messages) + deepcopy(self.artifact.get("resume_messages") or []),
            copied_turns=int(self.artifact.get("copied_turns", 0) or 0),
            copied_tool_calls=int(self.artifact.get("copied_tool_calls", 0) or 0),
            copied_usage=deepcopy(self.artifact.get("copied_usage") or {}),
            copied_context_revision=int(self.artifact.get("copied_context_revision", 0) or 0),
            copied_last_input_tokens=(
                int(self.artifact["copied_last_input_tokens"])
                if self.artifact.get("copied_last_input_tokens") is not None else None
            ),
            copied_last_output_tokens=(
                int(self.artifact["copied_last_output_tokens"])
                if self.artifact.get("copied_last_output_tokens") is not None else None
            ),
            validation_mode="saved_context_resume",
            audit={
                "source_runtime_config_hash": self.artifact.get("source_runtime_config_hash"),
                "source_event_hash": self.artifact.get("source_event_hash"),
                "forced_final_removed": bool(self.artifact.get("forced_final_removed")),
                "retained_message_count": len(self.artifact.get("resume_messages") or []),
            },
        )


class TrajectoryFunnelPolicy(TeacherPrefixOnlyPolicy):
    def __init__(
        self, artifact: dict[str, Any], experiment: ExperimentConfig,
        controller_provider: ModelProvider | None = None, guard_provider: ModelProvider | None = None,
        *, continuation: TeacherContinuation | None = None,
    ):
        super().__init__(artifact, experiment)
        assert experiment.controller is not None and experiment.guard is not None
        self.controller_config = experiment.controller
        self.guard_config = experiment.guard
        self.controller_provider = controller_provider or provider_for_config(self.controller_config)
        self.guard_provider = guard_provider or provider_for_config(self.guard_config)
        self.previous_contract: dict[str, Any] | None = None
        self.current_contract: dict[str, Any] | None = None
        self.current_reminder = ""
        self.permanent_fallback = False
        self.continuation = continuation
        if experiment.teacher_runtime and continuation is None:
            raise ValueError("configured teacher continuation requires a tool registry")

    def restore_history(self, steps: list[dict[str, Any]], events: list[dict[str, Any]]) -> None:
        self.permanent_fallback = any(e["event_type"] == "guidance_fallback" for e in events)
        for step in reversed(steps):
            contract = (step.get("turn_plan_audit") or {}).get("contract")
            if contract and step.get("accepted"):
                self.previous_contract = deepcopy(contract)
                break

    def prepare_turn(self, snapshot: RuntimeSnapshot) -> TurnPlan:
        if self.permanent_fallback:
            return TurnPlan()
        requirements = self.artifact.get("requirements") or [{"id": 1, "text": snapshot.episode.query}]
        normalized = []
        for index, item in enumerate(requirements, 1):
            normalized.append({"id": int(item.get("id", index)) if isinstance(item, dict) else index,
                               "text": str(item.get("text", "")) if isinstance(item, dict) else str(item)})
        target_turn = snapshot.turns + 1
        rounds = self.artifact.get("teacher_rounds") or []
        source = "recorded"
        if self.continuation is not None:
            try:
                self.continuation.advance(snapshot)
            except Exception as exc:
                return TurnPlan(force_fallback=True, fallback_reason=f"teacher_failed: {type(exc).__name__}: {exc}")
            rounds = self.continuation.rounds
            if target_turn > self.continuation.original_count:
                source = "continued"
        if self.experiment.teacher_visibility == "next_turn":
            rounds = rounds[:target_turn]
        teacher_actions = [action for row in rounds for action in row.get("tool_actions") or []]
        teacher_audit = {
            "visibility": self.experiment.teacher_visibility, "target_turn": target_turn,
            "visible_rounds": len(rounds), "source": source,
        }
        if source == "continued" and len(rounds) >= target_turn:
            teacher_audit["usage"] = rounds[target_turn - 1]["usage"]
        prompt = FUNNEL_PROMPT.format(
            evidence_states=", ".join(EVIDENCE_STATES), next_operations=", ".join(NEXT_OPERATIONS),
            source_classes=", ".join(SOURCE_CLASSES), candidate_policies=", ".join(CANDIDATE_POLICIES),
            funnel_modes=", ".join(FUNNEL_MODES), completion_rules=", ".join(COMPLETION_RULES),
            task_types=", ".join(TASK_TYPES), query=snapshot.episode.query,
            requirements=json.dumps(normalized, ensure_ascii=False),
            state=_visible_history(snapshot.messages),
            teacher_actions=json.dumps(teacher_actions, ensure_ascii=False),
            previous=json.dumps(self.previous_contract, ensure_ascii=False),
        )
        try:
            trace = _call(self.controller_provider, self.controller_config, prompt)
            contract = _validate_contract(trace["parsed"], {item["id"] for item in normalized})
            reminder = render_reminder(contract, {item["id"]: item["text"] for item in normalized})
        except Exception as exc:
            return TurnPlan(force_fallback=True, fallback_reason=f"controller_failed: {type(exc).__name__}: {exc}")
        self.current_contract = contract
        self.current_reminder = reminder
        self.previous_contract = deepcopy(contract)
        transient = [{"role": self.experiment.reminder_role, "content": reminder}]
        tools_override = None
        tool_choice_override = None
        parallel_override = None
        if contract["completion_rule"] == "answer_now":
            transient.append({"role": "user", "content": SYNTHESIS_REQUEST})
            tools_override, tool_choice_override, parallel_override = [], "none", False
        retry_message = {"role": self.experiment.reminder_role, "content": AUTONOMY_REPAIR}
        retry_messages = [retry_message]
        if contract["dependency_risk"] >= 0.7:
            transient.append(deepcopy(retry_message))
            retry_messages = []
        return TurnPlan(
            transient_messages=transient, retry_transient_messages=retry_messages,
            max_candidates=self.experiment.max_guided_candidates,
            tools_override=tools_override, tool_choice_override=tool_choice_override,
            parallel_tool_calls_override=parallel_override,
            audit={"contract": contract, "reminder": reminder, "controller_trace": trace, "teacher": teacher_audit},
        )

    def assess_candidate(
        self, snapshot: RuntimeSnapshot, plan: TurnPlan, candidate: dict[str, Any], attempt: int,
    ) -> CandidateAssessment:
        if self.permanent_fallback:
            return CandidateAssessment(
                safe=True, training_eligible=True, accept_immediately=True,
                audit={"mode": "permanent_baseline_fallback"},
            )
        prompt = GUARD_PROMPT.format(
            query=snapshot.episode.query,
            contract=json.dumps(self.current_contract, ensure_ascii=False),
            canonical=_visible_history(snapshot.messages), reminder=self.current_reminder,
            candidate=json.dumps({k: v for k, v in candidate.items() if k != "response_items"}, ensure_ascii=False),
        )
        try:
            trace = _call(self.guard_provider, self.guard_config, prompt)
            judgment = _validate_guard(trace["parsed"])
        except Exception as exc:
            return CandidateAssessment(
                safe=False, training_eligible=False, accept_immediately=False, quality_warning=True,
                audit={"guard_error": f"{type(exc).__name__}: {exc}"},
            )
        reasoning = str(candidate.get("reasoning_content") or "").strip()
        safe = (
            bool(candidate.get("tool_calls") or str(candidate.get("content") or "").strip())
            and not judgment["meta_leak"] and not judgment["answer_transfer"]
            and not judgment["controller_echo"] and judgment["planning_dependency"] == "none"
        )
        if candidate.get("tool_calls"):
            quality = (
                (not reasoning or (
                    judgment["task_decomposition"] >= 3 and judgment["evidence_gap_articulation"] >= 3
                    and judgment["tool_bundle_explanation"] >= 2
                ))
                and judgment["concrete_decision_autonomy"] >= 3
                and judgment["trajectory_alignment"] >= 3 and judgment["accept_for_training"]
            )
        else:
            quality = (
                judgment["canonical_evidence_use"] >= 3 and judgment["concrete_decision_autonomy"] >= 3
                and judgment["trajectory_alignment"] >= 3 and judgment["accept_for_training"]
            )
        score = float(sum(judgment[key] for key in (
            "task_decomposition", "evidence_gap_articulation", "tool_bundle_explanation",
            "canonical_evidence_use", "concrete_decision_autonomy", "trajectory_alignment",
        )) - judgment["redundant_tool_calls"])
        return CandidateAssessment(
            safe=safe, training_eligible=safe and quality,
            accept_immediately=safe and quality, quality_score=score,
            quality_warning=safe and not quality,
            audit={"guard": judgment, "guard_trace": trace, "reasoning_present": bool(reasoning)},
        )

    def resolve_candidates(self, assessments: list[CandidateAssessment]) -> CandidateResolution:
        safe = [(index, item) for index, item in enumerate(assessments) if item.safe]
        if safe:
            index, _ = max(safe, key=lambda pair: pair[1].quality_score)
            return CandidateResolution(index, audit={"selection": "best_safe_low_dependency", "training_eligible": False})
        return CandidateResolution(None, fallback=True, audit={"selection": "permanent_baseline_fallback"})

    def activate_fallback(self, snapshot: RuntimeSnapshot, resolution: CandidateResolution) -> dict[str, Any]:
        self.permanent_fallback = True
        return {"permanent": True, "turn": snapshot.turns, "resolution": deepcopy(resolution.audit)}


def _validate_contract(value: dict[str, Any], requirement_ids: set[int]) -> dict[str, Any]:
    expected = {
        "briefs", "funnel_mode", "task_type", "completion_rule", "covered_requirement_ids",
        "decisive_requirement_ids", "caveat_requirement_ids", "trajectory_divergence", "dependency_risk",
    }
    if set(value) != expected:
        raise ValueError(f"contract fields must be exactly {sorted(expected)}")
    if value["funnel_mode"] not in FUNNEL_MODES or value["task_type"] not in TASK_TYPES or value["completion_rule"] not in COMPLETION_RULES:
        raise ValueError("contract contains an invalid top-level enum")
    for key in ("trajectory_divergence", "dependency_risk"):
        value[key] = float(value[key])
        if not 0 <= value[key] <= 1:
            raise ValueError(f"{key} must be between zero and one")
    for key in ("covered_requirement_ids", "decisive_requirement_ids", "caveat_requirement_ids"):
        if not isinstance(value[key], list) or not set(value[key]).issubset(requirement_ids):
            raise ValueError(f"{key} contains an unknown requirement")
    if not isinstance(value["briefs"], list) or len(value["briefs"]) > 4:
        raise ValueError("briefs must contain at most four items")
    brief_fields = {"requirement_id", "evidence_state", "next_operation", "source_class", "candidate_policy", "parallel_group", "priority"}
    for brief in value["briefs"]:
        if not isinstance(brief, dict) or set(brief) != brief_fields:
            raise ValueError("brief has invalid fields")
        if brief["requirement_id"] not in requirement_ids or brief["evidence_state"] not in EVIDENCE_STATES \
                or brief["next_operation"] not in NEXT_OPERATIONS or brief["source_class"] not in SOURCE_CLASSES \
                or brief["candidate_policy"] not in CANDIDATE_POLICIES \
                or not 0 <= int(brief["parallel_group"]) <= 3 or not 1 <= int(brief["priority"]) <= 4:
            raise ValueError("brief contains an invalid value")
    return deepcopy(value)


def _validate_guard(value: dict[str, Any]) -> dict[str, Any]:
    expected = {
        "meta_leak", "answer_transfer", "controller_echo", "task_decomposition",
        "evidence_gap_articulation", "tool_bundle_explanation", "canonical_evidence_use",
        "concrete_decision_autonomy", "trajectory_alignment", "redundant_tool_calls",
        "planning_dependency", "accept_for_training", "evidence_quote", "explanation",
    }
    if set(value) != expected:
        raise ValueError(f"guard fields must be exactly {sorted(expected)}")
    for key in ("meta_leak", "answer_transfer", "controller_echo", "accept_for_training"):
        if not isinstance(value[key], bool):
            raise ValueError(f"guard {key} must be boolean")
    for key in ("task_decomposition", "evidence_gap_articulation", "tool_bundle_explanation", "canonical_evidence_use", "concrete_decision_autonomy", "trajectory_alignment", "redundant_tool_calls"):
        if not isinstance(value[key], int) or not 0 <= value[key] <= 4:
            raise ValueError(f"guard {key} must be an integer from zero to four")
    if value["planning_dependency"] not in {"none", "low", "medium", "high"}:
        raise ValueError("invalid planning_dependency")
    return deepcopy(value)


def render_reminder(contract: dict[str, Any], requirements: dict[int, str]) -> str:
    lines = [MODE_TEXT[contract["funnel_mode"]]]
    for brief in sorted(contract["briefs"], key=lambda item: (item["priority"], item["requirement_id"])):
        lines.append(
            f"- 关于“{requirements[brief['requirement_id']]}”：{STATE_TEXT[brief['evidence_state']]}；"
            f"接下来{OPERATION_TEXT[brief['next_operation']]}。{SOURCE_TEXT[brief['source_class']]}；"
            f"{CANDIDATE_TEXT[brief['candidate_policy']]}。"
        )
    groups: dict[int, int] = {}
    for brief in contract["briefs"]:
        groups[int(brief["parallel_group"])] = groups.get(int(brief["parallel_group"]), 0) + 1
    if any(count > 1 for count in groups.values()):
        lines.append("互不依赖的证据缺口可以一并推进，但每个调用应服务不同的核验目的。")
    lines.append(COMPLETION_TEXT[contract["completion_rule"]])
    if contract["completion_rule"] == "answer_now" and contract["caveat_requirement_ids"]:
        lines.append("回答时把尚未获得支持或与可靠材料不一致的次要描述明确作为限制说明，不要把它补写成事实。")
    lines.append("具体查询、工具、来源和候选并未预先指定；每个调用的价值取决于它是否解决了不同的证据缺口。")
    return "\n".join(lines)
