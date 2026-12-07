from __future__ import annotations

from pathlib import Path

import pytest

from unified_harness import CompactionModelConfig, ContextPolicy, RuntimeConfig


def test_yaml_loads_versioned_prompt_file_into_hash(tmp_path):
    prompt = tmp_path / "prompt.md"
    prompt.write_text("evidence-first prompt\n", encoding="utf-8")
    config_file = tmp_path / "runtime.yaml"
    config_file.write_text(
        "runtime:\n  model: fake\n  system_prompt_file: prompt.md\n  system_prompt_version: test-v1\n",
        encoding="utf-8",
    )
    first = RuntimeConfig.from_yaml(config_file)
    assert first.system_prompt == "evidence-first prompt"
    prompt.write_text("changed prompt\n", encoding="utf-8")
    second = RuntimeConfig.from_yaml(config_file)
    assert first.config_hash != second.config_hash


def test_yaml_rejects_inline_and_file_prompt_together(tmp_path):
    (tmp_path / "prompt.md").write_text("file", encoding="utf-8")
    config_file = tmp_path / "runtime.yaml"
    config_file.write_text(
        "runtime:\n  model: fake\n  system_prompt: inline\n  system_prompt_file: prompt.md\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="either system_prompt"):
        RuntimeConfig.from_yaml(config_file)


def test_default_time_budget_finalization_reserve_and_tool_retry():
    cfg = RuntimeConfig(model="fake")
    assert cfg.time_budget_seconds == 1800.0
    assert cfg.finalization_reserve_seconds == 120.0
    assert cfg.tool_retry.max_attempts == 3

    with pytest.raises(ValueError, match="finalization_reserve_seconds"):
        RuntimeConfig(model="fake", time_budget_seconds=100, finalization_reserve_seconds=120)
    with pytest.raises(ValueError, match="finalization_reserve_seconds"):
        RuntimeConfig(model="fake", finalization_reserve_seconds=-1)


def test_repository_runtime_configs_load_with_updated_budgets():
    repo_root = Path(__file__).resolve().parents[2]
    for name in ("runtime.yaml", "runtime.widesearch.yaml", "runtime.gpt.example.yaml"):
        cfg = RuntimeConfig.from_yaml(repo_root / "configs" / name)
        assert cfg.time_budget_seconds == 1800.0
        assert cfg.finalization_reserve_seconds == 120.0
        assert cfg.tool_retry.max_attempts == 3

    smoke = RuntimeConfig.from_yaml(repo_root / "configs" / "runtime.smoke.yaml")
    assert smoke.time_budget_seconds == 300.0
    assert smoke.finalization_reserve_seconds == 60.0


def test_compaction_model_config_supports_decoupled_and_same_model_modes():
    # 默认回退到被测模型
    default_cfg = RuntimeConfig(model="eval-model", endpoint="https://eval.test/v1", api_key_env="EVAL_KEY")
    resolved_default = default_cfg.resolved_compaction_config()
    assert resolved_default.model == "eval-model"
    assert resolved_default.endpoint == "https://eval.test/v1"
    assert not default_cfg.uses_separate_compaction_provider

    # 独立配置压缩模型、独立端点与自定义参数
    decoupled = RuntimeConfig.from_dict({
        "model": "eval-model",
        "endpoint": "https://eval.test/v1",
        "context": {
            "max_input_tokens": 128_000,
            "compact_trigger_tokens": 112_000,
            "compaction_model": {
                "model": "summary-model",
                "endpoint": "https://summary.test/v1",
                "api_key_env": "SUMMARY_KEY",
                "temperature": 0.1,
                "max_output_tokens": 1024,
                "provider_profile": "vllm",
                "reasoning_effort": "low",
                "thinking_enabled": True,
                "thinking_budget_tokens": 512,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
            },
        },
    })
    assert decoupled.uses_separate_compaction_provider
    resolved = decoupled.resolved_compaction_config()
    assert resolved.model == "summary-model"
    assert resolved.endpoint == "https://summary.test/v1"
    assert resolved.api_key_env == "SUMMARY_KEY"
    assert resolved.max_output_tokens == 1024
    assert resolved.provider_profile == "vllm"
    assert resolved.reasoning_effort == "low"
    assert resolved.thinking_enabled is True
    assert resolved.thinking_budget_tokens == 512
    assert resolved.extra_body == {"chat_template_kwargs": {"enable_thinking": True}}
    assert decoupled.config_hash != default_cfg.config_hash

    # 字符串简写形式也应支持
    shorthand = RuntimeConfig.from_dict({
        "model": "eval-model",
        "context": ContextPolicy.from_dict({"compaction_model": "shared-endpoint-summarizer"}),
    })
    assert isinstance(shorthand.context.compaction_model, CompactionModelConfig)
    assert shorthand.context.compaction_model.model == "shared-endpoint-summarizer"
    assert not shorthand.uses_separate_compaction_provider


@pytest.mark.parametrize("effort", ["none", "minimal", "low", "medium", "high", "xhigh", "max"])
def test_compaction_reasoning_effort_accepts_supported_superset(effort):
    assert CompactionModelConfig(reasoning_effort=effort).reasoning_effort == effort


def test_compaction_reasoning_controls_validate_values():
    with pytest.raises(ValueError, match="reasoning_effort"):
        CompactionModelConfig(reasoning_effort="turbo")
    with pytest.raises(ValueError, match="provider_profile"):
        CompactionModelConfig(provider_profile="unknown")
    with pytest.raises(ValueError, match="thinking_budget_tokens"):
        CompactionModelConfig(thinking_budget_tokens=0)
