from __future__ import annotations

import pytest

from unified_harness import RuntimeConfig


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
