from unified_harness.runtime.config import CompactionModelConfig, ContextPolicy, RuntimeConfig
from unified_harness.runtime.context_manager import ContextManager


def test_compaction_trigger_uses_reported_input_plus_output_tokens():
    manager = ContextManager(ContextPolicy(max_input_tokens=128_000, compact_trigger_tokens=112_000))

    assert not manager.should_compact(None, None)
    assert not manager.should_compact(107_999, 4_000)
    assert manager.should_compact(108_000, 4_000)
    assert manager.should_compact(112_000, None)


def test_legacy_character_ratio_is_accepted_but_ignored():
    config = RuntimeConfig.from_dict({
        "model": "fake",
        "context": {
            "max_input_tokens": 128_000,
            "compact_trigger_tokens": 112_000,
            "chars_per_token": 4.0,
        },
    })

    assert not hasattr(config.context, "chars_per_token")


def test_build_summary_request_applies_independent_compaction_model_and_params():
    policy = ContextPolicy(
        max_input_tokens=128_000,
        compact_trigger_tokens=100_000,
        recent_messages=1,
        summary_max_tokens=2048,
        compaction_model=CompactionModelConfig(
            model="qwen-summarizer",
            temperature=0.2,
            top_p=0.9,
            max_output_tokens=1024,
            provider_profile="vllm",
            reasoning_effort="low",
            thinking_enabled=False,
            thinking_budget_tokens=256,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        ),
    )
    manager = ContextManager(policy)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "s", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "res1"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "2", "type": "function", "function": {"name": "s", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "2", "content": "res2"},
    ]
    req, recent = manager.build_summary_request(messages, model="eval-thinking-model")
    assert req["model"] == "qwen-summarizer"
    assert req["temperature"] == 0.2
    assert req["top_p"] == 0.9
    assert req["max_tokens"] == 1024
    assert req["reasoning_effort"] == "low"
    assert req["_harness_provider_profile"] == "vllm"
    assert req["_harness_thinking_enabled"] is False
    assert req["_harness_thinking_budget_tokens"] == 256
    assert req["chat_template_kwargs"] == {"enable_thinking": False}
    assert len(recent) == 2
    assert "tools" not in req
    assert "tool_choice" not in req
    assert "parallel_tool_calls" not in req
