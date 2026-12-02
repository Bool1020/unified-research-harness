from unified_harness.runtime.config import ContextPolicy, RuntimeConfig
from unified_harness.runtime.context_manager import ContextManager


def test_compaction_trigger_uses_only_reported_input_tokens():
    manager = ContextManager(ContextPolicy(max_input_tokens=128_000, compact_trigger_tokens=112_000))

    assert not manager.should_compact(None)
    assert not manager.should_compact(111_999)
    assert manager.should_compact(112_000)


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
