from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from unified_harness.tools import tools_from_dict
from unified_harness.tools.visit import _ascii_url


def test_tool_config_selects_tools():
    registry = tools_from_dict({
        "tools": {
            "enabled": ["visit", "python"],
            "python": {"max_output_chars": 1000},
        }
    })
    assert not hasattr(registry, "version")
    assert [schema["function"]["name"] for schema in registry.schemas()] == ["python", "visit"]


def test_tool_config_rejects_unknown_tool():
    with pytest.raises(ValueError, match="unknown configured tools"):
        tools_from_dict({"tools": {"enabled": ["browser_magic"]}})


def test_visit_blocks_private_networks_by_default():
    registry = tools_from_dict({"tools": {"enabled": ["visit"]}})
    with pytest.raises(ValueError, match="private or non-global"):
        registry.execute("visit", {"url": "http://127.0.0.1/private"})


def test_jina_visit_requires_configured_api_key(monkeypatch):
    monkeypatch.delenv("JINA_API_KEY", raising=False)
    registry = tools_from_dict({
        "tools": {
            "enabled": ["visit"],
            "visit": {"provider": "jina", "allow_private_networks": True},
        }
    })
    with pytest.raises(RuntimeError, match="JINA_API_KEY is required"):
        registry.execute("visit", {"url": "https://example.com"})


def test_jina_visit_blocks_explicit_private_target(monkeypatch):
    monkeypatch.setenv("JINA_API_KEY", "jina_test")
    registry = tools_from_dict({
        "tools": {"enabled": ["visit"], "visit": {"provider": "jina"}}
    })
    with pytest.raises(ValueError, match="private or non-global"):
        registry.execute("visit", {"url": "http://127.0.0.1/private"})


def test_python_tool_uses_configured_output_limit():
    registry = tools_from_dict({"tools": {"enabled": ["python"], "python": {"max_output_chars": 1000}}})
    result = registry.execute("python", json.dumps({"code": "print('x' * 2000)"}), timeout=5)
    assert result["exit_code"] == 0
    assert len(result["stdout"]) == 1000


def test_alibaba_python_requires_api_key(monkeypatch):
    monkeypatch.delenv("E2B_API_KEY", raising=False)
    registry = tools_from_dict({
        "tools": {"enabled": ["python"], "python": {"provider": "alibaba"}}
    })
    with pytest.raises(RuntimeError, match="E2B_API_KEY is required"):
        registry.execute("python", {"code": "print('hello')"})


def test_alibaba_python_executes_and_destroys_sandbox(monkeypatch):
    calls = {}

    class FakeSandbox:
        @classmethod
        def create(cls, **kwargs):
            calls["create"] = kwargs
            return cls()

        def run_code(self, code, timeout=None, request_timeout=None):
            calls["run_code"] = (code, timeout)
            calls["run_request_timeout"] = request_timeout
            return SimpleNamespace(
                logs=SimpleNamespace(stdout=["hello\n"], stderr=[]),
                text=None,
                error=None,
            )

        def kill(self, **kwargs):
            calls["killed"] = True
            calls["kill_kwargs"] = kwargs

    monkeypatch.setenv("E2B_API_KEY", "e2b_test")
    monkeypatch.setitem(
        sys.modules,
        "e2b_code_interpreter",
        SimpleNamespace(Sandbox=FakeSandbox),
    )
    registry = tools_from_dict({
        "tools": {
            "enabled": ["python"],
            "python": {
                "provider": "alibaba",
                "api_url": "https://api.cn-hangzhou.sandbox.aliyuncs.com",
                "domain": "cn-hangzhou.sandbox.aliyuncs.com",
            },
        }
    })
    result = registry.execute("python", {"code": "print('hello')"}, timeout=30)

    assert result == {"exit_code": 0, "stdout": "hello\n", "stderr": ""}
    assert calls["create"]["api_key"] == "e2b_test"
    assert calls["create"]["template"] == "code-interpreter-v1"
    assert calls["run_code"] == ("print('hello')", 30)
    assert calls["create"]["request_timeout"] == 30.0
    assert calls["run_request_timeout"] == 45.0
    assert calls["killed"] is True
    assert calls["kill_kwargs"]["request_timeout"] == 15.0


def test_alibaba_python_defaults_timeout_and_ignores_kill_errors(monkeypatch):
    calls = {}

    class FakeSandbox:
        @classmethod
        def create(cls, **kwargs):
            calls["create"] = kwargs
            return cls()

        def run_code(self, code, timeout=None, request_timeout=None):
            calls["run_code"] = (code, timeout, request_timeout)
            return SimpleNamespace(
                logs=SimpleNamespace(stdout=["ok\n"], stderr=[]),
                text=None,
                error=None,
            )

        def kill(self, **kwargs):
            calls["kill_kwargs"] = kwargs
            raise TimeoutError("kill timed out")

    monkeypatch.setenv("E2B_API_KEY", "e2b_test")
    monkeypatch.setitem(
        sys.modules,
        "e2b_code_interpreter",
        SimpleNamespace(Sandbox=FakeSandbox),
    )
    registry = tools_from_dict({
        "tools": {
            "enabled": ["python"],
            "python": {"provider": "alibaba"},
        }
    })
    result = registry.execute("python", {"code": "print('ok')"}, timeout=None)

    assert result == {"exit_code": 0, "stdout": "ok\n", "stderr": ""}
    assert calls["create"]["request_timeout"] == 30.0
    assert calls["run_code"] == ("print('ok')", 120.0, 135.0)
    assert calls["kill_kwargs"]["request_timeout"] == 15.0


def test_visit_normalizes_unicode_iris_for_http_clients():
    normalized = _ascii_url("https://例子.测试/路径?q=中文")

    assert normalized.isascii()
    assert normalized.startswith("https://xn--")
    assert "/%E8%B7%AF%E5%BE%84" in normalized
    assert "q=%E4%B8%AD%E6%96%87" in normalized


def test_alibaba_wall_deadline_ends_heartbeat_stream(monkeypatch):
    import threading
    from unified_harness.tools.python import python_tool

    killed = threading.Event()

    class FakeSandbox:
        @classmethod
        def create(cls, **kwargs):
            return cls()

        def run_code(self, *args, **kwargs):
            killed.wait(2)

        def kill(self, **kwargs):
            killed.set()

    monkeypatch.setenv("E2B_API_KEY", "fake")
    monkeypatch.setitem(sys.modules, "e2b_code_interpreter", SimpleNamespace(Sandbox=FakeSandbox))
    with pytest.raises(TimeoutError, match="execution exceeded"):
        python_tool(provider="alibaba").invoke({"code": "pass"}, timeout=0.01)
    assert killed.is_set()
