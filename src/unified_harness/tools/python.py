from __future__ import annotations

import os
import queue
import threading
import subprocess
import sys
from typing import Any

from unified_harness.runtime.tool_registry import Tool


def _stream_text(values: Any) -> str:
    return "".join(str(value) for value in (values or []))


def python_tool(
    *,
    provider: str = "local",
    template: str = "code-interpreter-v1",
    api_key_env: str = "E2B_API_KEY",
    api_url: str = "https://api.cn-hangzhou.sandbox.aliyuncs.com",
    domain: str = "cn-hangzhou.sandbox.aliyuncs.com",
    sandbox_timeout_seconds: int = 900,
    max_output_chars: int = 20_000,
) -> Tool:
    if provider not in {"local", "alibaba"}:
        raise ValueError(f"unsupported python provider: {provider}")
    sandbox_timeout_seconds = max(60, int(sandbox_timeout_seconds))
    max_output_chars = max(1_000, int(max_output_chars))

    def run_local(code: str, timeout: float | None) -> dict:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", code], capture_output=True, text=True,
            timeout=timeout, check=False,
        )
        return {
            "exit_code": completed.returncode,
            "stdout": completed.stdout[-max_output_chars:],
            "stderr": completed.stderr[-max_output_chars:],
        }

    def run_alibaba(code: str, timeout: float | None) -> dict:
        api_key = os.getenv(api_key_env, "")
        if not api_key:
            raise RuntimeError(f"{api_key_env} is required for the Alibaba sandbox")
        try:
            from e2b_code_interpreter import Sandbox
        except ImportError as exc:
            raise RuntimeError(
                "Alibaba sandbox support is not installed; run "
                "python -m pip install -e '.[sandbox]'"
            ) from exc

        # 显式传入 request_timeout 防止阿里云 E2B 沙箱网络静默挂死导致线程永久阻塞
        exec_timeout = float(timeout) if timeout is not None else 120.0
        create_req_timeout = min(30.0, max(10.0, exec_timeout))
        run_req_timeout = exec_timeout + 15.0
        sandbox = Sandbox.create(
            template=template,
            api_key=api_key,
            api_url=api_url,
            domain=domain,
            timeout=sandbox_timeout_seconds,
            request_timeout=create_req_timeout,
        )
        try:
            # Streaming heartbeats can indefinitely reset the SDK read timeout.
            results: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)

            def execute() -> None:
                try:
                    results.put((True, sandbox.run_code(
                        code, timeout=exec_timeout, request_timeout=run_req_timeout,
                    )))
                except BaseException as exc:
                    results.put((False, exc))

            worker = threading.Thread(target=execute, daemon=True)
            worker.start()
            worker.join(timeout=exec_timeout)
            if worker.is_alive():
                raise TimeoutError(f"Alibaba sandbox execution exceeded {exec_timeout} seconds")
            succeeded, execution = results.get_nowait()
            if not succeeded:
                raise execution
            stdout = _stream_text(getattr(getattr(execution, "logs", None), "stdout", None))
            stderr = _stream_text(getattr(getattr(execution, "logs", None), "stderr", None))
            result_text = getattr(execution, "text", None)
            if result_text:
                stdout += str(result_text)
                if not stdout.endswith("\n"):
                    stdout += "\n"
            error = getattr(execution, "error", None)
            if error:
                name = getattr(error, "name", "ExecutionError")
                value = getattr(error, "value", str(error))
                traceback = getattr(error, "traceback", "")
                stderr += f"{name}: {value}\n"
                if traceback:
                    stderr += str(traceback)
                    if not stderr.endswith("\n"):
                        stderr += "\n"
            return {
                "exit_code": 1 if error else 0,
                "stdout": stdout[-max_output_chars:],
                "stderr": stderr[-max_output_chars:],
            }
        finally:
            # 销毁沙箱同样限制超时并吞掉清理异常，避免退出阶段再次卡死
            try:
                sandbox.kill(request_timeout=15.0)
            except Exception:
                pass

    def run_python(code: str, _timeout: float | None = None) -> dict:
        if provider == "alibaba":
            return run_alibaba(code, _timeout)
        return run_local(code, _timeout)

    return Tool(
        name="python",
        description=(
            "Execute Python in an Alibaba Cloud Agent Sandbox."
            if provider == "alibaba"
            else "Execute Python locally in an isolated interpreter."
        ),
        parameters={
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
            "additionalProperties": False,
        },
        handler=run_python,
    )
