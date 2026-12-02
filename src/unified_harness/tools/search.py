from __future__ import annotations

import json
import os
from urllib import request

from unified_harness.runtime.tool_registry import Tool


def search_tool(
    *,
    provider: str = "serper",
    endpoint: str = "https://google.serper.dev/search",
    api_key_env: str = "SERPER_API_KEY",
    max_results: int = 20,
) -> Tool:
    if provider != "serper":
        raise ValueError(f"unsupported search provider: {provider}")
    max_results = max(1, min(int(max_results), 100))

    def search(query: str, num_results: int = 10, _timeout: float | None = None) -> dict:
        api_key = os.getenv(api_key_env, "")
        if not api_key:
            raise RuntimeError(f"{api_key_env} is required for the search tool")
        count = max(1, min(int(num_results), max_results))
        payload = json.dumps({"q": query, "num": count}).encode()
        req = request.Request(
            endpoint, data=payload, method="POST",
            headers={"Content-Type": "application/json", "X-API-KEY": api_key},
        )
        with request.urlopen(req, timeout=_timeout) as response:
            data = json.loads(response.read().decode())
        return {
            "results": [
                {"title": row.get("title"), "url": row.get("link"), "snippet": row.get("snippet")}
                for row in data.get("organic", [])[:count]
            ]
        }

    return Tool(
        name="search",
        description="Search the web and return titles, URLs, and snippets.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "num_results": {"type": "integer", "minimum": 1, "maximum": max_results, "default": min(10, max_results)},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=search,
    )
