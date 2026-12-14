from __future__ import annotations

from copy import deepcopy
from typing import Any

from unified_harness.runtime.model_adapter import ProviderResponse, normalize_provider_response


def raw_response(message: dict[str, Any], finish_reason: str = "stop", *, input_tokens: int = 10,
                 output_tokens: int = 5, reasoning_tokens: int = 0):
    return {
        "id": "fake",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": input_tokens, "completion_tokens": output_tokens,
                  "total_tokens": input_tokens + output_tokens,
                  "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}},
    }


class FakeProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.timeouts = []

    def complete(self, request_payload, *, timeout=None) -> ProviderResponse:
        self.requests.append(deepcopy(request_payload))
        self.timeouts.append(timeout)
        if not self.responses:
            raise AssertionError("unexpected provider call")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return normalize_provider_response(item)
