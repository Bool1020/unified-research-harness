from __future__ import annotations

import re
from typing import Any, Callable

from unified_harness.schemas.episode import EpisodeResult


def normalize_answer(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().casefold())


class ExactMatchJudge:
    def __call__(self, result: EpisodeResult, reference: Any) -> dict[str, Any]:
        predicted = normalize_answer(result.final_response)
        references = reference if isinstance(reference, list) else [reference]
        matched = any(predicted == normalize_answer(item) for item in references)
        return {"score": float(matched), "matched": matched}


class LabeledExactMatchJudge:
    def __init__(self, label: str) -> None:
        self.label = label
        self.pattern = re.compile(
            rf"(?im)^\s*{re.escape(label)}\s*:\s*(.*?)\s*$"
        )

    def __call__(self, result: EpisodeResult, reference: Any) -> dict[str, Any]:
        response = str(result.final_response or "")
        match = self.pattern.search(response)
        predicted = normalize_answer(match.group(1) if match else response)
        references = reference if isinstance(reference, list) else [reference]
        matched = any(predicted == normalize_answer(item) for item in references)
        return {
            "score": float(matched),
            "matched": matched,
            "parsed_label": bool(match),
        }


class ContainsJudge:
    def __call__(self, result: EpisodeResult, reference: Any) -> dict[str, Any]:
        predicted = normalize_answer(result.final_response)
        references = reference if isinstance(reference, list) else [reference]
        matched = any(normalize_answer(item) in predicted for item in references)
        return {"score": float(matched), "matched": matched}


class CallableJudge:
    def __init__(self, function: Callable[[EpisodeResult, Any], dict[str, Any]]) -> None:
        self.function = function

    def __call__(self, result: EpisodeResult, reference: Any) -> dict[str, Any]:
        return self.function(result, reference)
