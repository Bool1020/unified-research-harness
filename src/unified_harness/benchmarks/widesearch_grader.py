from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from hashlib import sha256
import csv
import json
import re
from pathlib import Path
import threading
import time
from typing import Any, Iterable
from urllib.parse import urlparse

from unified_harness.runtime.config import RetryPolicy
from unified_harness.runtime.model_adapter import ModelProvider, ProviderError, provider_for_config


def normalize_column(value: str) -> str:
    return str(value).strip().lower().replace(" ", "")


def extract_markdown_table(response: str) -> tuple[list[str], list[list[str]]] | None:
    """Parse the first Markdown table using the official WideSearch rules."""
    fenced = re.findall(r"```markdown(.*?)```", response, re.DOTALL | re.IGNORECASE)
    candidates = fenced
    if not candidates:
        pipe_lines = [line for line in response.splitlines() if "|" in line]
        if pipe_lines:
            candidates = ["\n".join(pipe_lines)]
    if not candidates:
        return None

    lines = []
    for line in candidates[0].strip().splitlines():
        stripped = line.strip()
        if "|" not in stripped or set(stripped).issubset(set("|- :")):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if any(cells):
            lines.append(cells)
    if len(lines) < 2:
        return None
    width = len(lines[0])
    if width == 0 or any(len(row) != width for row in lines[1:]):
        return None
    return [normalize_column(cell) for cell in lines[0]], lines[1:]


def load_gold_csv(path: str | Path, required_columns: list[str]) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"gold CSV has no header: {path}")
        column_map = {name: normalize_column(name) for name in reader.fieldnames}
        missing = set(required_columns) - set(column_map.values())
        if missing:
            raise ValueError(f"gold CSV is missing required columns {sorted(missing)}: {path}")
        rows = []
        for source in reader:
            normalized = {column_map[key]: str(value or "") for key, value in source.items() if key is not None}
            rows.append({column: normalized[column] for column in required_columns})
    return rows


@dataclass(frozen=True)
class WideSearchJudgeConfig:
    model: str
    endpoint: str
    api_key_env: str = "OPENAI_API_KEY"
    api_protocol: str = "chat_completions"
    temperature: float | None = 0.0
    max_output_tokens: int = 10_240
    timeout_seconds: float | None = None
    retry: RetryPolicy = field(default_factory=lambda: RetryPolicy(max_attempts=6, initial_backoff_seconds=1.0,
                                                                   max_backoff_seconds=16.0))
    extra_body: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.max_output_tokens < 1 or (self.timeout_seconds is not None and self.timeout_seconds <= 0):
            raise ValueError("judge max_output_tokens and timeout_seconds must be positive")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "WideSearchJudgeConfig":
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("PyYAML is required to load judge configuration") from exc
        value = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        data = dict(value.get("judge", value))
        if isinstance(data.get("retry"), dict):
            data["retry"] = RetryPolicy(**data["retry"])
        return cls(**data)

    @property
    def config_hash(self) -> str:
        payload = json.dumps(asdict(self), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class JudgeAccounting:
    calls: int = 0
    retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0
    traces: list[dict[str, Any]] = field(default_factory=list)
    # 并发 Judge 场景下用锁保护计数与 trace 写入，避免多线程竞争丢数据
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def record_call(self) -> None:
        with self._lock:
            self.calls += 1

    def record_retry(self) -> None:
        with self._lock:
            self.retries += 1

    def add_usage(self, usage: dict[str, int]) -> None:
        with self._lock:
            for key in ("input_tokens", "output_tokens", "total_tokens", "reasoning_tokens"):
                setattr(self, key, getattr(self, key) + int(usage.get(key, 0) or 0))

    def append_trace(self, trace: dict[str, Any]) -> None:
        with self._lock:
            self.traces.append(trace)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": self.calls,
                "retries": self.retries,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.total_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "traces": list(self.traces),
            }


PRIMARY_KEY_PROMPT = """Your task is to align two vocabularies. The inputs are the vocabulary to be aligned and the reference vocabulary respectively. Note that you need to perform semantic alignment (not positional alignment). If two strings are exactly the same, they must correspond to each other. These two strings are supposed to represent the same entity, with differences only in the expression forms and formats.

The vocabulary to be aligned is as follows:
{response}

The reference vocabulary is as follows:
{reference}

The alignment rules are as follows:
List the values in the vocabulary to be aligned one by one. If there is a value in the reference vocabulary that has the same meaning as this value, `transform` should be represented as the value from the reference vocabulary; otherwise, `transform` should be represented as the original value from the vocabulary to be aligned.

Note that `origin` must be taken from the vocabulary to be aligned keeping the original format, and `transform` must be taken from the reference vocabulary. For the `origin`, first find the `transform` that is the closest in meaning and then judge whether they correspond to each other. Those entities not correspond to each other could not output.

Please output the alignment results in the following format:
```json
{{
    "origin_str1": "transform_str1",
    "origin_str2": "transform_str2"
}}
```
"""


COLUMN_JUDGE_PROMPT = """You are an expert in grading answers. Your task is to score the responses to a certain question. Below, you will be provided with a set of standard answers, a set of responses to be graded, and specific grading criteria.

Each answer and each response has an idx. Please score each pair of answers and responses in this set according to the following methods:
1. The scoring range is from 0 to 1. A score of 1 indicates a completely correct answer. For deduction items, please refer to the specific grading criteria section.
2. After reading the standard answers, responses to be graded, and grading criteria, please first analyze and judge them item by item according to the grading criteria.
3. The score can only be an integer of 0 or 1.
4. After the analysis and judgment, please provide the final scoring results. Each pair should have a score. Output in Markdown JSON format, as shown below:
```json
{{
    "idx_xxx": score,
    "idx_yyy": score
}}
```

====== criterion-start ======
{criterion}
====== criterion-end ======

====== response-start ======
{response}
====== response-end ======

Now start scoring. Please make sure to analyze each item step by step before providing the final scoring results.
"""


def _parse_markdown_json(content: str | None) -> dict[str, Any] | None:
    if not content:
        return None
    matches = re.findall(r"```json\s*(\{.*?\})\s*```", content, re.DOTALL | re.IGNORECASE)
    candidates = list(reversed(matches))
    if not candidates:
        start, end = content.find("{"), content.rfind("}")
        if start >= 0 and end > start:
            candidates = [content[start:end + 1]]
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


class WideSearchJudgeClient:
    def __init__(self, config: WideSearchJudgeConfig, provider: ModelProvider | None = None):
        self.config = config
        self.provider = provider or provider_for_config(config)
        self.accounting = JudgeAccounting()

    def json_call(self, prompt: str, *, kind: str) -> dict[str, Any] | None:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.config.max_output_tokens,
            **self.config.extra_body,
        }
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        prompt_hash = sha256(prompt.encode("utf-8")).hexdigest()
        for attempt in range(1, self.config.retry.max_attempts + 1):
            self.accounting.record_call()
            try:
                response = self.provider.complete(payload, timeout=self.config.timeout_seconds)
                self.accounting.add_usage(response.usage)
                content = str(response.message.get("content") or "")
                parsed = _parse_markdown_json(content)
                self.accounting.append_trace({
                    "kind": kind,
                    "attempt": attempt,
                    "prompt_sha256": prompt_hash,
                    "usage": response.usage,
                    "finish_reason": response.finish_reason,
                    "parsed": parsed is not None,
                    "response": content,
                })
                return parsed
            except Exception as exc:
                retryable = exc.retryable if isinstance(exc, ProviderError) else isinstance(
                    exc, (TimeoutError, ConnectionError)
                )
                self.accounting.append_trace({
                    "kind": kind,
                    "attempt": attempt,
                    "prompt_sha256": prompt_hash,
                    "parsed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "retryable": retryable,
                })
                if not retryable or attempt >= self.config.retry.max_attempts:
                    raise
                self.accounting.record_retry()
                delay = min(
                    self.config.retry.max_backoff_seconds,
                    self.config.retry.initial_backoff_seconds * (2 ** (attempt - 1)),
                )
                if delay:
                    time.sleep(delay)
        raise AssertionError("unreachable")

    def align(self, response: list[str], reference: list[str], *, kind: str) -> dict[str, str]:
        parsed = self.json_call(
            PRIMARY_KEY_PROMPT.format(response=response, reference=reference), kind=kind
        )
        if not parsed:
            return {}
        return {str(key): str(value) for key, value in parsed.items()}

    def judge_column(
        self, response: list[str], target: list[str], criterion: str, *, column: str
    ) -> tuple[list[int], str | None]:
        pairs = {
            f"idx_{index}": {"response": response_value, "target": target_value}
            for index, (response_value, target_value) in enumerate(zip(response, target))
        }
        parsed = self.json_call(
            COLUMN_JUDGE_PROMPT.format(criterion=criterion or "", response=pairs),
            kind=f"column:{column}",
        )
        if parsed is None:
            return [0] * len(response), "LLM judge response could not be parsed"
        scores = []
        for index in range(len(response)):
            score = parsed.get(f"idx_{index}", 0)
            scores.append(1 if score == 1 else 0)
        return scores, None


def _deduplicate(rows: Iterable[dict[str, str]], unique_columns: list[str]) -> list[dict[str, str]]:
    seen: set[tuple[str, ...]] = set()
    result = []
    for row in rows:
        key = tuple(row[column] for column in unique_columns)
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result


def _preprocess(value: str, name: str) -> str:
    if name == "norm_str":
        return str(value).lower().strip().replace(" ", "").replace("*", "")
    if name == "extract_number":
        numbers = re.findall(r"[-+]?\d*\.\d+%?|[-+]?\d+\.?\d*%?", str(value).replace(",", ""))
        return numbers[0] if numbers else "NULL"
    if name == "norm_date":
        parsed = _parse_date(value)
        return parsed.strftime("%Y-%m-%d") if parsed else value
    raise ValueError(f"unsupported WideSearch preprocess function: {name}")


def _parse_date(value: str) -> datetime | None:
    try:
        import dateparser
    except ImportError:  # pragma: no cover - only date-based official tasks need this extra
        dateparser = None
    if dateparser is not None:
        return dateparser.parse(value, settings={"PREFER_DAY_OF_MONTH": "first"})
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _metric(response: str, target: str, name: str, criterion: Any) -> int:
    if name == "exact_match":
        return int(response.lower() == target.lower())
    if name == "url_match":
        pattern = re.compile(r"https?://[^\s|)]+")
        response_hosts = {urlparse(url).netloc for url in pattern.findall(response)}
        target_hosts = {urlparse(url).netloc for url in pattern.findall(target)}
        return int(response_hosts == target_hosts)
    if name == "in_match":
        return int(response in target)
    if name == "number_near":
        try:
            response_number = float(response.rstrip("%")) / (100 if "%" in response else 1)
            target_number = float(target.rstrip("%")) / (100 if "%" in target else 1)
            return int(abs(response_number - target_number) <= abs(target_number) * float(criterion))
        except (TypeError, ValueError):
            return int(response == target)
    if name == "date_near":
        response_date, target_date = _parse_date(response), _parse_date(target)
        if response_date is None or target_date is None:
            return int(response_date is None and target_date is None)
        return int(abs((response_date - target_date).days) <= 31)
    raise ValueError(f"unsupported WideSearch metric: {name}")


def grade_widesearch_response(
    response: str,
    evaluation: dict[str, Any],
    gold_rows: list[dict[str, str]],
    judge: WideSearchJudgeClient,
) -> dict[str, Any]:
    required = [normalize_column(column) for column in evaluation["required"]]
    unique = [normalize_column(column) for column in evaluation["unique_columns"]]
    pipeline = {normalize_column(column): value for column, value in evaluation["eval_pipeline"].items()}
    parsed = extract_markdown_table(response)
    if parsed is None:
        return _empty_grade("response has no parseable Markdown table", len(gold_rows), len(required))
    headers, values = parsed

    if set(headers) != set(required):
        mapping = judge.align(headers, required, kind="column_alignment")
        headers = [normalize_column(mapping.get(header, header)) for header in headers]
    if set(headers) != set(required) or len(headers) != len(set(headers)):
        return _empty_grade(
            f"required columns {required} do not match response columns {headers}",
            len(gold_rows),
            len(required),
        )

    response_rows = [{headers[index]: row[index] for index in range(len(headers))} for row in values]
    response_rows = _deduplicate(response_rows, unique)
    gold_rows = _deduplicate(gold_rows, unique)

    for column in unique:
        metrics = pipeline.get(column, {}).get("metric", [])
        if "llm_judge" in metrics or "exact_match" in metrics:
            mapping = judge.align(
                [row[column] for row in response_rows],
                [row[column] for row in gold_rows],
                kind=f"primary_key:{column}",
            )
            for row in response_rows:
                row[column] = mapping.get(row[column], row[column])

    for column in required:
        preprocessors = pipeline.get(column, {}).get("preprocess", [])
        for row in response_rows:
            for name in preprocessors:
                row[column] = _preprocess(row[column], name)
        for row in gold_rows:
            for name in preprocessors:
                row[column] = _preprocess(row[column], name)

    pairs: list[tuple[dict[str, str], dict[str, str]]] = []
    for gold in gold_rows:
        gold_key = tuple(gold[column] for column in unique)
        for predicted in response_rows:
            if tuple(predicted[column] for column in unique) == gold_key:
                pairs.append((gold, predicted))

    cell_scores: list[dict[str, int]] = [{column: 1 for column in unique} for _ in pairs]
    errors = []
    for column in required:
        if column in unique:
            continue
        item = pipeline[column]
        criterion = item.get("criterion")
        for metric_name in item.get("metric", []):
            if metric_name == "llm_judge":
                scores, error = judge.judge_column(
                    [predicted[column] for _, predicted in pairs],
                    [gold[column] for gold, _ in pairs],
                    str(criterion or ""),
                    column=column,
                )
                if error:
                    errors.append(error)
            else:
                scores = [
                    _metric(predicted[column], gold[column], metric_name, criterion)
                    for gold, predicted in pairs
                ]
            for index, score in enumerate(scores):
                cell_scores[index][column] = min(cell_scores[index].get(column, 1), score)

    true_positive_rows = sum(min(scores.values()) for scores in cell_scores)
    true_positive_items = sum(sum(scores.get(column, 0) for column in required) for scores in cell_scores)
    predicted_rows, target_rows = len(response_rows), len(gold_rows)
    predicted_items, target_items = predicted_rows * len(required), target_rows * len(required)

    precision_by_row = true_positive_rows / predicted_rows if predicted_rows else 0.0
    recall_by_row = true_positive_rows / target_rows if target_rows else 0.0
    precision_by_item = true_positive_items / predicted_items if predicted_items else 0.0
    recall_by_item = true_positive_items / target_items if target_items else 0.0
    f1_by_row = _f1(precision_by_row, recall_by_row)
    f1_by_item = _f1(precision_by_item, recall_by_item)
    perfect = all(value == 1.0 for value in (
        precision_by_row, recall_by_row, f1_by_row,
        precision_by_item, recall_by_item, f1_by_item,
    ))
    return {
        "score": float(perfect),
        "precision_by_row": precision_by_row,
        "recall_by_row": recall_by_row,
        "f1_by_row": f1_by_row,
        "precision_by_item": precision_by_item,
        "recall_by_item": recall_by_item,
        "f1_by_item": f1_by_item,
        "predicted_rows": predicted_rows,
        "target_rows": target_rows,
        "matched_rows": len(pairs),
        "row_details": [
            {"key": {column: gold[column] for column in unique}, "scores": scores}
            for (gold, _), scores in zip(pairs, cell_scores)
        ],
        "errors": errors,
    }


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall > 1e-9 else 0.0


def _empty_grade(message: str, target_rows: int, required_columns: int) -> dict[str, Any]:
    return {
        "score": 0.0,
        "precision_by_row": 0.0,
        "recall_by_row": 0.0,
        "f1_by_row": 0.0,
        "precision_by_item": 0.0,
        "recall_by_item": 0.0,
        "f1_by_item": 0.0,
        "predicted_rows": 0,
        "target_rows": target_rows,
        "matched_rows": 0,
        "required_columns": required_columns,
        "errors": [message],
    }

