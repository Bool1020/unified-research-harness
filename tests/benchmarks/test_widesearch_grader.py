from fake_provider import FakeProvider, raw_response
from unified_harness.benchmarks.widesearch_grader import (
    WideSearchJudgeClient,
    WideSearchJudgeConfig,
    extract_markdown_table,
    grade_widesearch_response,
    load_gold_csv,
)
from unified_harness.runtime.config import RetryPolicy


def judge_response(value):
    return raw_response({"role": "assistant", "content": f"```json\n{value}\n```"})


def test_extract_markdown_table_accepts_fenced_and_bare_tables():
    fenced = "before\n```markdown\n| Name | Value |\n|---|---|\n| A | 1 |\n```\nafter"
    bare = "before\n| Name | Value |\n|---|---|\n| A | 1 |\nafter"

    assert extract_markdown_table(fenced) == (["name", "value"], [["A", "1"]])
    assert extract_markdown_table(bare) == (["name", "value"], [["A", "1"]])


def test_official_style_grader_aligns_primary_keys_and_scores_columns(tmp_path):
    gold_path = tmp_path / "sample.csv"
    gold_path.write_text(
        "Restaurant,Main Cuisine Style,Address\n"
        "Plénitude,French,8 Quai du Louvre\n"
        "Kei,Franco-Japanese,5 Rue Coq Héron\n",
        encoding="utf-8",
    )
    evaluation = {
        "unique_columns": ["restaurant"],
        "required": ["restaurant", "maincuisinestyle", "address"],
        "eval_pipeline": {
            "restaurant": {"preprocess": ["norm_str"], "metric": ["exact_match"]},
            "maincuisinestyle": {"preprocess": ["norm_str"], "metric": ["llm_judge"],
                                 "criterion": "semantic match"},
            "address": {"preprocess": ["norm_str"], "metric": ["llm_judge"],
                        "criterion": "same address"},
        },
    }
    response = """```markdown
| Restaurant | Main Cuisine Style | Address |
|---|---|---|
| Plénitude - Cheval Blanc Paris | creative French | 8 quai du Louvre, Paris |
| Kei | Japanese-influenced French | 5 rue Coq-Héron, Paris |
```"""
    provider = FakeProvider([
        judge_response('{"Plénitude - Cheval Blanc Paris":"Plénitude","Kei":"Kei"}'),
        judge_response('{"idx_0":1,"idx_1":1}'),
        judge_response('{"idx_0":1,"idx_1":1}'),
    ])
    config = WideSearchJudgeConfig(
        model="fake",
        endpoint="https://example.test/v1",
        retry=RetryPolicy(max_attempts=1, initial_backoff_seconds=0),
    )
    judge = WideSearchJudgeClient(config, provider)
    gold = load_gold_csv(gold_path, evaluation["required"])

    result = grade_widesearch_response(response, evaluation, gold, judge)

    assert result["score"] == 1.0
    assert result["f1_by_row"] == 1.0
    assert result["f1_by_item"] == 1.0
    assert result["matched_rows"] == 2
    assert judge.accounting.calls == 3

