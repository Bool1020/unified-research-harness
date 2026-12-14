import json

from unified_harness.production import load_queries


def test_official_widesearch_ids_and_metadata_are_preserved(tmp_path):
    source = tmp_path / "widesearch.jsonl"
    source.write_text(json.dumps({
        "instance_id": "ws_en_021",
        "query": "Make a table",
        "evaluation": "{\"required\": [\"name\"]}",
        "language": "en",
    }) + "\n", encoding="utf-8")

    episode = next(iter(load_queries(source)))

    assert episode.id == "ws_en_021"
    assert episode.metadata["language"] == "en"
    assert episode.metadata["evaluation"] == "{\"required\": [\"name\"]}"
