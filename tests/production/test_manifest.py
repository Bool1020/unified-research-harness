from unified_harness.production.manifest import Manifest
from unified_harness.schemas.episode import EpisodeInput, EpisodeResult, EpisodeStatus


def test_crash_recovery_claims_once_and_preserves_success(tmp_path):
    manifest = Manifest(tmp_path / "manifest.sqlite3")
    manifest.seed([EpisodeInput("s", "q")], "hash")
    first = manifest.claim("hash")
    assert first is not None
    assert manifest.recover_interrupted("hash") == 1
    second = manifest.claim("hash")
    assert second is not None and second.sample_id == first.sample_id
    result = EpisodeResult(second.episode.id, EpisodeStatus.SUCCEEDED, "hash", "ok", [])
    manifest.complete(second, result)
    assert manifest.claim("hash") is None
    assert manifest.counts("hash") == {"succeeded": 1}
