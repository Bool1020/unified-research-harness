#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from urllib.request import urlopen


DATASET_URL = "https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv"


def decrypt(ciphertext_b64: str, password: str) -> str:
    encrypted = base64.b64decode(ciphertext_b64)
    digest = sha256(password.encode()).digest()
    key = (digest * (len(encrypted) // len(digest) + 1))[:len(encrypted)]
    return bytes(left ^ right for left, right in zip(encrypted, key)).decode()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare a local, gitignored BrowseComp smoke-test subset."
    )
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--output", default="benchmarks/browsecomp_smoke.jsonl")
    args = parser.parse_args()
    if args.limit < 1:
        raise ValueError("--limit must be positive")

    with urlopen(DATASET_URL, timeout=60) as response:
        content = response.read().decode("utf-8-sig")
    rows = csv.DictReader(io.StringIO(content))
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with destination.open("w", encoding="utf-8") as stream:
        for index, row in enumerate(rows):
            canary = row["canary"]
            sample = {
                "id": f"browsecomp-{index}",
                "problem": decrypt(row["problem"], canary),
                "answer": decrypt(row["answer"], canary),
            }
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
            written += 1
            if written >= args.limit:
                break
    print(json.dumps({"output": str(destination), "samples": written}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
