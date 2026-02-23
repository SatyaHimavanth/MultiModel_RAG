from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data_dir"
INDEX_DIR = ROOT / "index_test"


def run_cmd(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )


def main() -> int:
    if not DATA_DIR.exists():
        print(f"FAIL: missing data directory: {DATA_DIR}")
        return 1

    if INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)

    try:
        ingest = run_cmd(
            [
                "uv",
                "run",
                "multimodal-rag",
                "ingest",
                "--data-dir",
                str(DATA_DIR),
                "--index-dir",
                str(INDEX_DIR),
                "--device",
                "cpu",
            ]
        )
    except subprocess.CalledProcessError as e:
        print("FAIL: ingest command failed")
        print(e.stderr.strip() or e.stdout.strip())
        return 1

    try:
        stats = json.loads(ingest.stdout)
    except json.JSONDecodeError:
        print("FAIL: ingest output was not valid JSON")
        print(ingest.stdout.strip())
        return 1

    if stats.get("indexed_records", 0) <= 0:
        print("FAIL: no records were indexed")
        print(stats)
        return 1

    try:
        query = run_cmd(
            [
                "uv",
                "run",
                "multimodal-rag",
                "query",
                "--index-dir",
                str(INDEX_DIR),
                "--question",
                "What are the main components?",
                "--generator",
                "local",
                "--device",
                "cpu",
            ]
        )
    except subprocess.CalledProcessError as e:
        print("FAIL: query command failed")
        print(e.stderr.strip() or e.stdout.strip())
        return 1

    out = query.stdout
    if "Evidence:" not in out:
        print("FAIL: query output missing evidence section")
        print(out.strip())
        return 1

    if "modality=text" not in out:
        print("FAIL: expected at least one text retrieval hit")
        print(out.strip())
        return 1

    print("PASS: smoke test succeeded")
    print(f"Indexed records: {stats.get('indexed_records')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
