"""切分 rewrite SFT 数据为 train/dev/test。

用法:
    python3 code/experiments/split_rewrite_sft.py \
        --input data/rewrite/pku_rewrite_sft.jsonl \
        --outdir data/rewrite \
        --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="切分 rewrite SFT 数据")
    parser.add_argument("--input", default="data/rewrite/pku_rewrite_sft.jsonl")
    parser.add_argument("--outdir", default="data/rewrite")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    args = parser.parse_args()

    rows = read_jsonl(REPO_ROOT / args.input)
    rng = random.Random(args.seed)
    rng.shuffle(rows)

    n = len(rows)
    n_dev = int(n * args.dev_ratio)
    n_test = int(n * args.test_ratio)
    dev = rows[:n_dev]
    test = rows[n_dev:n_dev + n_test]
    train = rows[n_dev + n_test:]

    outdir = REPO_ROOT / args.outdir
    write_jsonl(outdir / "pku_rewrite_sft_train.jsonl", train)
    write_jsonl(outdir / "pku_rewrite_sft_dev.jsonl", dev)
    write_jsonl(outdir / "pku_rewrite_sft_test.jsonl", test)

    report = {
        "input": args.input,
        "total": n,
        "train": len(train),
        "dev": len(dev),
        "test": len(test),
        "seed": args.seed,
    }
    (outdir / "pku_rewrite_sft_split_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
