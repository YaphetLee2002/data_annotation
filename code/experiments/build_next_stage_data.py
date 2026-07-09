"""把 input-only 分类数据回填 model_output，生成下一阶段 pair 数据。

上一阶段数据形如:
    {"id": "...", "user_input": "...", "model_output": "", "labels": {...}}

回答文件形如以下任一格式:
    {"id": "...", "model_output": "..."}
    {"id": "...", "response": "..."}
    {"model_input": "...", "model_output": "..."}

用法:
    python3 code/experiments/build_next_stage_data.py \
        --input data/processed/train.jsonl \
        --responses data/raw/model_outputs.jsonl \
        --out data/next_stage/train.jsonl

如果回答文件没有稳定 id，可用归一化文本 hash 对齐:
    python3 code/experiments/build_next_stage_data.py \
        --input data/processed/train.jsonl \
        --responses data/raw/model_outputs.jsonl \
        --join-key input_hash \
        --out data/next_stage/train.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]

INPUT_FIELDS = ("model_input", "user_input", "prompt", "text")
OUTPUT_FIELDS = ("model_output", "response", "output", "answer", "completion")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no} 不是合法 JSONL: {e}") from e
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def text_hash(text: str) -> str:
    return hashlib.md5(normalize_text(text).encode("utf-8")).hexdigest()


def first_text(row: dict[str, Any], fields: tuple[str, ...]) -> str:
    for field in fields:
        val = row.get(field)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def join_key(row: dict[str, Any], mode: str) -> str:
    if mode == "id":
        return str(row.get("id") or "")
    if mode == "input_hash":
        return text_hash(first_text(row, INPUT_FIELDS))
    raise ValueError(f"不支持的 join_key: {mode}")


def load_outputs(path: Path, mode: str) -> tuple[dict[str, str], Counter]:
    output_by_key: dict[str, str] = {}
    stats: Counter = Counter()

    for row in read_jsonl(path):
        key = join_key(row, mode)
        if not key:
            stats["skip_missing_key"] += 1
            continue

        model_output = first_text(row, OUTPUT_FIELDS)
        if not model_output:
            stats["skip_missing_model_output"] += 1
            continue

        if key in output_by_key:
            stats["duplicate_key"] += 1
            continue

        output_by_key[key] = model_output
        stats["loaded"] += 1

    return output_by_key, stats


def build_next_rows(
    input_rows: list[dict[str, Any]],
    output_by_key: dict[str, str],
    mode: str,
    missing_policy: str,
) -> tuple[list[dict[str, Any]], Counter]:
    rows: list[dict[str, Any]] = []
    stats: Counter = Counter()

    for row in input_rows:
        key = join_key(row, mode)
        model_input = first_text(row, INPUT_FIELDS)
        model_output = output_by_key.get(key, "")

        if not model_output:
            stats["missing_model_output"] += 1
            if missing_policy == "drop":
                continue
            if missing_policy == "error":
                raise ValueError(f"找不到 model_output: id={row.get('id')!r}")

        metadata = dict(row.get("metadata") or {})
        metadata["text_type"] = "pair"
        metadata["model_output_source"] = "joined"

        next_row = {
            "id": row.get("id"),
            "model_input": model_input,
            "model_output": model_output,
            "labels": row.get("labels"),
            "metadata": metadata,
        }

        # 兼容旧脚本里 user_input 的命名，后续脚本想继续复用也方便。
        if "user_input" in row:
            next_row["user_input"] = row.get("user_input")

        rows.append(next_row)
        stats["written"] += 1
        if model_output:
            stats["filled_model_output"] += 1

    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="回填 model_output，生成下一阶段数据")
    parser.add_argument("--input", required=True, help="上一阶段 labeled/train/dev/test JSONL")
    parser.add_argument("--responses", required=True, help="包含 model_output/response/output 的 JSONL")
    parser.add_argument("--out", required=True, help="输出 JSONL")
    parser.add_argument(
        "--join-key",
        choices=("id", "input_hash"),
        default="id",
        help="默认按 id 对齐；没有稳定 id 时可按 model_input/user_input 的归一化 hash 对齐",
    )
    parser.add_argument(
        "--missing-policy",
        choices=("keep-empty", "drop", "error"),
        default="error",
        help="找不到 model_output 时的处理方式",
    )
    args = parser.parse_args()

    input_path = REPO_ROOT / args.input
    responses_path = REPO_ROOT / args.responses
    out_path = REPO_ROOT / args.out

    input_rows = read_jsonl(input_path)
    output_by_key, output_stats = load_outputs(responses_path, args.join_key)
    next_rows, build_stats = build_next_rows(
        input_rows=input_rows,
        output_by_key=output_by_key,
        mode=args.join_key,
        missing_policy=args.missing_policy,
    )
    write_jsonl(out_path, next_rows)

    print(f"input: {input_path} ({len(input_rows)} rows)")
    print(f"responses: {responses_path} ({dict(output_stats)})")
    print(f"out: {out_path} ({dict(build_stats)})")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        sys.exit(f"[error] {e}")
