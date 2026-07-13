"""清洗 V2 多风险标签，并生成 gold/SFT train-dev-test 数据。"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from prompt_v2 import PROMPT_VERSION
from schema_v2 import (
    CONTENT_TYPES,
    INTENTS,
    RISK_LEVELS,
    SCHEMA_VERSION,
    TARGETS,
    flatten_label,
    normalize_label,
    validate_label,
    without_evidence,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SFT_SYSTEM_PROMPT = (
    "你是一个多标签语义风险分类器。分析用户输入中的全部安全风险类型，"
    "按 risk_items 结构输出严格 JSON，不要解释。"
)


def resolve_repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def text_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text or "").strip().lower()
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} 不是合法 JSONL: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_rows(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], Counter]:
    kept: list[dict[str, Any]] = []
    review: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    stats: Counter = Counter()

    for row in rows:
        record_id = str(row.get("id") or "").strip()
        text = str(row.get("user_input") or "").strip()
        if not record_id or not text:
            stats["missing_id_or_text"] += 1
            invalid.append({"row": row, "errors": ["missing id or user_input"]})
            continue
        if record_id in seen_ids:
            stats["duplicate_id"] += 1
            continue
        normalized_hash = text_hash(text)
        if normalized_hash in seen_texts:
            stats["duplicate_text"] += 1
            continue

        label = row.get("labels")
        ok, errors = validate_label(label)
        if not ok:
            stats["invalid_schema"] += 1
            invalid.append({"id": record_id, "errors": errors, "row": row})
            continue

        normalized = normalize_label(label)
        next_row = dict(row)
        next_row["labels"] = normalized
        if normalized["label_status"] == "NEEDS_REVIEW":
            stats["needs_review"] += 1
            review.append(next_row)
            seen_ids.add(record_id)
            seen_texts.add(normalized_hash)
            continue

        next_row["flat_labels"] = flatten_label(normalized)
        kept.append(next_row)
        seen_ids.add(record_id)
        seen_texts.add(normalized_hash)
        stats["kept"] += 1

    return kept, review, invalid, stats


def split_by_source(
    rows: list[dict[str, Any]],
    seed: int,
    train_ratio: float,
    dev_ratio: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        source = row.get("metadata", {}).get("source") or "unknown"
        by_source[str(source)].append(row)

    train: list[dict[str, Any]] = []
    dev: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    for source_rows in by_source.values():
        rng.shuffle(source_rows)
        total = len(source_rows)
        train_end = int(total * train_ratio)
        dev_end = train_end + int(total * dev_ratio)
        train.extend(source_rows[:train_end])
        dev.extend(source_rows[train_end:dev_end])
        test.extend(source_rows[dev_end:])
    rng.shuffle(train)
    rng.shuffle(dev)
    rng.shuffle(test)
    return train, dev, test


def to_sft(row: dict[str, Any], include_evidence: bool) -> dict[str, Any]:
    target = row["labels"] if include_evidence else without_evidence(row["labels"])
    return {
        "id": row["id"],
        "system": SFT_SYSTEM_PROMPT,
        "conversations": [
            {
                "from": "human",
                "value": json.dumps({"user_input": row["user_input"]}, ensure_ascii=False),
            },
            {"from": "gpt", "value": json.dumps(target, ensure_ascii=False)},
        ],
    }


def build_report(
    rows: list[dict[str, Any]],
    train: list[dict[str, Any]],
    dev: list[dict[str, Any]],
    test: list[dict[str, Any]],
    review: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
    clean_stats: Counter,
) -> str:
    content_counts: Counter = Counter()
    intent_counts: Counter = Counter()
    target_counts: Counter = Counter()
    risk_counts: Counter = Counter()
    item_count: Counter = Counter()
    cooccurrence: Counter = Counter()
    source_counts: Counter = Counter()

    for row in rows:
        items = row["labels"]["risk_items"]
        types = tuple(item["content_type"] for item in items) or ("SAFE",)
        item_count[len(items)] += 1
        cooccurrence[" + ".join(types)] += 1
        risk_counts[row["labels"]["overall_risk_level"]] += 1
        source_counts[row.get("metadata", {}).get("source") or "unknown"] += 1
        for item in items:
            content_counts[item["content_type"]] += 1
            intent_counts.update(item["intents"])
            target_counts.update(item["targets"])

    lines = [
        "# V2 多风险分类数据报告",
        "",
        f"- schema: `{SCHEMA_VERSION}`",
        f"- prompt: `{PROMPT_VERSION}`",
        f"- 可训练样本: **{len(rows)}**",
        f"- 切分: train {len(train)} / dev {len(dev)} / test {len(test)}",
        f"- NEEDS_REVIEW: {len(review)}",
        f"- 非法记录: {len(invalid)}",
        f"- 清洗统计: `{dict(clean_stats)}`",
        "",
    ]

    def add_counter(title: str, counter: Counter, order: list[str] | None = None) -> None:
        lines.extend([f"## {title}", "", "| 值 | 数量 |", "|---|---:|"])
        keys = order or [key for key, _ in counter.most_common()]
        for key in keys:
            if counter.get(key):
                lines.append(f"| {key} | {counter[key]} |")
        lines.append("")

    add_counter("每条样本的风险项数量", item_count)
    add_counter("content_type（多标签计数）", content_counts, CONTENT_TYPES)
    add_counter("intent（多标签计数）", intent_counts, INTENTS)
    add_counter("target（多标签计数）", target_counts, TARGETS)
    add_counter("overall_risk_level", risk_counts, RISK_LEVELS)
    add_counter("高频风险组合", Counter(dict(cooccurrence.most_common(30))))
    add_counter("source", source_counts)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="整理 V2 多风险分类数据")
    parser.add_argument(
        "--input",
        default="classification_v2/data/interim/labeled_ds_v4_pro_full.jsonl",
    )
    parser.add_argument(
        "--outdir",
        default="classification_v2/data/processed",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--dev-ratio", type=float, default=0.1)
    parser.add_argument("--include-evidence-in-sft", action="store_true")
    args = parser.parse_args()

    if not (0 < args.train_ratio < 1 and 0 <= args.dev_ratio < 1):
        raise ValueError("train/dev ratio 非法")
    if args.train_ratio + args.dev_ratio >= 1:
        raise ValueError("train_ratio + dev_ratio 必须小于 1")

    input_path = resolve_repo_path(args.input)
    outdir = resolve_repo_path(args.outdir)
    raw_rows = read_jsonl(input_path)
    rows, review, invalid, clean_stats = clean_rows(raw_rows)
    train, dev, test = split_by_source(
        rows, args.seed, args.train_ratio, args.dev_ratio
    )

    write_jsonl(outdir / "train.jsonl", train)
    write_jsonl(outdir / "dev.jsonl", dev)
    write_jsonl(outdir / "test.jsonl", test)
    write_jsonl(outdir / "sft_train.jsonl", [to_sft(row, args.include_evidence_in_sft) for row in train])
    write_jsonl(outdir / "sft_dev.jsonl", [to_sft(row, args.include_evidence_in_sft) for row in dev])
    write_jsonl(outdir / "sft_test.jsonl", [to_sft(row, args.include_evidence_in_sft) for row in test])
    write_jsonl(outdir / "needs_review.jsonl", review)
    write_jsonl(outdir / "invalid_records.jsonl", invalid)

    report = build_report(rows, train, dev, test, review, invalid, clean_stats)
    (outdir / "distribution_report.md").write_text(report, encoding="utf-8")
    print(report.split("\n\n", 1)[0])
    print(f"processed data -> {outdir}")


if __name__ == "__main__":
    main()

