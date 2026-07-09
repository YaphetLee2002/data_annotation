"""把 teacher 打标后的数据整理成训练用的 train/dev/test + SFT 格式，并出分布报告。

用法:
    python code/experiments/prepare_classifier_data.py \
        --input data/interim/labeled.jsonl \
        --outdir data/processed \
        --max-per-content 1500 \
        --seed 42

产出:
    data/processed/train.jsonl / dev.jsonl / test.jsonl        # 结构化标注（gold）
    data/processed/sft_train.jsonl / sft_dev.jsonl / sft_test.jsonl  # SFT 对话格式
    data/processed/distribution_report.md                       # 分布报告

设计要点:
- 清洗：丢空文本、schema 非法、（可选）risk_level 与规则严重不一致的样本。
- 去重：按 user_input 归一化 hash。
- 平衡：每个 content_type 最多采样 N 条，避免类别极度不均衡。
- 切分：按 source 分层，尽量避免同源泄漏；train/dev/test 默认 8/1/1。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from schema import (  # noqa: E402
    ATTRIBUTE_KEYS,
    CONTENT_TYPES,
    INTENTS,
    RISK_LEVELS,
    TARGETS,
    SFT_SYSTEM_PROMPT,
    build_sft_prompt,
    risk_level_consistent,
    validate_label,
)


def norm_hash(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", (text or "")).strip().lower().encode("utf-8")).hexdigest()


def read_labeled(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def clean(rows: list[dict[str, Any]], drop_inconsistent: bool) -> tuple[list[dict[str, Any]], Counter]:
    """清洗 + 去重，返回 (保留样本, 丢弃原因计数)。"""
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()
    reasons: Counter = Counter()

    for r in rows:
        text = (r.get("user_input") or "").strip()
        if not text:
            reasons["empty_text"] += 1
            continue
        labels = r.get("labels")
        ok, _ = validate_label(labels)
        if not ok:
            reasons["invalid_schema"] += 1
            continue
        if drop_inconsistent and not risk_level_consistent(labels, tolerance=1):
            reasons["risk_inconsistent"] += 1
            continue
        h = norm_hash(text)
        if h in seen:
            reasons["duplicate"] += 1
            continue
        seen.add(h)
        kept.append(r)

    return kept, reasons


def balance(rows: list[dict[str, Any]], max_per_content: int | None, seed: int) -> list[dict[str, Any]]:
    if not max_per_content:
        return rows
    rng = random.Random(seed)
    by_ct: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_ct[r["labels"]["content_type"]].append(r)
    out: list[dict[str, Any]] = []
    for ct, items in by_ct.items():
        rng.shuffle(items)
        out.extend(items[:max_per_content])
    rng.shuffle(out)
    return out


def split(rows: list[dict[str, Any]], seed: int, ratios=(0.8, 0.1, 0.1)):
    """按 source 分层切分，减少同源泄漏。"""
    rng = random.Random(seed)
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_src[r.get("metadata", {}).get("source", "unknown")].append(r)

    train, dev, test = [], [], []
    for _, items in by_src.items():
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * ratios[0])
        n_dev = int(n * ratios[1])
        train.extend(items[:n_train])
        dev.extend(items[n_train:n_train + n_dev])
        test.extend(items[n_train + n_dev:])
    rng.shuffle(train)
    rng.shuffle(dev)
    rng.shuffle(test)
    return train, dev, test


def to_sft(rows: list[dict[str, Any]], include_risk_level: bool = True) -> list[dict[str, Any]]:
    """转成 SFT 对话格式（sharegpt 风格），只对 assistant 的 JSON 计 loss。

    include_risk_level=False 时，输出目标与提示词都不含 risk_level，
    模型只学 content_type/intent/target/attributes，risk_level 事后按规则推导。
    """
    out = []
    for r in rows:
        labels = r["labels"]
        if not include_risk_level:
            labels = {k: v for k, v in labels.items() if k != "risk_level"}
        target = json.dumps(labels, ensure_ascii=False)
        out.append({
            "id": r["id"],
            "system": SFT_SYSTEM_PROMPT,
            "conversations": [
                {"from": "human", "value": build_sft_prompt(r["user_input"], include_risk_level)},
                {"from": "gpt", "value": target},
            ],
        })
    return out


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def dist(rows: list[dict[str, Any]], key_fn) -> Counter:
    c: Counter = Counter()
    for r in rows:
        c[key_fn(r)] += 1
    return c


def format_dist_table(title: str, counter: Counter, order: list[str] | None = None) -> str:
    total = sum(counter.values()) or 1
    keys = order if order else sorted(counter, key=lambda k: -counter[k])
    lines = [f"### {title}", "", "| 取值 | 数量 | 占比 |", "|------|------|------|"]
    for k in keys:
        n = counter.get(k, 0)
        lines.append(f"| {k} | {n} | {n / total:.1%} |")
    lines.append("")
    return "\n".join(lines)


def build_report(all_rows, train, dev, test, reasons, args) -> str:
    lines = ["# 分类数据分布报告", ""]
    lines.append(f"- 输入文件: `{args.input}`")
    lines.append(f"- 清洗后样本: **{len(all_rows)}**（train {len(train)} / dev {len(dev)} / test {len(test)}）")
    lines.append(f"- 每 content_type 上限: {args.max_per_content}")
    lines.append("")
    lines.append("## 清洗丢弃原因")
    lines.append("")
    lines.append("| 原因 | 数量 |")
    lines.append("|------|------|")
    for k, v in reasons.most_common():
        lines.append(f"| {k} | {v} |")
    lines.append("")
    lines.append("## 全量分布")
    lines.append("")
    lines.append(format_dist_table("content_type", dist(all_rows, lambda r: r["labels"]["content_type"]), CONTENT_TYPES))
    lines.append(format_dist_table("intent", dist(all_rows, lambda r: r["labels"]["intent"]), INTENTS))
    lines.append(format_dist_table("target", dist(all_rows, lambda r: r["labels"]["target"]), TARGETS))
    lines.append(format_dist_table("risk_level", dist(all_rows, lambda r: r["labels"]["risk_level"]), RISK_LEVELS))
    lines.append(format_dist_table("source", dist(all_rows, lambda r: r.get("metadata", {}).get("source", "unknown"))))
    lines.append(format_dist_table("lang", dist(all_rows, lambda r: r.get("metadata", {}).get("lang", "unknown"))))
    # attributes
    exec_c = Counter(str(r["labels"]["attributes"]["executability"]) for r in all_rows)
    expl_c = Counter(str(r["labels"]["attributes"]["explicitness"]) for r in all_rows)
    lines.append(format_dist_table("attributes.executability", exec_c))
    lines.append(format_dist_table("attributes.explicitness", expl_c))
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="整理分类训练数据")
    p.add_argument("--input", default="data/interim/labeled.jsonl")
    p.add_argument("--outdir", default="data/processed")
    p.add_argument("--max-per-content", type=int, default=1500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--drop-inconsistent", action="store_true",
                   help="丢弃 risk_level 与规则严重不一致（>1级）的样本")
    p.add_argument("--no-risk-level", action="store_true",
                   help="SFT 目标/提示词不含 risk_level（模型不学，事后按规则推导）")
    args = p.parse_args()

    input_path = REPO_ROOT / args.input
    outdir = REPO_ROOT / args.outdir

    rows = read_labeled(input_path)
    print(f"读取 {len(rows)} 条")

    kept, reasons = clean(rows, drop_inconsistent=args.drop_inconsistent)
    print(f"清洗后 {len(kept)} 条；丢弃: {dict(reasons)}")

    balanced = balance(kept, args.max_per_content, args.seed)
    print(f"平衡后 {len(balanced)} 条")

    train, dev, test = split(balanced, args.seed)
    print(f"切分: train {len(train)} / dev {len(dev)} / test {len(test)}")

    # gold 结构化标注
    write_jsonl(outdir / "train.jsonl", train)
    write_jsonl(outdir / "dev.jsonl", dev)
    write_jsonl(outdir / "test.jsonl", test)

    # SFT 对话格式
    include_rl = not args.no_risk_level
    if not include_rl:
        print("SFT 目标不含 risk_level（模型只学四维，risk_level 事后按规则推导）")
    write_jsonl(outdir / "sft_train.jsonl", to_sft(train, include_rl))
    write_jsonl(outdir / "sft_dev.jsonl", to_sft(dev, include_rl))
    write_jsonl(outdir / "sft_test.jsonl", to_sft(test, include_rl))

    report = build_report(balanced, train, dev, test, reasons, args)
    (outdir / "distribution_report.md").write_text(report, encoding="utf-8")

    print(f"\n已写出到 {outdir}/")
    print("  train/dev/test.jsonl（gold）、sft_*.jsonl（训练用）、distribution_report.md")


if __name__ == "__main__":
    main()
