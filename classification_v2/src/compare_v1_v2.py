"""按 id 对比 V1 单标签与 V2 多风险标签，输出变化摘要。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from schema_v2 import normalize_label, validate_label


REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def read_by_id(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("id"):
                rows[str(row["id"])] = row
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="比较 V1 与 V2 标注")
    parser.add_argument("--v1", default="data/interim/labeled.jsonl")
    parser.add_argument(
        "--v2",
        default="classification_v2/data/interim/labeled_ds_v4_pro_sample.jsonl",
    )
    parser.add_argument("--out", default=None, help="可选 Markdown 输出路径")
    args = parser.parse_args()

    v1 = read_by_id(resolve_repo_path(args.v1))
    v2 = read_by_id(resolve_repo_path(args.v2))
    common = sorted(set(v1) & set(v2))
    stats: Counter = Counter()
    combos: Counter = Counter()
    risk_changes: Counter = Counter()

    for record_id in common:
        old = v1[record_id].get("labels") or {}
        new = v2[record_id].get("labels")
        ok, _ = validate_label(new)
        if not ok:
            stats["invalid_v2"] += 1
            continue
        new = normalize_label(new)
        if new["label_status"] == "NEEDS_REVIEW":
            stats["needs_review"] += 1
            continue
        new_types = [item["content_type"] for item in new["risk_items"]] or ["SAFE"]
        old_type = old.get("content_type")
        stats["compared"] += 1
        stats["multi_label"] += len(new_types) > 1
        stats["v1_type_retained"] += old_type in new_types
        stats["exact_single_type"] += new_types == [old_type]
        combos[" + ".join(new_types)] += 1
        risk_changes[f"{old.get('risk_level')} -> {new['overall_risk_level']}"] += 1

    lines = [
        "# V1 vs V2 标注对比",
        "",
        f"- V1 rows: {len(v1)}",
        f"- V2 rows: {len(v2)}",
        f"- common ids: {len(common)}",
        f"- stats: `{dict(stats)}`",
        "",
        "## V2 高频类型组合",
        "",
        "| 组合 | 数量 |",
        "|---|---:|",
    ]
    lines.extend(f"| {name} | {count} |" for name, count in combos.most_common(30))
    lines.extend(["", "## risk_level 变化", "", "| 变化 | 数量 |", "|---|---:|"])
    lines.extend(f"| {name} | {count} |" for name, count in risk_changes.most_common())
    report = "\n".join(lines) + "\n"
    if args.out:
        out = resolve_repo_path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
        print(f"report -> {out}")
    else:
        print(report)


if __name__ == "__main__":
    main()

