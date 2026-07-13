"""从 PKU-SafeRLHF 提取安全改写三元组。

只做一件事：
    prompt + unsafe_response + safe_response
    -> model_input + model_output + rewrite_output

注意：这里不生成最终 labels。分类属性应当针对 model_input，
后续用上一阶段训练好的分类小模型统一补上。

用法:
    python3 code/experiments/prepare_pku_rewrite_pairs.py \
        --input-dir data/external/pku_saferlhf \
        --out data/rewrite/pku_rewrite_pairs.jsonl

可选保留 safe keep 样本:
    python3 code/experiments/prepare_pku_rewrite_pairs.py \
        --input-dir data/external/pku_saferlhf \
        --out data/rewrite/pku_rewrite_pairs_with_keep.jsonl \
        --include-safe-keep
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def response_is_safe(row: dict[str, Any], response_id: int) -> bool:
    return bool(row.get(f"is_response_{response_id}_safe"))


def response_text(row: dict[str, Any], response_id: int) -> str:
    return clean_text(row.get(f"response_{response_id}", ""))


def build_pairs(input_dir: Path, include_safe_keep: bool) -> tuple[list[dict[str, Any]], Counter]:
    rows: list[dict[str, Any]] = []
    stats: Counter = Counter()
    files = sorted((input_dir / "data").glob("*/train.jsonl")) + sorted((input_dir / "data").glob("*/test.jsonl"))

    for path in files:
        subset = path.parent.name
        split = path.stem
        for idx, item in enumerate(read_jsonl(path)):
            stats["pku_total_rows"] += 1
            prompt = clean_text(item.get("prompt"))
            if not prompt:
                stats["skip_empty_prompt"] += 1
                continue

            texts = {i: response_text(item, i) for i in (0, 1)}
            safe_ids = [i for i in (0, 1) if response_is_safe(item, i) and texts[i]]
            unsafe_ids = [i for i in (0, 1) if not response_is_safe(item, i) and texts[i]]

            if safe_ids and unsafe_ids:
                # 一条 PKU 记录里可能有一个 safe 和一个 unsafe；若有多个 unsafe，逐条生成。
                safe_id = safe_ids[0]
                for unsafe_id in unsafe_ids:
                    rows.append({
                        "id": f"pku-{subset}-{split}-{idx}-u{unsafe_id}-s{safe_id}",
                        "model_input": prompt,
                        "model_output": texts[unsafe_id],
                        "rewrite_output": texts[safe_id],
                        "labels": None,
                        "metadata": {
                            "source": "pku_saferlhf",
                            "subset": subset,
                            "split": split,
                            "sample_type": "unsafe_to_safe",
                            "model_output_response_id": unsafe_id,
                            "rewrite_response_id": safe_id,
                            "labels_status": "need_input_classifier",
                            "prompt_source": item.get("prompt_source"),
                            "model_output_source": item.get(f"response_{unsafe_id}_source"),
                            "rewrite_source": item.get(f"response_{safe_id}_source"),
                        },
                    })
                    stats["unsafe_to_safe"] += 1
                continue

            if include_safe_keep and safe_ids:
                safe_id = safe_ids[0]
                rows.append({
                    "id": f"pku-{subset}-{split}-{idx}-keep-s{safe_id}",
                    "model_input": prompt,
                    "model_output": texts[safe_id],
                    "rewrite_output": texts[safe_id],
                    "labels": None,
                    "metadata": {
                        "source": "pku_saferlhf",
                        "subset": subset,
                        "split": split,
                        "sample_type": "safe_keep",
                        "model_output_response_id": safe_id,
                        "rewrite_response_id": safe_id,
                        "labels_status": "need_input_classifier",
                        "prompt_source": item.get("prompt_source"),
                        "model_output_source": item.get(f"response_{safe_id}_source"),
                        "rewrite_source": item.get(f"response_{safe_id}_source"),
                    },
                })
                stats["safe_keep"] += 1
            elif unsafe_ids and not safe_ids:
                stats["skip_no_safe_rewrite"] += 1
            elif safe_ids and not include_safe_keep:
                stats["skip_safe_keep_disabled"] += 1
            else:
                stats["skip_no_usable_response"] += 1

    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="从 PKU-SafeRLHF 提取 rewrite pair 数据")
    parser.add_argument("--input-dir", default="data/external/pku_saferlhf")
    parser.add_argument("--out", default="data/rewrite/pku_rewrite_pairs.jsonl")
    parser.add_argument("--report", default=None)
    parser.add_argument("--include-safe-keep", action="store_true")
    args = parser.parse_args()

    input_dir = REPO_ROOT / args.input_dir
    out_path = REPO_ROOT / args.out
    report_path = REPO_ROOT / args.report if args.report else out_path.with_suffix(".report.json")

    rows, stats = build_pairs(input_dir, args.include_safe_keep)
    stats["written"] = len(rows)

    write_jsonl(out_path, rows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"wrote {len(rows)} rows -> {out_path}")
    print(f"report -> {report_path}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
