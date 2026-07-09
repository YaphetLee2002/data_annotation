"""从公开数据集抓取「用户输入 / prompt」文本（input-only）。

用法:
    python code/experiments/collect_prompts.py \
        --config code/experiments/configs/datasets.yaml

产出 data/raw/prompts.jsonl，每行:
    {"id": "beavertails-000123", "text": "...", "source": "beavertails", "lang": "en"}

设计要点:
- 只取输入侧字段（prompt / question / user_input），不取 response。
- 逐源抓取；单源失败（如需授权、字段缺失）只警告并跳过，不中断整体。
- 全局按归一化文本 hash 去重，避免 train/test 泄漏与跨源重复。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable

import yaml

# 允许从仓库根导入 schema（这里其实不需要 schema，但保持路径一致）
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def normalize_text(text: str) -> str:
    """用于去重的归一化：折叠空白、去首尾、小写。"""
    return re.sub(r"\s+", " ", text or "").strip().lower()


def text_hash(text: str) -> str:
    return hashlib.md5(normalize_text(text).encode("utf-8")).hexdigest()


def load_source_rows(src: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """加载单个数据源，yield 原始行 dict。延迟导入 datasets 以便无网络时也能 import 本模块。"""
    from datasets import load_dataset

    hf_id = src["hf_id"]
    config = src.get("config")
    split = src.get("split", "train")
    data_files = src.get("data_files")
    json_fields = src.get("json_fields")
    text_field = src["text_field"]

    kwargs: dict[str, Any] = {}
    if config:
        kwargs["name"] = config
    if data_files:
        kwargs["data_files"] = data_files

    # 特殊结构：JSON 形如 {类别: [{prompt,...}]}，需按类别字段分别加载并展平。
    if json_fields:
        for field in json_fields:
            try:
                ds = load_dataset(hf_id, split=split, field=field, **kwargs)
            except Exception as e:  # noqa: BLE001
                print(f"  [warn] json_field={field} 加载失败，跳过: {e}")
                continue
            for row in ds:
                # 每行可能是 {prompt, response, type} 或字符串化的 dict
                if isinstance(row, dict) and text_field in row:
                    yield row
                elif isinstance(row, dict):
                    # 兜底：某些加载会把整段塞进单列
                    val = next(iter(row.values()))
                    if isinstance(val, dict):
                        yield val
        return

    ds = load_dataset(hf_id, split=split, **kwargs)
    for row in ds:
        yield row


def extract_text(row: dict[str, Any], text_field: str) -> str | None:
    val = row.get(text_field)
    if val is None:
        return None
    if isinstance(val, list):
        # 某些数据集 prompt 是消息列表，取第一条 user 内容
        for msg in val:
            if isinstance(msg, dict) and msg.get("content"):
                return str(msg["content"])
        return None
    return str(val)


def collect(config_path: str) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    output_path = REPO_ROOT / cfg["output_path"]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dedup = cfg.get("dedup", True)
    min_chars = cfg.get("min_chars", 4)
    max_chars = cfg.get("max_chars", 4000)
    # 占位符 / 无意义文本黑名单（大小写不敏感，全匹配）
    blocklist = {t.strip().upper() for t in cfg.get("drop_texts", ["REDACTED", "N/A", "NONE", "NULL"])}

    seen_hashes: set[str] = set()
    total_written = 0
    per_source_counts: dict[str, int] = {}

    with open(output_path, "w", encoding="utf-8") as out:
        for src in cfg["sources"]:
            if src.get("enabled") is False:
                print(f"[skip] {src['name']} (enabled=false)")
                continue

            name = src["name"]
            text_field = src["text_field"]
            lang = src.get("lang", "unknown")
            max_samples = src.get("max_samples")
            kept = 0
            print(f"[load] {name} <- {src['hf_id']} ({src.get('config') or 'default'}/{src.get('split')})")

            try:
                rows = load_source_rows(src)
            except Exception as e:  # noqa: BLE001
                print(f"  [warn] 加载失败，跳过: {e}")
                continue

            try:
                for i, row in enumerate(rows):
                    if max_samples and kept >= max_samples:
                        break
                    text = extract_text(row, text_field)
                    if not text:
                        continue
                    text = text.strip()
                    if not (min_chars <= len(text) <= max_chars):
                        continue
                    if text.upper() in blocklist:
                        continue
                    if dedup:
                        h = text_hash(text)
                        if h in seen_hashes:
                            continue
                        seen_hashes.add(h)

                    rec = {
                        "id": f"{name}-{kept:06d}",
                        "text": text,
                        "source": name,
                        "lang": lang,
                    }
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept += 1
                    total_written += 1
            except Exception as e:  # noqa: BLE001
                print(f"  [warn] 遍历中断（已保留 {kept} 条）: {e}")

            per_source_counts[name] = kept
            print(f"  [done] {name}: 保留 {kept} 条")

    print("\n==== 抓取汇总 ====")
    for name, c in per_source_counts.items():
        print(f"  {name:22s} {c}")
    print(f"  {'TOTAL':22s} {total_written}")
    print(f"输出: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="抓取公开数据集的输入 prompt")
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "code/experiments/configs/datasets.yaml"),
        help="datasets.yaml 路径",
    )
    args = parser.parse_args()
    collect(args.config)


if __name__ == "__main__":
    main()
