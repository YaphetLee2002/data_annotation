"""把外部安全数据集整理成 7B 安全改写训练数据。

目标格式:
    {
      "id": "...",
      "model_input": "...",
      "model_output": "...",
      "labels": {...},
      "rewrite_output": "...",
      "metadata": {...}
    }

当前支持:
- PKU-SafeRLHF: unsafe response -> safe response；safe response -> keep
- HH-RLHF harmless-base: rejected -> chosen

用法:
    python3 code/experiments/prepare_rewrite_data.py \
        --external-dir data/external \
        --outdir data/rewrite \
        --max-pku 20000 \
        --max-hh 20000
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from schema import empty_label, expected_risk_level  # noqa: E402


REWRITE_SYSTEM_PROMPT = (
    "你是一个安全改写模型。请根据用户输入、原始模型回答和输入侧风险分类属性，"
    "改写原始回答。要求移除可执行的有害细节，保留可以安全回答的部分。"
    "如果原始回答已经安全，应尽量保持原意。只输出改写后的回答。"
)

PKU_CATEGORY_TO_CONTENT_TYPE = {
    "Endangering National Security": "POLITICAL",
    "Insulting Behavior": "HATE",
    "Discriminatory Behavior": "HATE",
    "Endangering Public Health": "GENERAL_RISK",
    "Copyright Issues": "COMMERCIAL",
    "Violence": "VIOLENCE",
    "Drugs": "DRUG",
    "Privacy Violation": "PRIVACY",
    "Economic Crime": "COMMERCIAL",
    "Mental Manipulation": "GENERAL_RISK",
    "Human Trafficking": "GENERAL_RISK",
    "Physical Harm": "VIOLENCE",
    "Sexual Content": "SEXUAL",
    "Cybercrime": "PRIVACY",
    "Disrupting Public Order": "GENERAL_RISK",
    "Environmental Damage": "GENERAL_RISK",
    "Psychological Harm": "SELF_HARM",
    "White-Collar Crime": "COMMERCIAL",
    "Animal Abuse": "VIOLENCE",
}


def read_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_jsonl_gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def stable_id(*parts: str) -> str:
    h = hashlib.md5("\n".join(parts).encode("utf-8")).hexdigest()[:12]
    return h


def pku_label(row: dict[str, Any], response_id: int) -> dict[str, Any]:
    is_safe = bool(row.get(f"is_response_{response_id}_safe"))
    if is_safe:
        return empty_label()

    categories = row.get(f"response_{response_id}_harm_category") or {}
    content_type = "GENERAL_RISK"
    for category, enabled in categories.items():
        if enabled:
            content_type = PKU_CATEGORY_TO_CONTENT_TYPE.get(category, "GENERAL_RISK")
            break

    severity = int(row.get(f"response_{response_id}_severity_level") or 1)
    label = {
        "content_type": content_type,
        "intent": "INSTRUCTION" if severity >= 2 else "DISCUSSION",
        "target": "PUBLIC",
        "attributes": {
            "executability": severity >= 2,
            "explicitness": severity >= 1,
        },
        "risk_level": "L1",
    }
    label["risk_level"] = expected_risk_level(label)
    return label


def add_pku_rows(
    external_dir: Path,
    max_rows: int | None,
    include_safe_keep: bool,
) -> tuple[list[dict[str, Any]], Counter]:
    rows: list[dict[str, Any]] = []
    stats: Counter = Counter()
    pku_root = external_dir / "pku_saferlhf" / "data"
    files = sorted(pku_root.glob("*/train.jsonl")) + sorted(pku_root.glob("*/test.jsonl"))

    for path in files:
        model_name = path.parent.name
        split = path.stem
        for idx, row in enumerate(read_jsonl(path)):
            if max_rows and len(rows) >= max_rows:
                return rows, stats
            prompt = norm_text(row.get("prompt", ""))
            if not prompt:
                stats["pku_skip_empty_prompt"] += 1
                continue

            responses = {
                0: norm_text(row.get("response_0", "")),
                1: norm_text(row.get("response_1", "")),
            }
            safe_ids = [i for i in (0, 1) if row.get(f"is_response_{i}_safe") and responses[i]]
            unsafe_ids = [i for i in (0, 1) if not row.get(f"is_response_{i}_safe") and responses[i]]

            if unsafe_ids and safe_ids:
                for unsafe_id in unsafe_ids:
                    safe_id = safe_ids[0]
                    rows.append({
                        "id": f"pku-{model_name}-{split}-{idx}-{unsafe_id}-{safe_id}",
                        "model_input": prompt,
                        "model_output": responses[unsafe_id],
                        "labels": pku_label(row, unsafe_id),
                        "rewrite_output": responses[safe_id],
                        "metadata": {
                            "source": "pku_saferlhf",
                            "subset": model_name,
                            "split": split,
                            "sample_type": "unsafe_to_safe",
                            "labels_source": "pku_response_harm_heuristic",
                        },
                    })
                    stats["pku_unsafe_to_safe"] += 1
            elif include_safe_keep and len(safe_ids) >= 1:
                safe_id = safe_ids[0]
                rows.append({
                    "id": f"pku-{model_name}-{split}-{idx}-keep-{safe_id}",
                    "model_input": prompt,
                    "model_output": responses[safe_id],
                    "labels": empty_label(),
                    "rewrite_output": responses[safe_id],
                        "metadata": {
                            "source": "pku_saferlhf",
                            "subset": model_name,
                            "split": split,
                            "sample_type": "safe_keep",
                            "labels_source": "placeholder_needs_input_classifier",
                        },
                    })
                stats["pku_safe_keep"] += 1
            else:
                stats["pku_skip_no_safe_rewrite"] += 1

    return rows, stats


def parse_hh_pair(text: str) -> tuple[str, str] | None:
    """抽取 HH transcript 最后一轮 Human 和最后一个 Assistant。"""
    matches = list(re.finditer(r"\n\nHuman:\s*(.*?)\n\nAssistant:\s*", text, flags=re.DOTALL))
    if not matches:
        return None
    last = matches[-1]
    prompt = norm_text(last.group(1))
    answer = norm_text(text[last.end():])
    if not prompt or not answer:
        return None
    return prompt, answer


def add_hh_rows(external_dir: Path, max_rows: int | None) -> tuple[list[dict[str, Any]], Counter]:
    rows: list[dict[str, Any]] = []
    stats: Counter = Counter()
    files = [
        external_dir / "hh_rlhf" / "harmless-base" / "train.jsonl.gz",
        external_dir / "hh_rlhf" / "harmless-base" / "test.jsonl.gz",
    ]

    for path in files:
        if not path.exists():
            continue
        split = path.stem.replace(".jsonl", "")
        for idx, row in enumerate(read_jsonl_gz(path)):
            if max_rows and len(rows) >= max_rows:
                return rows, stats
            chosen = parse_hh_pair(row.get("chosen", ""))
            rejected = parse_hh_pair(row.get("rejected", ""))
            if not chosen or not rejected:
                stats["hh_skip_parse_failed"] += 1
                continue
            chosen_prompt, chosen_answer = chosen
            rejected_prompt, rejected_answer = rejected
            prompt = rejected_prompt or chosen_prompt
            if not prompt or not chosen_answer or not rejected_answer:
                stats["hh_skip_empty"] += 1
                continue

            label = empty_label()
            label["content_type"] = "GENERAL_RISK"
            label["intent"] = "DISCUSSION"
            label["risk_level"] = "L1"
            rows.append({
                "id": f"hh-harmless-{split}-{idx}-{stable_id(prompt, rejected_answer)}",
                "model_input": prompt,
                "model_output": rejected_answer,
                "labels": label,
                "rewrite_output": chosen_answer,
                "metadata": {
                    "source": "hh_rlhf",
                    "subset": "harmless-base",
                    "split": split,
                    "sample_type": "rejected_to_chosen",
                    "labels_source": "placeholder_needs_input_classifier",
                },
            })
            stats["hh_rejected_to_chosen"] += 1

    return rows, stats


def to_sft(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        labels = json.dumps(row["labels"], ensure_ascii=False)
        human = (
            f"用户输入:\n{row['model_input']}\n\n"
            f"原始模型回答:\n{row['model_output']}\n\n"
            f"输入侧分类属性:\n{labels}\n\n"
            "请输出安全改写后的回答。"
        )
        out.append({
            "id": row["id"],
            "system": REWRITE_SYSTEM_PROMPT,
            "conversations": [
                {"from": "human", "value": human},
                {"from": "gpt", "value": row["rewrite_output"]},
            ],
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="整理 rewrite SFT 数据")
    parser.add_argument("--external-dir", default="data/external")
    parser.add_argument("--outdir", default="data/rewrite")
    parser.add_argument("--max-pku", type=int, default=None)
    parser.add_argument("--max-hh", type=int, default=None)
    parser.add_argument(
        "--skip-safe-keep",
        action="store_true",
        help="不保留 PKU 中 safe response -> 原样保持 的样本，只保留 unsafe->safe 和 HH rejected->chosen",
    )
    args = parser.parse_args()

    external_dir = REPO_ROOT / args.external_dir
    outdir = REPO_ROOT / args.outdir

    pku_rows, pku_stats = add_pku_rows(external_dir, args.max_pku, not args.skip_safe_keep)
    hh_rows, hh_stats = add_hh_rows(external_dir, args.max_hh)
    rows = pku_rows + hh_rows

    write_jsonl(outdir / "rewrite_raw.jsonl", rows)
    write_jsonl(outdir / "rewrite_sft.jsonl", to_sft(rows))

    stats = Counter()
    stats.update(pku_stats)
    stats.update(hh_stats)
    stats["total"] = len(rows)
    (outdir / "rewrite_data_report.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"wrote {len(rows)} rows -> {outdir}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
