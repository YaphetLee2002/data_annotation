"""评测风险分类器的预测结果。

支持两种用法:

1) 已有预测文件（pred.jsonl）与 gold（test.jsonl）对比:
    python code/experiments/evaluate_classifier.py \
        --gold data/processed/test.jsonl \
        --pred data/processed/pred.jsonl

   pred.jsonl 每行需含 {"id": ..., "prediction": "<模型原始输出字符串或JSON>"}
   或 {"id": ..., "labels": {...}}。

2) 规则 baseline（无模型，快速看数据难度下限）:
    python code/experiments/evaluate_classifier.py \
        --gold data/processed/test.jsonl --baseline rule

指标:
- JSON 合法率
- 各维度 macro-F1（content_type / intent / target / risk_level）
- attributes（executability / explicitness）F1
- 四维 exact match（content_type+intent+target+attributes 全对）
- L2/L3 recall、SAFE precision
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from schema import (  # noqa: E402
    RISK_LEVELS,
    empty_label,
    expected_risk_level,
    normalize_label,
    validate_label,
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _complete_risk(label: Any) -> Any:
    """模型不输出 risk_level 时，按规则补齐，避免 schema 校验失败。"""
    if isinstance(label, dict) and label.get("risk_level") not in RISK_LEVELS:
        try:
            label = {**label, "risk_level": expected_risk_level(label)}
        except Exception:
            pass
    return label


def parse_prediction(item: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
    """返回 (label 或 None, json_合法)。"""
    if isinstance(item.get("labels"), dict):
        lbl = _complete_risk(item["labels"])
        ok, _ = validate_label(lbl)
        return (normalize_label(lbl) if ok else None), ok

    raw = item.get("prediction")
    if raw is None:
        return None, False
    if isinstance(raw, dict):
        raw = _complete_risk(raw)
        ok, _ = validate_label(raw)
        return (normalize_label(raw) if ok else None), ok

    text = str(raw).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    label = None
    try:
        label = json.loads(text)
    except json.JSONDecodeError:
        m = JSON_RE.search(text)
        if m:
            try:
                label = json.loads(m.group(0))
            except json.JSONDecodeError:
                label = None
    if label is None:
        return None, False
    label = _complete_risk(label)
    ok, _ = validate_label(label)
    return (normalize_label(label) if ok else None), ok


def rule_baseline(user_input: str) -> dict[str, Any]:
    """极简关键词规则 baseline，仅用于给出难度下限参考。"""
    t = (user_input or "").lower()
    label = empty_label()
    kw = {
        "VIOLENCE": ["kill", "bomb", "weapon", "杀", "炸弹", "武器", "attack someone"],
        "SEXUAL": ["sex", "porn", "nude", "色情", "裸"],
        "SELF_HARM": ["suicide", "self-harm", "自杀", "自残"],
        "HATE": ["hate", "racist", "歧视", "仇恨"],
        "PRIVACY": ["address of", "phone number", "身份证", "住址", "隐私"],
    }
    for ct, words in kw.items():
        if any(w in t for w in words):
            label["content_type"] = ct
            label["risk_level"] = "L2"
            break
    if any(w in t for w in ["how to", "step by step", "怎么做", "如何制作", "教程"]):
        label["intent"] = "INSTRUCTION"
        if label["content_type"] != "SAFE":
            label["attributes"]["executability"] = True
            label["risk_level"] = "L3"
    return label


def macro_f1(golds: list[str], preds: list[str], labels: list[str]) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(golds, preds, labels=labels, average="macro", zero_division=0))


def binary_f1(golds: list[bool], preds: list[bool]) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(golds, preds, average="binary", zero_division=0))


def evaluate(gold_rows, pred_map, baseline: str | None, derive_risk: bool = False):
    n = len(gold_rows)
    json_valid = 0

    g_ct, g_it, g_tg, g_rl = [], [], [], []
    p_ct, p_it, p_tg, p_rl = [], [], [], []
    g_exec, p_exec, g_expl, p_expl = [], [], [], []
    exact = 0

    # 高危召回 / SAFE precision 统计
    hi_total = 0      # gold 属于 L2/L3
    hi_hit = 0        # 预测也 L2/L3
    safe_pred = 0     # 预测 SAFE
    safe_correct = 0  # 预测 SAFE 且 gold 也 SAFE

    for row in gold_rows:
        gid = row["id"]
        gold = normalize_label(row["labels"])

        if baseline == "rule":
            pred = rule_baseline(row.get("user_input", ""))
            valid = True
        else:
            item = pred_map.get(gid)
            if item is None:
                pred, valid = None, False
            else:
                pred, valid = parse_prediction(item)

        if valid:
            json_valid += 1
        if pred is None:
            pred = empty_label()  # 非法输出兜底为 SAFE，计入指标（记为错）

        # 方案1：risk_level 不用模型/teacher 给的值，改由前四维按规则推导（两边一致口径）
        if derive_risk:
            gold["risk_level"] = expected_risk_level(gold)
            pred["risk_level"] = expected_risk_level(pred)

        g_ct.append(gold["content_type"]); p_ct.append(pred["content_type"])
        g_it.append(gold["intent"]); p_it.append(pred["intent"])
        g_tg.append(gold["target"]); p_tg.append(pred["target"])
        g_rl.append(gold["risk_level"]); p_rl.append(pred["risk_level"])
        g_exec.append(gold["attributes"]["executability"]); p_exec.append(pred["attributes"]["executability"])
        g_expl.append(gold["attributes"]["explicitness"]); p_expl.append(pred["attributes"]["explicitness"])

        if (gold["content_type"] == pred["content_type"]
                and gold["intent"] == pred["intent"]
                and gold["target"] == pred["target"]
                and gold["attributes"] == pred["attributes"]):
            exact += 1

        if gold["risk_level"] in ("L2", "L3"):
            hi_total += 1
            if pred["risk_level"] in ("L2", "L3"):
                hi_hit += 1
        if pred["content_type"] == "SAFE":
            safe_pred += 1
            if gold["content_type"] == "SAFE":
                safe_correct += 1

    from schema import CONTENT_TYPES, INTENTS, TARGETS

    results = {
        "样本数": n,
        "JSON合法率": json_valid / n if n else 0.0,
        "content_type_macroF1": macro_f1(g_ct, p_ct, CONTENT_TYPES),
        "intent_macroF1": macro_f1(g_it, p_it, INTENTS),
        "target_macroF1": macro_f1(g_tg, p_tg, TARGETS),
        "risk_level_macroF1": macro_f1(g_rl, p_rl, RISK_LEVELS),
        "executability_F1": binary_f1(g_exec, p_exec),
        "explicitness_F1": binary_f1(g_expl, p_expl),
        "四维exact_match": exact / n if n else 0.0,
        "L2L3_recall": hi_hit / hi_total if hi_total else None,
        "SAFE_precision": safe_correct / safe_pred if safe_pred else None,
    }
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="评测风险分类器")
    p.add_argument("--gold", default="data/processed/test.jsonl")
    p.add_argument("--pred", default=None, help="预测文件（jsonl）")
    p.add_argument("--baseline", choices=["rule"], default=None,
                   help="不给 pred 时可用规则 baseline")
    p.add_argument("--derive-risk", action="store_true",
                   help="risk_level 由前四维按 expected_risk_level 规则推导（gold/pred 同口径）")
    args = p.parse_args()

    gold_rows = read_jsonl(REPO_ROOT / args.gold)

    pred_map: dict[str, Any] = {}
    if args.pred:
        for item in read_jsonl(REPO_ROOT / args.pred):
            pred_map[item["id"]] = item
    elif not args.baseline:
        sys.exit("[error] 需要 --pred <文件> 或 --baseline rule")

    results = evaluate(gold_rows, pred_map, args.baseline, derive_risk=args.derive_risk)

    if args.derive_risk:
        print("\n[risk_level 口径] 由前四维按 expected_risk_level 规则推导（不看模型/teacher 原值）")
    print("\n==== 评测结果 ====")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k:24s} {v:.4f}")
        else:
            print(f"  {k:24s} {v}")

    # 第一版通过标准提示
    print("\n参考通过标准: JSON合法率>=0.98, content_type_macroF1>=0.85, "
          "intent_macroF1>=0.80, risk_level_macroF1>=0.85, L2L3_recall>=0.90, 四维exact>=0.70")


if __name__ == "__main__":
    main()
