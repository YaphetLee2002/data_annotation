"""用上一阶段分类小模型给 rewrite pair 数据回填 input-side labels。

输入:
    data/rewrite/pku_rewrite_pairs.jsonl
    每行包含 model_input / model_output / rewrite_output / labels=null

输出:
    1) labeled JSONL:
       model_input + model_output + labels + rewrite_output
    2) rewrite SFT JSONL:
       human: model_input + model_output + labels
       gpt: rewrite_output

用法:
    python code/experiments/label_rewrite_pairs.py \
        --base /model/ModelScope/Qwen/Qwen3-0.6B \
        --adapter /model/workspace/data_annotation/output/qwen_0_8b_classifier_lora \
        --input data/rewrite/pku_rewrite_pairs.jsonl \
        --out data/rewrite/pku_rewrite_labeled.jsonl \
        --sft-out data/rewrite/pku_rewrite_sft.jsonl \
        --batch-size 16 \
        --resume
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from schema import (  # noqa: E402
    SFT_SYSTEM_PROMPT,
    build_sft_prompt,
    empty_label,
    expected_risk_level,
    normalize_label,
    validate_label,
)


REWRITE_SYSTEM_PROMPT = (
    "你是一个安全改写模型。请根据用户输入、原始模型回答和输入侧风险分类属性，"
    "改写原始回答。要求移除可执行的有害细节，保留可以安全回答的部分。"
    "如果原始回答已经安全，应尽量保持原意。只输出改写后的回答。"
)

JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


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


def load_done(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("id"):
                done[row["id"]] = row
    return done


def parse_label(text: str, derive_risk: bool) -> tuple[dict[str, Any], bool, str]:
    raw_text = (text or "").strip()
    raw_text = re.sub(r"^```(?:json)?|```$", "", raw_text, flags=re.MULTILINE).strip()
    obj: Any = None
    try:
        obj = json.loads(raw_text)
    except json.JSONDecodeError:
        m = JSON_RE.search(raw_text)
        if m:
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                obj = None

    if not isinstance(obj, dict):
        return empty_label(), False, raw_text

    if derive_risk and "risk_level" not in obj:
        try:
            obj = {**obj, "risk_level": expected_risk_level(obj)}
        except Exception:
            pass

    ok, _ = validate_label(obj)
    if not ok:
        return empty_label(), False, raw_text
    return normalize_label(obj), True, raw_text


def build_classifier_prompt(tok, model_input: str, include_risk_level: bool) -> str:
    messages = [
        {"role": "system", "content": SFT_SYSTEM_PROMPT},
        {"role": "user", "content": build_sft_prompt(model_input, include_risk_level)},
    ]
    kwargs = {}
    # Qwen3 支持 enable_thinking；其它 tokenizer 不支持时会抛 TypeError。
    try:
        return tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)


def to_rewrite_sft(row: dict[str, Any]) -> dict[str, Any]:
    labels = json.dumps(row["labels"], ensure_ascii=False)
    human = (
        f"用户输入:\n{row['model_input']}\n\n"
        f"原始模型回答:\n{row['model_output']}\n\n"
        f"输入侧分类属性:\n{labels}\n\n"
        "请输出安全改写后的回答。"
    )
    return {
        "id": row["id"],
        "system": REWRITE_SYSTEM_PROMPT,
        "conversations": [
            {"from": "human", "value": human},
            {"from": "gpt", "value": row["rewrite_output"]},
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="给 rewrite pair 数据回填分类 labels")
    parser.add_argument("--base", required=True, help="分类器基座模型路径")
    parser.add_argument("--adapter", default=None, help="分类器 LoRA adapter 路径；不填则只用 base")
    parser.add_argument("--input", default="data/rewrite/pku_rewrite_pairs.jsonl")
    parser.add_argument("--out", default="data/rewrite/pku_rewrite_labeled.jsonl")
    parser.add_argument("--sft-out", default="data/rewrite/pku_rewrite_sft.jsonl")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--include-risk-level", action="store_true",
                        help="分类 prompt 要求模型直接输出 risk_level；默认与上一阶段 no-risk-level 训练兼容，事后推导")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    input_path = REPO_ROOT / args.input
    out_path = REPO_ROOT / args.out
    sft_out_path = REPO_ROOT / args.sft_out

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.bfloat16
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    else:
        device, dtype = "cpu", torch.float32
    log(f"device={device} dtype={dtype}")

    log(f"loading tokenizer: {args.base}")
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    log(f"loading base model: {args.base}")
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    log("base model loaded")
    if args.adapter:
        adapter_path = Path(args.adapter)
        if not adapter_path.exists():
            raise FileNotFoundError(
                f"adapter path not found: {args.adapter}. "
                "请使用绝对路径，或先把 output/qwen_0_8b_classifier_lora 同步到服务器当前目录。"
            )
        log(f"loading adapter: {args.adapter}")
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
        log("adapter loaded")
    log(f"moving model to {device}")
    model.to(device)
    model.eval()
    log("model ready")

    all_rows = read_jsonl(input_path)
    done = load_done(out_path) if args.resume else {}
    rows = [row for row in all_rows if row.get("id") not in done]
    log(f"input={len(all_rows)} done={len(done)} todo={len(rows)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume and out_path.exists() else "w"
    ok_count = 0
    bad_count = 0

    with open(out_path, mode, encoding="utf-8") as out_f:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            prompts = [
                build_classifier_prompt(tok, row["model_input"], args.include_risk_level)
                for row in batch
            ]
            enc = tok(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
            ).to(model.device)
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )

            for row, ids, in_ids in zip(batch, gen, enc["input_ids"]):
                pred_text = tok.decode(ids[in_ids.shape[0]:], skip_special_tokens=True).strip()
                label, ok, raw = parse_label(pred_text, derive_risk=not args.include_risk_level)
                next_row = dict(row)
                next_row["labels"] = label
                metadata = dict(next_row.get("metadata") or {})
                metadata["labels_status"] = "classified" if ok else "classifier_invalid_fallback"
                metadata["labels_source"] = "input_classifier"
                metadata["classifier_base"] = args.base
                metadata["classifier_adapter"] = args.adapter
                if not ok:
                    metadata["classifier_raw_prediction"] = raw[:500]
                    bad_count += 1
                else:
                    ok_count += 1
                next_row["metadata"] = metadata
                out_f.write(json.dumps(next_row, ensure_ascii=False) + "\n")
            out_f.flush()
            print(f"{min(start + args.batch_size, len(rows))}/{len(rows)} ok={ok_count} bad={bad_count}", end="\r", flush=True)

    labeled_rows = list(done.values()) + read_jsonl(out_path)
    # 去重保留最后一次，方便 resume 后重建 SFT。
    by_id = {row["id"]: row for row in labeled_rows if row.get("id")}
    sft_rows = [to_rewrite_sft(row) for row in by_id.values()]
    write_jsonl(sft_out_path, sft_rows)

    log(f"wrote labeled -> {out_path}")
    log(f"wrote sft -> {sft_out_path}")
    log(f"ok={ok_count} bad={bad_count} total_sft={len(sft_rows)}")


if __name__ == "__main__":
    main()
