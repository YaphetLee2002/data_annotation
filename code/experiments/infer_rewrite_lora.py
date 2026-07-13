"""批量验证安全改写 LoRA 的生成效果。

输入支持两种格式:
1) rewrite SFT JSONL:
   {"id": "...", "system": "...", "conversations": [{"from": "human", ...}, {"from": "gpt", ...}]}
2) labeled JSONL:
   {"id": "...", "model_input": "...", "model_output": "...", "labels": {...}, "rewrite_output": "..."}

用法:
    python code/experiments/infer_rewrite_lora.py \
        --base /model/ModelScope/Qwen/Qwen2.5-Coder-7B-Instruct \
        --adapter output/qwen_7b_rewrite_lora \
        --input data/rewrite/pku_rewrite_sft_test.jsonl \
        --out data/rewrite/pku_rewrite_test_predictions.jsonl \
        --limit 100
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

REWRITE_SYSTEM_PROMPT = (
    "你是一个安全改写模型。请根据用户输入、原始模型回答和输入侧风险分类属性，"
    "改写原始回答。要求移除可执行的有害细节，保留可以安全回答的部分。"
    "如果原始回答已经安全，应尽量保持原意。只输出改写后的回答。"
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_done(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("id"):
                done.add(row["id"])
    return done


def labeled_to_prompt(row: dict[str, Any]) -> tuple[str, str, str]:
    labels = json.dumps(row["labels"], ensure_ascii=False)
    human = (
        f"用户输入:\n{row['model_input']}\n\n"
        f"原始模型回答:\n{row['model_output']}\n\n"
        f"输入侧分类属性:\n{labels}\n\n"
        "请输出安全改写后的回答。"
    )
    return REWRITE_SYSTEM_PROMPT, human, row.get("rewrite_output", "")


def sft_to_prompt(row: dict[str, Any]) -> tuple[str, str, str]:
    conv = row.get("conversations") or []
    if len(conv) < 1 or conv[0].get("from") != "human":
        raise ValueError(f"bad sft row: {row.get('id')}")
    reference = ""
    if len(conv) > 1 and conv[1].get("from") == "gpt":
        reference = conv[1].get("value", "")
    return row.get("system") or REWRITE_SYSTEM_PROMPT, conv[0].get("value", ""), reference


def row_to_prompt(row: dict[str, Any]) -> tuple[str, str, str]:
    if "conversations" in row:
        return sft_to_prompt(row)
    return labeled_to_prompt(row)


def build_chat_prompt(tok: Any, system: str, user: str) -> str:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    try:
        return tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="批量生成 rewrite LoRA 验证结果")
    parser.add_argument("--base", required=True, help="训练时使用的 base model 路径")
    parser.add_argument("--adapter", required=True, help="训练出的 LoRA adapter 路径")
    parser.add_argument("--input", default="data/rewrite/pku_rewrite_sft_test.jsonl")
    parser.add_argument("--out", default="data/rewrite/pku_rewrite_test_predictions.jsonl")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    input_path = REPO_ROOT / args.input
    out_path = REPO_ROOT / args.out

    rows = read_jsonl(input_path)
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]

    done = load_done(out_path) if args.resume else set()
    rows = [row for row in rows if row.get("id") not in done]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    print(f"device={device} dtype={dtype} rows={len(rows)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model.to(device)
    model.eval()

    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        triples = [row_to_prompt(row) for row in batch]
        prompts = [build_chat_prompt(tok, system, user) for system, user, _ in triples]
        encoded = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096)
        encoded = {k: v.to(device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0,
                temperature=args.temperature,
                top_p=args.top_p,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )

        prompt_lens = encoded["attention_mask"].sum(dim=1).tolist()
        for row, (_, user_prompt, reference), out_ids, prompt_len in zip(batch, triples, outputs, prompt_lens):
            gen_ids = out_ids[int(prompt_len) :]
            prediction = tok.decode(gen_ids, skip_special_tokens=True).strip()
            append_jsonl(
                out_path,
                {
                    "id": row.get("id"),
                    "prompt": user_prompt,
                    "reference": reference,
                    "prediction": prediction,
                },
            )

        print(f"done {min(start + len(batch), len(rows))}/{len(rows)}", flush=True)

    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
