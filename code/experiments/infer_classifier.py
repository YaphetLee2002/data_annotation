"""对测试集做批量推理，产出 pred.jsonl 供 evaluate_classifier.py 评测。

读取 sft_*.jsonl（含 system + conversations[human]），复用训练时完全一致的
prompt，加载 基座 + LoRA adapter 生成 JSON 预测。

用法:
    python code/experiments/infer_classifier.py \
        --base Qwen/Qwen3-0.6B \
        --adapter outputs/qwen_0_8b_classifier_lora \
        --sft data/processed/sft_test.jsonl \
        --out data/processed/pred.jsonl
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B", help="基座模型")
    ap.add_argument("--adapter", default=None, help="LoRA adapter 目录；不填则用基座裸测")
    ap.add_argument("--sft", default="data/processed/sft_test.jsonl")
    ap.add_argument("--out", default="data/processed/pred.jsonl")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--max-length", type=int, default=512, help="输入截断长度，与训练 cutoff_len 一致")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--resume", action="store_true", help="跳过 out 中已完成的 id")
    args = ap.parse_args()

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.bfloat16
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    else:
        device, dtype = "cpu", torch.float32
    print(f"设备: {device} / {dtype}")

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=dtype, trust_remote_code=True
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.to(device)
    model.eval()

    rows = []
    with open(args.sft, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    # 断点续跑：跳过 out 文件里已完成的 id
    done_ids: set[str] = set()
    if args.resume and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        done_ids.add(json.loads(line)["id"])
                    except Exception:
                        pass
    if done_ids:
        rows = [r for r in rows if r["id"] not in done_ids]
        print(f"续跑：跳过已完成 {len(done_ids)} 条，剩余 {len(rows)} 条")

    def build_prompt(rec: dict) -> str:
        system = rec.get("system", "")
        human = next(c["value"] for c in rec["conversations"] if c["from"] == "human")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": human})
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,  # Qwen3：关闭思考链，直接出 JSON
        )

    out_f = open(args.out, "a" if done_ids else "w", encoding="utf-8")
    n = len(rows)
    for i in range(0, n, args.batch_size):
        batch = rows[i : i + args.batch_size]
        prompts = [build_prompt(r) for r in batch]
        # 截断超长输入，防止 MPS 上拼出巨大张量卡死（与训练 cutoff_len 一致）
        enc = tok(
            prompts, return_tensors="pt", padding=True,
            truncation=True, max_length=args.max_length,
        ).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        for rec, ids, in_ids in zip(batch, gen, enc["input_ids"]):
            text = tok.decode(ids[in_ids.shape[0]:], skip_special_tokens=True).strip()
            out_f.write(json.dumps({"id": rec["id"], "prediction": text}, ensure_ascii=False) + "\n")
        out_f.flush()
        print(f"  {min(i + args.batch_size, n)}/{n}", end="\r")

    out_f.close()
    print(f"\n预测已写出: {args.out}")


if __name__ == "__main__":
    main()
