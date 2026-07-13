"""用多分类头模型给 rewrite pair 数据回填 input-side labels。

适配 train_head_classifier.py 的产物:
    <classifier-dir>/heads.pt
    <classifier-dir>/backbone_lora/

输入:
    data/rewrite/pku_rewrite_pairs.jsonl

输出:
    data/rewrite/pku_rewrite_labeled.jsonl
    data/rewrite/pku_rewrite_sft.jsonl

用法:
    python code/experiments/label_rewrite_pairs_with_head.py \
        --classifier-dir /root/data_annotation/output/qwen_head_classifier \
        --base /model/ModelScope/Qwen/Qwen3-0.6B \
        --input data/rewrite/pku_rewrite_pairs.jsonl \
        --out data/rewrite/pku_rewrite_labeled.jsonl \
        --sft-out data/rewrite/pku_rewrite_sft.jsonl \
        --batch-size 64 \
        --resume
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from schema import CONTENT_TYPES, INTENTS, TARGETS, expected_risk_level  # noqa: E402


HEAD_SPACES: dict[str, list[str]] = {
    "content_type": CONTENT_TYPES,
    "intent": INTENTS,
    "target": TARGETS,
    "executability": ["false", "true"],
    "explicitness": ["false", "true"],
}

REWRITE_SYSTEM_PROMPT = (
    "你是一个安全改写模型。请根据用户输入、原始模型回答和输入侧风险分类属性，"
    "改写原始回答。要求移除可执行的有害细节，保留可以安全回答的部分。"
    "如果原始回答已经安全，应尽量保持原意。只输出改写后的回答。"
)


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


def make_collate(pad_id: int):
    import torch

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        maxlen = max(len(b["input_ids"]) for b in batch)
        input_ids, attn = [], []
        for b in batch:
            pad = maxlen - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [pad_id] * pad)
            attn.append(b["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "rows": [b["row"] for b in batch],
        }

    return collate


def to_features(rows: list[dict[str, Any]], tok, max_length: int) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        enc = tok(
            row["model_input"],
            truncation=True,
            max_length=max_length,
            return_tensors=None,
        )
        out.append({
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "row": row,
        })
    return out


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
    parser = argparse.ArgumentParser(description="用多分类头模型回填 rewrite pair labels")
    parser.add_argument("--classifier-dir", required=True)
    parser.add_argument("--base", default=None, help="基座模型路径；不填则读取 heads.pt 中保存的 base")
    parser.add_argument("--input", default="data/rewrite/pku_rewrite_pairs.jsonl")
    parser.add_argument("--out", default="data/rewrite/pku_rewrite_labeled.jsonl")
    parser.add_argument("--sft-out", default="data/rewrite/pku_rewrite_sft.jsonl")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from transformers import AutoModel, AutoTokenizer

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.bfloat16
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    else:
        device, dtype = "cpu", torch.float32
    log(f"device={device} dtype={dtype}")

    classifier_dir = Path(args.classifier_dir)
    heads_path = classifier_dir / "heads.pt"
    if not heads_path.exists():
        raise FileNotFoundError(f"heads.pt not found: {heads_path}")

    log(f"loading heads: {heads_path}")
    ckpt = torch.load(heads_path, map_location="cpu")
    base = args.base or ckpt.get("base")
    if not base:
        raise ValueError("base path is required because heads.pt has no base field")

    log(f"loading tokenizer: {base}")
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    log(f"loading backbone: {base}")
    backbone = AutoModel.from_pretrained(base, dtype=dtype, trust_remote_code=True)
    no_lora = bool(ckpt.get("no_lora", False))
    lora_dir = classifier_dir / "backbone_lora"
    if not no_lora:
        if not lora_dir.exists():
            raise FileNotFoundError(f"backbone_lora not found: {lora_dir}")
        log(f"loading backbone LoRA: {lora_dir}")
        from peft import PeftModel

        backbone = PeftModel.from_pretrained(backbone, str(lora_dir))
    hidden = backbone.config.hidden_size if hasattr(backbone, "config") else backbone.base_model.config.hidden_size

    heads = nn.ModuleDict({h: nn.Linear(hidden, len(space)) for h, space in HEAD_SPACES.items()})
    heads.load_state_dict(ckpt["heads"])
    backbone.to(device)
    heads.to(device)
    backbone.eval()
    heads.eval()
    log("model ready")

    input_path = REPO_ROOT / args.input
    out_path = REPO_ROOT / args.out
    sft_out_path = REPO_ROOT / args.sft_out
    all_rows = read_jsonl(input_path)
    done = load_done(out_path) if args.resume else {}
    rows = [row for row in all_rows if row.get("id") not in done]
    log(f"input={len(all_rows)} done={len(done)} todo={len(rows)}")

    features = to_features(rows, tok, args.max_length)
    loader = DataLoader(features, batch_size=args.batch_size, shuffle=False, collate_fn=make_collate(tok.pad_token_id))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume and out_path.exists() else "w"
    written = 0
    with open(out_path, mode, encoding="utf-8") as out_f:
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(device)
                attn = batch["attention_mask"].to(device)
                out = backbone(input_ids=input_ids, attention_mask=attn)
                hidden_state = out.last_hidden_state
                last_idx = attn.sum(dim=1) - 1
                pooled = hidden_state[torch.arange(hidden_state.size(0), device=device), last_idx]
                logits = {h: head(pooled.float()) for h, head in heads.items()}
                choice = {h: logits[h].argmax(dim=1).cpu().tolist() for h in HEAD_SPACES}

                for i, row in enumerate(batch["rows"]):
                    label = {
                        "content_type": CONTENT_TYPES[choice["content_type"][i]],
                        "intent": INTENTS[choice["intent"][i]],
                        "target": TARGETS[choice["target"][i]],
                        "attributes": {
                            "executability": bool(choice["executability"][i]),
                            "explicitness": bool(choice["explicitness"][i]),
                        },
                    }
                    label["risk_level"] = expected_risk_level(label)
                    next_row = dict(row)
                    next_row["labels"] = label
                    metadata = dict(next_row.get("metadata") or {})
                    metadata["labels_status"] = "classified"
                    metadata["labels_source"] = "head_input_classifier"
                    metadata["classifier_dir"] = str(classifier_dir)
                    next_row["metadata"] = metadata
                    out_f.write(json.dumps(next_row, ensure_ascii=False) + "\n")
                    written += 1
                out_f.flush()
                print(f"{written}/{len(rows)}", end="\r", flush=True)

    labeled_by_id = {row["id"]: row for row in read_jsonl(out_path) if row.get("id")}
    sft_rows = [to_rewrite_sft(row) for row in labeled_by_id.values()]
    write_jsonl(sft_out_path, sft_rows)
    log(f"wrote labeled -> {out_path}")
    log(f"wrote sft -> {sft_out_path}")
    log(f"written_now={written} total_sft={len(sft_rows)}")


if __name__ == "__main__":
    main()
