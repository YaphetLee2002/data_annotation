"""Qwen backbone + 多分类头 的风险分类器（非生成式）。

用同一个 Qwen3-0.6B 作特征提取器（取最后一个有效 token 的隐藏态），
并联 5 个分类头：content_type / intent / target / executability / explicitness。
risk_level 不设头，事后按 schema.expected_risk_level 规则推导。

相比生成式 SFT 的好处：一次前向出结果（快、无自回归）、输出永远合法、
每维输出概率可调阈值（利于安全场景的召回/精确率权衡）。

训练用 LoRA + 梯度检查点，适配 8GB 显存。

用法（训练 + 在 test 上出预测）：
    python code/experiments/train_head_classifier.py \
        --base /root/models/Qwen3-0.6B \
        --train data/processed/train.jsonl \
        --dev data/processed/dev.jsonl \
        --test data/processed/test.jsonl \
        --out outputs/qwen_head_classifier \
        --epochs 3 --batch-size 16 --lr 2e-4

产出：
    <out>/backbone_lora/         LoRA adapter
    <out>/heads.pt               分类头权重 + 元信息
    <out>/pred.jsonl             对 test 的预测（{id, labels}，无 risk_level）

评测（risk_level 按规则推导）：
    python code/experiments/evaluate_classifier.py \
        --gold data/processed/test.jsonl --pred outputs/qwen_head_classifier/pred.jsonl --derive-risk
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from schema import CONTENT_TYPES, INTENTS, TARGETS  # noqa: E402

# 每个分类头的标签空间（risk_level 不在此，事后规则推导）
HEAD_SPACES: dict[str, list[str]] = {
    "content_type": CONTENT_TYPES,
    "intent": INTENTS,
    "target": TARGETS,
    "executability": ["false", "true"],
    "explicitness": ["false", "true"],
}
CAT_HEADS = ["content_type", "intent", "target"]
BOOL_HEADS = ["executability", "explicitness"]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def label_ids(labels: dict[str, Any]) -> dict[str, int]:
    attrs = labels.get("attributes", {}) or {}
    return {
        "content_type": CONTENT_TYPES.index(labels["content_type"]),
        "intent": INTENTS.index(labels["intent"]),
        "target": TARGETS.index(labels["target"]),
        "executability": int(bool(attrs.get("executability"))),
        "explicitness": int(bool(attrs.get("explicitness"))),
    }


class RiskDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tok, max_length: int):
        self.rows = rows
        self.tok = tok
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        r = self.rows[i]
        enc = self.tok(
            r["user_input"], truncation=True, max_length=self.max_length,
            return_tensors=None,
        )
        item = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
        if "labels" in r:
            item["labels"] = label_ids(r["labels"])
        item["id"] = r["id"]
        return item


def make_collate(pad_id: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        maxlen = max(len(b["input_ids"]) for b in batch)
        input_ids, attn = [], []
        for b in batch:
            n = len(b["input_ids"])
            pad = maxlen - n
            input_ids.append(b["input_ids"] + [pad_id] * pad)   # 右 padding
            attn.append(b["attention_mask"] + [0] * pad)
        out = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "ids": [b["id"] for b in batch],
        }
        if "labels" in batch[0]:
            out["labels"] = {
                h: torch.tensor([b["labels"][h] for b in batch], dtype=torch.long)
                for h in HEAD_SPACES
            }
        return out
    return collate


class MultiHeadClassifier(nn.Module):
    def __init__(self, backbone, hidden_size: int):
        super().__init__()
        self.backbone = backbone
        self.heads = nn.ModuleDict(
            {h: nn.Linear(hidden_size, len(space)) for h, space in HEAD_SPACES.items()}
        )

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state                       # [B, T, H]
        last_idx = attention_mask.sum(dim=1) - 1             # 最后一个有效 token（右 padding）
        pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last_idx]
        return {h: head(pooled.float()) for h, head in self.heads.items()}


def evaluate_dev(model, loader, device) -> dict[str, float]:
    model.eval()
    correct = {h: 0 for h in HEAD_SPACES}
    total = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            logits = model(input_ids, attn)
            bs = input_ids.size(0)
            total += bs
            for h in HEAD_SPACES:
                pred = logits[h].argmax(dim=1).cpu()
                correct[h] += (pred == batch["labels"][h]).sum().item()
    return {h: correct[h] / total for h in HEAD_SPACES}


def predict(model, loader, device) -> list[dict[str, Any]]:
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            logits = model(input_ids, attn)
            choice = {h: logits[h].argmax(dim=1).cpu().tolist() for h in HEAD_SPACES}
            for i, _id in enumerate(batch["ids"]):
                lbl = {
                    "content_type": CONTENT_TYPES[choice["content_type"][i]],
                    "intent": INTENTS[choice["intent"][i]],
                    "target": TARGETS[choice["target"][i]],
                    "attributes": {
                        "executability": bool(choice["executability"][i]),
                        "explicitness": bool(choice["explicitness"][i]),
                    },
                }
                preds.append({"id": _id, "labels": lbl})
    return preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--train", default="data/processed/train.jsonl")
    ap.add_argument("--dev", default="data/processed/dev.jsonl")
    ap.add_argument("--test", default="data/processed/test.jsonl")
    ap.add_argument("--out", default="outputs/qwen_head_classifier")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--no-lora", action="store_true", help="不用 LoRA，直接训 backbone（更吃显存）")
    args = ap.parse_args()

    if torch.cuda.is_available():
        device, amp_dtype = "cuda", torch.bfloat16
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device, amp_dtype = "mps", torch.float16
    else:
        device, amp_dtype = "cpu", torch.float32
    print(f"设备: {device}")

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    backbone = AutoModel.from_pretrained(args.base, dtype=amp_dtype, trust_remote_code=True)
    backbone.gradient_checkpointing_enable()

    if not args.no_lora:
        from peft import LoraConfig, get_peft_model

        lora = LoraConfig(
            r=args.lora_rank, lora_alpha=args.lora_rank * 2, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            task_type="FEATURE_EXTRACTION",
        )
        backbone = get_peft_model(backbone, lora)
        backbone.enable_input_require_grads()  # 配合梯度检查点
        backbone.print_trainable_parameters()

    hidden = backbone.config.hidden_size if hasattr(backbone, "config") else \
        backbone.base_model.config.hidden_size
    model = MultiHeadClassifier(backbone, hidden).to(device)

    collate = make_collate(tok.pad_token_id)
    train_rows = read_jsonl(REPO_ROOT / args.train)
    dev_rows = read_jsonl(REPO_ROOT / args.dev)
    test_rows = read_jsonl(REPO_ROOT / args.test)
    train_loader = DataLoader(RiskDataset(train_rows, tok, args.max_length),
                              batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    dev_loader = DataLoader(RiskDataset(dev_rows, tok, args.max_length),
                            batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(RiskDataset(test_rows, tok, args.max_length),
                             batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )
    ce = nn.CrossEntropyLoss()
    total_steps = len(train_loader) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=total_steps)
    use_amp = device == "cuda"

    step = 0
    for epoch in range(args.epochs):
        model.train()
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(input_ids, attn)
                loss = sum(ce(logits[h], batch["labels"][h].to(device)) for h in HEAD_SPACES)
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            optim.step()
            sched.step()
            step += 1
            if step % 20 == 0:
                print(f"epoch {epoch} step {step}/{total_steps} loss {loss.item():.4f}", end="\r")
        acc = evaluate_dev(model, dev_loader, device)
        print(f"\n[epoch {epoch}] dev acc: " +
              " ".join(f"{h}={acc[h]:.3f}" for h in HEAD_SPACES))

    out_dir = REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_lora:
        model.backbone.save_pretrained(str(out_dir / "backbone_lora"))
    torch.save(
        {"heads": model.heads.state_dict(), "head_spaces": HEAD_SPACES,
         "base": args.base, "no_lora": args.no_lora},
        out_dir / "heads.pt",
    )

    preds = predict(model, test_loader, device)
    with open(out_dir / "pred.jsonl", "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"\n已保存: {out_dir}/backbone_lora, heads.pt, pred.jsonl")
    print("评测: python code/experiments/evaluate_classifier.py "
          f"--gold {args.test} --pred {args.out}/pred.jsonl --derive-risk")


if __name__ == "__main__":
    main()
