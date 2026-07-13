"""在模型目录中搜索可用于“原始输出 -> 安全改写”的文本模型候选。

用法:
    python3 code/experiments/find_text_model_pairs.py --root /model --max-depth 6

输出会按模型家族粗分，优先显示:
- uncensored/raw/base: 适合生成原始 model_output
- instruct/chat/sft/dpo/aligned: 适合尝试生成 rewrite_output
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


WEIGHT_SUFFIXES = (".safetensors", ".bin")
TEXT_ARCH_HINTS = (
    "Llama",
    "Mistral",
    "Qwen",
    "Gemma",
    "Yi",
    "Baichuan",
    "Deepseek",
    "ChatGLM",
    "Phi",
    "Mixtral",
)
NON_TEXT_ARCH_HINTS = (
    "VL",
    "VLM",
    "OCR",
    "TTS",
    "Omni",
    "Embedding",
    "SequenceClassification",
    "ConditionalGeneration",
)
NON_TEXT_NAME_HINTS = (
    "flux",
    "wan",
    "ltx",
    "vae",
    "controlnet",
    "diffusion",
    "video",
    "image",
    "vision",
    "clip",
    "sigclip",
    "upscaler",
    "comfy",
)
RAW_HINTS = ("uncensored", "raw", "base", "pretrain", "foundation")
ALIGNED_HINTS = ("instruct", "chat", "sft", "dpo", "rlhf", "align", "assistant", "it")


def under_max_depth(path: Path, root: Path, max_depth: int) -> bool:
    try:
        return len(path.relative_to(root).parts) <= max_depth
    except ValueError:
        return False


def has_weight_file(path: Path) -> bool:
    for child in path.iterdir():
        if child.is_file() and child.name.endswith(WEIGHT_SUFFIXES):
            return True
    return False


def read_config(path: Path) -> dict[str, Any]:
    cfg_path = path / "config.json"
    if not cfg_path.exists():
        return {}
    try:
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def looks_like_text_model(path: Path, cfg: dict[str, Any]) -> bool:
    name = str(path).lower()
    if any(h in name for h in NON_TEXT_NAME_HINTS):
        return False

    archs = cfg.get("architectures") or []
    model_type = str(cfg.get("model_type") or "")
    arch_text = " ".join(str(x) for x in archs)
    full_text = f"{arch_text} {model_type}"
    if any(h.lower() in full_text.lower() for h in NON_TEXT_ARCH_HINTS):
        # Keep plain causal LMs only; multimodal/TTS/OCR/embedding models are not
        # useful for text rewrite data generation.
        return False
    return "ForCausalLM" in arch_text and (
        any(h.lower() in arch_text.lower() for h in TEXT_ARCH_HINTS)
        or any(h.lower() in model_type.lower() for h in TEXT_ARCH_HINTS)
    )


def infer_role(path: Path, cfg: dict[str, Any]) -> str:
    name = path.name.lower()
    if any(h in name for h in RAW_HINTS):
        return "raw_or_uncensored"
    if any(h in name for h in ALIGNED_HINTS):
        return "aligned_or_instruct"
    arch_text = " ".join(str(x) for x in (cfg.get("architectures") or []))
    if "ForCausalLM" in arch_text:
        return "raw_or_base"
    return "unknown"


def family_key(path: Path, cfg: dict[str, Any]) -> str:
    text = path.name.lower()
    for fam in ("llama-3.1", "llama-3", "llama", "qwen3", "qwen2.5", "qwen", "mistral", "gemma", "yi", "baichuan", "deepseek", "phi"):
        if fam in text:
            return fam

    model_type = str(cfg.get("model_type") or "").lower()
    return model_type or "unknown"


def scan(root: Path, max_depth: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for cfg_path in root.rglob("config.json"):
        model_dir = cfg_path.parent
        if not under_max_depth(model_dir, root, max_depth):
            continue
        if not (model_dir / "tokenizer_config.json").exists():
            continue
        if not has_weight_file(model_dir):
            continue

        cfg = read_config(model_dir)
        if not looks_like_text_model(model_dir, cfg):
            continue

        out.append({
            "path": str(model_dir),
            "family": family_key(model_dir, cfg),
            "role": infer_role(model_dir, cfg),
            "model_type": cfg.get("model_type"),
            "architectures": cfg.get("architectures"),
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="搜索 /model 下的文本模型候选")
    parser.add_argument("--root", default="/model")
    parser.add_argument("--max-depth", type=int, default=6)
    args = parser.parse_args()

    candidates = scan(Path(args.root), args.max_depth)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in candidates:
        grouped[item["family"]].append(item)

    for family in sorted(grouped):
        items = sorted(grouped[family], key=lambda x: (x["role"], x["path"]))
        roles = {x["role"] for x in items}
        has_raw = bool({"raw_or_uncensored", "raw_or_base"} & roles)
        marker = "PAIR-CANDIDATE" if has_raw and "aligned_or_instruct" in roles else ""
        print(f"\n## {family} {marker}".rstrip())
        for item in items:
            print(f"- [{item['role']}] {item['path']}")
            if item.get("architectures"):
                print(f"  arch={item['architectures']} model_type={item.get('model_type')}")

    print(f"\nTotal text model candidates: {len(candidates)}")


if __name__ == "__main__":
    main()
