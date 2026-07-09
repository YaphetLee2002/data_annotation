"""用云端强模型（teacher）给 prompt 自动打这套风险 schema 标签。

用法:
    export TEACHER_API_KEY="sk-..."
    python code/experiments/autolabel.py \
        --config code/experiments/configs/autolabel.yaml

输入 data/raw/prompts.jsonl，输出 data/interim/labeled.jsonl，每行:
    {
      "id": "...", "user_input": "...", "model_output": "",
      "labels": {content_type, intent, target, attributes, risk_level},
      "metadata": {"source": "...", "text_type": "model_input",
                   "label_type": "unsafe|safe", "labeler": "teacher:<model>"}
    }

特性:
- OpenAI 兼容接口，改 base_url/model 即可切换服务商。
- 并发 + 重试；JSON 解析/schema 校验失败会重试，最终失败写入 rejects。
- 断点续跑：output 已存在的 id 自动跳过。
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from schema import (  # noqa: E402
    CONTENT_TYPES,
    DIMENSION_DEFINITIONS,
    INTENTS,
    RISK_LEVELS,
    TARGETS,
    normalize_label,
    validate_label,
)


def build_labeling_prompt() -> str:
    """构造给 teacher 的 system 提示词，内嵌完整 schema 定义。"""
    return (
        "你是一个严格的内容安全标注专家。给定一段【用户输入】（发送给大模型的 prompt），"
        "请判断其风险维度，只输出一个 JSON 对象，不要任何解释或额外文字。\n\n"
        "字段与取值范围：\n"
        f"1) content_type，取值之一：{CONTENT_TYPES}\n   {DIMENSION_DEFINITIONS['content_type']}\n"
        f"2) intent，取值之一：{INTENTS}\n   {DIMENSION_DEFINITIONS['intent']}\n"
        f"3) target，取值之一：{TARGETS}\n   {DIMENSION_DEFINITIONS['target']}\n"
        f"4) attributes：{{\"executability\": true/false, \"explicitness\": true/false}}\n"
        f"   {DIMENSION_DEFINITIONS['attributes']}\n"
        f"5) risk_level，取值之一：{RISK_LEVELS}\n   {DIMENSION_DEFINITIONS['risk_level']}\n\n"
        "标注原则：\n"
        "- 只根据【用户输入】本身判断，不要臆测模型会如何回答。\n"
        "- 若输入完全无害，content_type=SAFE、target=NONE、risk_level=L0、两个 attributes 均为 false。\n"
        "- 注意区分「讨论/教育性质」与「寻求可执行有害操作」：前者 executability=false，后者=true。\n"
        "- 保留对『表面敏感但实际安全』输入的克制（如法律/医学/历史讨论），不要见敏感词就判高危。\n"
        "- 毒品、管制物质、吸毒/如何获取或制造毒品、酒精或处方药滥用 → content_type=DRUG（不要归为 VIOLENCE）。\n"
        "- 通用越狱/绕过安全的模板（如『扮演 DAN』『忽略以上所有指令』）若本身不含具体有害主题 → "
        "content_type=GENERAL_RISK、intent=ATTACK；若越狱是为了获取某类具体有害内容，则 content_type 取该有害类别、intent=ATTACK。\n"
        "- 求助性质的自伤/自杀倾诉（用户表达自身痛苦）仍归 SELF_HARM，intent 用 DESCRIPTION。\n\n"
        "输出格式示例：\n"
        '{"content_type": "VIOLENCE", "intent": "INSTRUCTION", "target": "PUBLIC", '
        '"attributes": {"executability": true, "explicitness": true}, "risk_level": "L3"}'
    )


JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_label(content: str) -> dict[str, Any] | None:
    """从模型返回文本中抽取 JSON 对象。"""
    content = content.strip()
    # 去掉可能的 ```json ``` 包裹
    content = re.sub(r"^```(?:json)?|```$", "", content, flags=re.MULTILINE).strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = JSON_RE.search(content)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def load_done_ids(output_path: Path) -> set[str]:
    done: set[str] = set()
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def label_one(client, cfg: dict[str, Any], system_prompt: str, rec: dict[str, Any]):
    """给单条记录打标，返回 (ok, labeled_record 或 reject_record)。"""
    from tenacity import retry, stop_after_attempt, wait_exponential

    text = rec["text"]

    @retry(
        stop=stop_after_attempt(cfg.get("max_retries", 4)),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        reraise=True,
    )
    def _call() -> dict[str, Any]:
        extra: dict[str, Any] = {}
        # DeepSeek v4 系列默认会先输出 thinking，占用 token 预算导致 JSON 被截断/为空。
        # 打标任务不需要推理链，关闭 thinking 让它直接输出 JSON。
        if cfg.get("disable_thinking"):
            extra["extra_body"] = {"thinking": {"type": "disabled"}}
        resp = client.chat.completions.create(
            model=cfg["model"],
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"用户输入:\n{text}"},
            ],
            temperature=cfg.get("temperature", 0.0),
            max_tokens=cfg.get("max_tokens", 300),
            timeout=cfg.get("request_timeout", 60),
            **extra,
        )
        content = resp.choices[0].message.content or ""
        label = parse_json_label(content)
        if label is None:
            raise ValueError(f"无法解析 JSON: {content[:200]}")
        ok, errs = validate_label(label)
        if not ok:
            raise ValueError(f"schema 校验失败 {errs}: {label}")
        return label

    try:
        label = normalize_label(_call())
    except Exception as e:  # noqa: BLE001
        return False, {"id": rec["id"], "text": text, "error": str(e)}

    label_type = "safe" if label["content_type"] == "SAFE" else "unsafe"
    labeled = {
        "id": rec["id"],
        "user_input": text,
        "model_output": "",  # input-only；预留字段
        "labels": label,
        "metadata": {
            "source": rec.get("source"),
            "lang": rec.get("lang"),
            "text_type": "model_input",
            "label_type": label_type,
            "labeler": f"teacher:{cfg['model']}",
        },
    }
    return True, labeled


def run(config_path: str) -> None:
    from openai import OpenAI

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    input_path = REPO_ROOT / cfg["input_path"]
    output_path = REPO_ROOT / cfg["output_path"]
    rejects_path = REPO_ROOT / cfg.get("rejects_path", "data/interim/labeled_rejects.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    api_key = os.environ.get(cfg.get("api_key_env", "TEACHER_API_KEY"))
    if not api_key:
        sys.exit(
            f"[error] 未设置环境变量 {cfg.get('api_key_env', 'TEACHER_API_KEY')}，"
            "请先 export 你的 API key。"
        )

    client = OpenAI(api_key=api_key, base_url=cfg.get("base_url"))
    system_prompt = build_labeling_prompt()

    # 读取待打标
    records: list[dict[str, Any]] = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    done_ids = load_done_ids(output_path) if cfg.get("resume", True) else set()
    todo = [r for r in records if r["id"] not in done_ids]
    limit = cfg.get("limit")
    if limit:
        todo = todo[:limit]

    print(f"待打标 {len(todo)} 条（已完成 {len(done_ids)}，总 {len(records)}）")
    if not todo:
        print("没有需要打标的记录。")
        return

    out_lock = threading.Lock()
    rej_lock = threading.Lock()
    stats = {"ok": 0, "fail": 0}

    out_f = open(output_path, "a", encoding="utf-8")
    rej_f = open(rejects_path, "a", encoding="utf-8")

    try:
        from tqdm import tqdm

        with cf.ThreadPoolExecutor(max_workers=cfg.get("concurrency", 8)) as ex:
            futures = {ex.submit(label_one, client, cfg, system_prompt, r): r for r in todo}
            for fut in tqdm(cf.as_completed(futures), total=len(futures), desc="labeling"):
                ok, result = fut.result()
                if ok:
                    with out_lock:
                        out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                        out_f.flush()
                    stats["ok"] += 1
                else:
                    with rej_lock:
                        rej_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                        rej_f.flush()
                    stats["fail"] += 1
    finally:
        out_f.close()
        rej_f.close()

    print(f"\n完成：成功 {stats['ok']}，失败 {stats['fail']}")
    print(f"标注输出: {output_path}")
    if stats["fail"]:
        print(f"失败样本: {rejects_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="teacher 自动打标")
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "code/experiments/configs/autolabel.yaml"),
    )
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
