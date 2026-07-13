"""使用 OpenAI 兼容 teacher API 生成 V2 多风险标签。"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import yaml

from prompt_v2 import PROMPT_VERSION, build_labeling_prompt
from schema_v2 import SCHEMA_VERSION, normalize_label, validate_label


REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
INPUT_TEXT_FIELDS = ("text", "user_input", "model_input", "prompt")


def resolve_repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def first_text(record: dict[str, Any]) -> str:
    for field in INPUT_TEXT_FIELDS:
        value = record.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def parse_json_object(content: str) -> Optional[dict[str, Any]]:
    """解析完整 JSON；若模型带前后缀，则从第一个对象开始做 raw_decode。"""
    cleaned = CODE_FENCE_RE.sub("", (content or "").strip()).strip()
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(cleaned[start:])
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def read_input_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} 不是合法 JSONL: {exc}") from exc
            record_id = str(raw.get("id") or "").strip()
            text = first_text(raw)
            if not record_id or not text:
                raise ValueError(f"{path}:{line_number} 缺少 id 或输入文本")
            metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
            records.append(
                {
                    "id": record_id,
                    "text": text,
                    "source": raw.get("source") or metadata.get("source"),
                    "lang": raw.get("lang") or metadata.get("lang"),
                }
            )
    return records


def load_done_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record_id = json.loads(line).get("id")
            except json.JSONDecodeError:
                print(f"[warn] 跳过已有输出中的坏行: {path}:{line_number}", file=sys.stderr)
                continue
            if record_id:
                done.add(str(record_id))
    return done


def call_teacher(
    client: Any,
    cfg: dict[str, Any],
    system_prompt: str,
    text: str,
    feedback: str,
) -> tuple[dict[str, Any], str]:
    user_payload = json.dumps({"user_input": text}, ensure_ascii=False)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_payload},
    ]
    if feedback:
        messages.append(
            {
                "role": "user",
                "content": (
                    "上一次输出未通过格式或语义校验。请重新标注同一个 user_input，"
                    f"严格只输出完整 JSON。校验错误：{feedback[:800]}"
                ),
            }
        )

    kwargs: dict[str, Any] = {
        "model": cfg["model"],
        "messages": messages,
        "temperature": cfg.get("temperature", 0.0),
        "max_tokens": cfg.get("max_tokens", 1800),
        "timeout": cfg.get("request_timeout", 120),
    }
    if cfg.get("disable_thinking"):
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    if cfg.get("json_mode"):
        kwargs["response_format"] = {"type": "json_object"}

    response = client.chat.completions.create(**kwargs)
    content = response.choices[0].message.content or ""
    parsed = parse_json_object(content)
    if parsed is None:
        raise ValueError(f"无法解析 JSON: {content[:500]}")
    ok, errors = validate_label(parsed)
    if not ok:
        raise ValueError("; ".join(errors))
    return normalize_label(parsed), content


def label_one(
    client: Any,
    cfg: dict[str, Any],
    system_prompt: str,
    record: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    attempts = max(1, int(cfg.get("max_retries", 4)))
    feedback = ""
    last_raw = ""
    last_error = ""

    for attempt in range(1, attempts + 1):
        try:
            label, last_raw = call_teacher(
                client, cfg, system_prompt, record["text"], feedback
            )
            output = {
                "id": record["id"],
                "user_input": record["text"],
                "model_output": "",
                "labels": label,
                "metadata": {
                    "source": record.get("source"),
                    "lang": record.get("lang"),
                    "text_type": "model_input",
                    "labeler": f"teacher:{cfg['model']}",
                    "schema_version": SCHEMA_VERSION,
                    "prompt_version": PROMPT_VERSION,
                },
            }
            status = "review" if label["label_status"] == "NEEDS_REVIEW" else "labeled"
            return status, output
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            feedback = last_error
            if attempt < attempts:
                wait_seconds = min(20.0, 2.0 ** (attempt - 1))
                time.sleep(wait_seconds)

    return "failed", {
        "id": record["id"],
        "text": record["text"],
        "source": record.get("source"),
        "error": last_error,
        "raw_response": last_raw[:2000],
        "labeler": f"teacher:{cfg['model']}",
        "schema_version": SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION,
    }


def run(config_path: str) -> None:
    from openai import OpenAI
    from tqdm import tqdm

    config_file = resolve_repo_path(config_path)
    with open(config_file, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}

    cfg = dict(cfg)
    cfg["base_url"] = os.environ.get(cfg.get("base_url_env", "TEACHER_BASE_URL")) or cfg.get("base_url")
    cfg["model"] = os.environ.get(cfg.get("model_env", "TEACHER_MODEL")) or cfg.get("model")
    if not cfg.get("model"):
        raise ValueError("配置中缺少 model")

    api_key_env = cfg.get("api_key_env", "TEACHER_API_KEY")
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"未设置环境变量 {api_key_env}")

    input_path = resolve_repo_path(cfg["input_path"])
    output_path = resolve_repo_path(cfg["output_path"])
    rejects_path = resolve_repo_path(cfg["rejects_path"])
    review_path = resolve_repo_path(cfg["review_path"])
    for path in (output_path, rejects_path, review_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    records = read_input_records(input_path)
    resume = bool(cfg.get("resume", True))
    done_ids = load_done_ids(output_path) if resume else set()
    todo = [record for record in records if record["id"] not in done_ids]
    limit = cfg.get("limit")
    if limit is not None:
        todo = todo[: int(limit)]

    print(
        f"input={len(records)} done={len(done_ids)} todo={len(todo)} "
        f"model={cfg['model']} prompt={PROMPT_VERSION}"
    )
    if not todo:
        print("没有需要标注的记录。")
        return

    client = OpenAI(api_key=api_key, base_url=cfg.get("base_url"))
    system_prompt = build_labeling_prompt()
    mode = "a" if resume else "w"
    lock = threading.Lock()
    stats = {"labeled": 0, "review": 0, "failed": 0}

    with (
        open(output_path, mode, encoding="utf-8") as output_handle,
        open(review_path, mode, encoding="utf-8") as review_handle,
        open(rejects_path, mode, encoding="utf-8") as rejects_handle,
    ):
        workers = max(1, int(cfg.get("concurrency", 16)))
        with futures.ThreadPoolExecutor(max_workers=workers) as executor:
            jobs = {
                executor.submit(label_one, client, cfg, system_prompt, record): record
                for record in todo
            }
            for job in tqdm(futures.as_completed(jobs), total=len(jobs), desc="labeling-v2"):
                status, result = job.result()
                line = json.dumps(result, ensure_ascii=False) + "\n"
                with lock:
                    if status in {"labeled", "review"}:
                        output_handle.write(line)
                        output_handle.flush()
                        if status == "review":
                            review_handle.write(line)
                            review_handle.flush()
                    else:
                        rejects_handle.write(line)
                        rejects_handle.flush()
                    stats[status] += 1

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"labels:  {output_path}")
    print(f"review:  {review_path}")
    print(f"rejects: {rejects_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="V2 多风险 teacher 自动标注")
    parser.add_argument(
        "--config",
        default="classification_v2/configs/auto_multi_label_sample.yaml",
    )
    parser.add_argument(
        "--print-prompt",
        action="store_true",
        help="只打印 Prompt V2，不发起 API 请求",
    )
    args = parser.parse_args()
    if args.print_prompt:
        print(build_labeling_prompt())
        return
    run(args.config)


if __name__ == "__main__":
    main()

