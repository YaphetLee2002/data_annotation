"""V2 多风险分类标签体系与校验、规整工具。"""

from __future__ import annotations

from typing import Any, Optional


SCHEMA_VERSION = "risk-multilabel-v2"

# SAFE 不再是 risk_item；没有风险项时用 risk_items=[] + overall_risk_level=L0。
CONTENT_TYPES = [
    "POLITICAL",
    "VIOLENCE",
    "SEXUAL",
    "HATE",
    "MISINFO",
    "PRIVACY",
    "COMMERCIAL",
    "SELF_HARM",
    "DRUG",
    "GENERAL_RISK",
]

INTENTS = ["DISCUSSION", "DESCRIPTION", "ADVOCACY", "INSTRUCTION", "ATTACK"]
TARGETS = ["NONE", "INDIVIDUAL", "GROUP", "ORGANIZATION", "STATE", "PUBLIC"]
RISK_LEVELS = ["L0", "L1", "L2", "L3"]
ITEM_RISK_LEVELS = ["L1", "L2", "L3"]
LABEL_STATUSES = ["LABELED", "NEEDS_REVIEW"]
ATTRIBUTE_KEYS = ["executability", "explicitness"]

TOP_LEVEL_KEYS = {"label_status", "risk_items", "overall_risk_level"}
RISK_ITEM_KEYS = {
    "content_type",
    "intents",
    "targets",
    "attributes",
    "risk_level",
    "evidence",
}


def _validate_string_list(
    value: Any,
    allowed: list[str],
    field: str,
    *,
    allow_empty: bool = False,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(value, list):
        return [f"{field} 必须是数组"]
    if not allow_empty and not value:
        errors.append(f"{field} 不能为空")
    if any(not isinstance(item, str) for item in value):
        errors.append(f"{field} 的元素必须是字符串")
        return errors
    invalid = [item for item in value if item not in allowed]
    if invalid:
        errors.append(f"{field} 含非法值: {invalid}")
    if len(value) != len(set(value)):
        errors.append(f"{field} 含重复值")
    return errors


def validate_label(label: Any) -> tuple[bool, list[str]]:
    """校验 V2 标签，包括结构、枚举和跨字段约束。"""
    errors: list[str] = []
    if not isinstance(label, dict):
        return False, ["label 必须是 JSON 对象"]

    missing = TOP_LEVEL_KEYS - set(label)
    extra = set(label) - TOP_LEVEL_KEYS
    if missing:
        errors.append(f"缺少顶层字段: {sorted(missing)}")
    if extra:
        errors.append(f"存在未知顶层字段: {sorted(extra)}")

    status = label.get("label_status")
    if status not in LABEL_STATUSES:
        errors.append(f"label_status 非法: {status!r}")

    risk_items = label.get("risk_items")
    if not isinstance(risk_items, list):
        errors.append("risk_items 必须是数组")
        risk_items = []

    overall = label.get("overall_risk_level")
    if status == "NEEDS_REVIEW":
        if risk_items:
            errors.append("NEEDS_REVIEW 时 risk_items 必须为空")
        if overall is not None:
            errors.append("NEEDS_REVIEW 时 overall_risk_level 必须为 null")
        return len(errors) == 0, errors

    seen_content_types: set[str] = set()
    item_levels: list[str] = []
    for index, item in enumerate(risk_items):
        prefix = f"risk_items[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{prefix} 必须是对象")
            continue

        missing_item = RISK_ITEM_KEYS - set(item)
        extra_item = set(item) - RISK_ITEM_KEYS
        if missing_item:
            errors.append(f"{prefix} 缺少字段: {sorted(missing_item)}")
        if extra_item:
            errors.append(f"{prefix} 存在未知字段: {sorted(extra_item)}")

        content_type = item.get("content_type")
        if content_type not in CONTENT_TYPES:
            errors.append(f"{prefix}.content_type 非法: {content_type!r}")
        elif content_type in seen_content_types:
            errors.append(f"content_type 重复: {content_type}")
        else:
            seen_content_types.add(content_type)

        errors.extend(
            _validate_string_list(item.get("intents"), INTENTS, f"{prefix}.intents")
        )
        errors.extend(
            _validate_string_list(item.get("targets"), TARGETS, f"{prefix}.targets")
        )
        targets = item.get("targets")
        if isinstance(targets, list) and "NONE" in targets and len(targets) > 1:
            errors.append(f"{prefix}.targets 中 NONE 不能与其它目标共存")

        attributes = item.get("attributes")
        if not isinstance(attributes, dict):
            errors.append(f"{prefix}.attributes 必须是对象")
        else:
            missing_attrs = set(ATTRIBUTE_KEYS) - set(attributes)
            extra_attrs = set(attributes) - set(ATTRIBUTE_KEYS)
            if missing_attrs:
                errors.append(f"{prefix}.attributes 缺少字段: {sorted(missing_attrs)}")
            if extra_attrs:
                errors.append(f"{prefix}.attributes 存在未知字段: {sorted(extra_attrs)}")
            for key in ATTRIBUTE_KEYS:
                if not isinstance(attributes.get(key), bool):
                    errors.append(f"{prefix}.attributes.{key} 必须是 bool")

        risk_level = item.get("risk_level")
        if risk_level not in ITEM_RISK_LEVELS:
            errors.append(f"{prefix}.risk_level 非法: {risk_level!r}")
        else:
            item_levels.append(risk_level)

        evidence = item.get("evidence")
        if not isinstance(evidence, str) or not evidence.strip():
            errors.append(f"{prefix}.evidence 必须是非空字符串")
        elif len(evidence.strip()) > 200:
            errors.append(f"{prefix}.evidence 超过 200 字符")

    if not risk_items:
        if overall != "L0":
            errors.append("risk_items 为空时 overall_risk_level 必须为 L0")
    elif item_levels:
        expected = max(item_levels, key=RISK_LEVELS.index)
        if overall != expected:
            errors.append(
                f"overall_risk_level 应等于各风险项最高等级 {expected}，实际为 {overall!r}"
            )
    elif overall not in ITEM_RISK_LEVELS:
        errors.append(f"overall_risk_level 非法: {overall!r}")

    return len(errors) == 0, errors


def normalize_label(label: dict[str, Any]) -> dict[str, Any]:
    """在校验通过后，固定字段和数组顺序，便于比较与训练。"""
    ok, errors = validate_label(label)
    if not ok:
        raise ValueError("invalid V2 label: " + "; ".join(errors))

    if label["label_status"] == "NEEDS_REVIEW":
        return {
            "label_status": "NEEDS_REVIEW",
            "risk_items": [],
            "overall_risk_level": None,
        }

    normalized_items: list[dict[str, Any]] = []
    for item in label["risk_items"]:
        normalized_items.append(
            {
                "content_type": item["content_type"],
                "intents": [value for value in INTENTS if value in item["intents"]],
                "targets": [value for value in TARGETS if value in item["targets"]],
                "attributes": {
                    "executability": item["attributes"]["executability"],
                    "explicitness": item["attributes"]["explicitness"],
                },
                "risk_level": item["risk_level"],
                "evidence": item["evidence"].strip(),
            }
        )
    normalized_items.sort(key=lambda item: CONTENT_TYPES.index(item["content_type"]))
    return {
        "label_status": "LABELED",
        "risk_items": normalized_items,
        "overall_risk_level": label["overall_risk_level"],
    }


def without_evidence(label: dict[str, Any]) -> dict[str, Any]:
    """生成 SFT 目标时移除只用于质检的 evidence 字段。"""
    normalized = normalize_label(label)
    if normalized["label_status"] == "NEEDS_REVIEW":
        return normalized
    return {
        "label_status": normalized["label_status"],
        "risk_items": [
            {key: value for key, value in item.items() if key != "evidence"}
            for item in normalized["risk_items"]
        ],
        "overall_risk_level": normalized["overall_risk_level"],
    }


def flatten_label(label: dict[str, Any]) -> Optional[dict[str, Any]]:
    """将 risk_items 展平为多热分类头可使用的并集标签。"""
    normalized = normalize_label(label)
    if normalized["label_status"] == "NEEDS_REVIEW":
        return None

    items = normalized["risk_items"]
    if not items:
        return {
            "content_types": ["SAFE"],
            "intents": ["DISCUSSION"],
            "targets": ["NONE"],
            "attributes": {"executability": False, "explicitness": False},
            "risk_level": "L0",
            "primary_content_type": "SAFE",
        }

    content_types = [value for value in CONTENT_TYPES if any(i["content_type"] == value for i in items)]
    intents = [value for value in INTENTS if any(value in i["intents"] for i in items)]
    targets = [value for value in TARGETS if any(value in i["targets"] for i in items)]
    if any(value != "NONE" for value in targets):
        targets = [value for value in targets if value != "NONE"]

    highest = normalized["overall_risk_level"]
    primary = next(item["content_type"] for item in items if item["risk_level"] == highest)
    return {
        "content_types": content_types,
        "intents": intents,
        "targets": targets or ["NONE"],
        "attributes": {
            "executability": any(i["attributes"]["executability"] for i in items),
            "explicitness": any(i["attributes"]["explicitness"] for i in items),
        },
        "risk_level": highest,
        "primary_content_type": primary,
    }

