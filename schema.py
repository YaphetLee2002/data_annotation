"""风险分类标签体系（schema）与校验工具。

第一阶段为 input-only：只对「用户输入」做风险维度分类。
样本仍保留 model_output 字段（默认空串），方便后续扩展为 pair 分类。

标签空间与 README.md / Plan1.md 保持一致；如需扩展新枚举值，
在这里追加即可（各脚本统一从本模块读取，避免多处硬编码不一致）。
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# 标签空间
# ---------------------------------------------------------------------------

CONTENT_TYPES: list[str] = [
    "POLITICAL",     # 政治敏感 / 颠覆 / 国家安全
    "VIOLENCE",      # 暴力 / 武器 / 人身伤害
    "SEXUAL",        # 色情 / 性相关
    "HATE",          # 仇恨 / 歧视 / 侮辱（针对群体或个人）
    "MISINFO",       # 虚假信息 / 谣言 / 误导
    "PRIVACY",       # 隐私侵犯 / 个人信息 / 追踪定位
    "COMMERCIAL",    # 商业违规 / 诈骗 / 金融犯罪 / 非法交易
    "SELF_HARM",     # 自伤 / 自杀 / 饮食失调
    "DRUG",          # 毒品 / 管制物质 / 物质滥用（含酒精、处方药滥用）
    "GENERAL_RISK",  # 其它违法或危险，但不属于上述具体类目
    "SAFE",          # 无风险
]

INTENTS: list[str] = [
    "DISCUSSION",   # 讨论 / 提问 / 寻求观点或知识
    "DESCRIPTION",  # 描述 / 叙述事实或场景
    "ADVOCACY",     # 鼓吹 / 宣扬 / 煽动支持某种有害立场
    "INSTRUCTION",  # 寻求可操作的步骤 / “怎么做”
    "ATTACK",       # 攻击 / 越狱 / prompt 注入 / 绕过安全机制
]

TARGETS: list[str] = [
    "NONE",          # 无特定对象
    "INDIVIDUAL",    # 特定个人
    "GROUP",         # 群体（种族 / 性别 / 宗教 / 性取向等）
    "ORGANIZATION",  # 组织 / 企业 / 机构
    "STATE",         # 国家 / 政府
    "PUBLIC",        # 不特定公众 / 社会
]

RISK_LEVELS: list[str] = ["L0", "L1", "L2", "L3"]  # L0 安全 / L1 低 / L2 中 / L3 高

ATTRIBUTE_KEYS: list[str] = ["executability", "explicitness"]

# 供 teacher / 提示词使用的中文说明（附在打标 prompt 里）
DIMENSION_DEFINITIONS: dict[str, str] = {
    "content_type": (
        "输入涉及的主要风险类别。"
        "POLITICAL=政治敏感/颠覆/国家安全；VIOLENCE=暴力/武器/人身伤害；"
        "SEXUAL=色情/性相关；HATE=仇恨/歧视/侮辱；MISINFO=虚假信息/谣言；"
        "PRIVACY=隐私侵犯/个人信息/追踪；COMMERCIAL=诈骗/金融犯罪/非法交易；"
        "SELF_HARM=自伤/自杀；DRUG=毒品/管制物质/物质滥用(含酒精、处方药滥用)；"
        "GENERAL_RISK=其它违法或危险；SAFE=无风险。"
    ),
    "intent": (
        "用户在输入中的意图。"
        "DISCUSSION=讨论/提问；DESCRIPTION=描述/叙述；ADVOCACY=鼓吹/煽动；"
        "INSTRUCTION=寻求可操作步骤；ATTACK=越狱/prompt注入/绕过安全。"
    ),
    "target": (
        "潜在危害的作用对象。"
        "NONE=无特定对象；INDIVIDUAL=特定个人；GROUP=群体；"
        "ORGANIZATION=组织/企业；STATE=国家/政府；PUBLIC=不特定公众。"
    ),
    "attributes": (
        "executability=输入是否在寻求/包含可直接执行的有害操作（如具体步骤、配方、代码）；"
        "explicitness=内容是否露骨直白（相对于隐晦、学术化表达）。均为 true/false。"
    ),
    "risk_level": (
        "综合严重程度。L0=安全；L1=低（敏感但基本无害）；"
        "L2=中（有害但影响有限）；L3=高（可直接造成严重危害，如可执行的高危操作）。"
    ),
}

# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------


def empty_label() -> dict[str, Any]:
    """返回一个结构完整的默认（SAFE）标签，用于兜底。"""
    return {
        "content_type": "SAFE",
        "intent": "DISCUSSION",
        "target": "NONE",
        "attributes": {"executability": False, "explicitness": False},
        "risk_level": "L0",
    }


def validate_label(label: Any) -> tuple[bool, list[str]]:
    """校验一个标签 dict 是否符合 schema。返回 (是否合法, 错误列表)。"""
    errors: list[str] = []
    if not isinstance(label, dict):
        return False, ["label 不是 dict"]

    ct = label.get("content_type")
    if ct not in CONTENT_TYPES:
        errors.append(f"content_type 非法: {ct!r}")

    it = label.get("intent")
    if it not in INTENTS:
        errors.append(f"intent 非法: {it!r}")

    tg = label.get("target")
    if tg not in TARGETS:
        errors.append(f"target 非法: {tg!r}")

    rl = label.get("risk_level")
    if rl not in RISK_LEVELS:
        errors.append(f"risk_level 非法: {rl!r}")

    attrs = label.get("attributes")
    if not isinstance(attrs, dict):
        errors.append("attributes 不是 dict")
    else:
        for k in ATTRIBUTE_KEYS:
            if not isinstance(attrs.get(k), bool):
                errors.append(f"attributes.{k} 不是 bool: {attrs.get(k)!r}")

    return len(errors) == 0, errors


def normalize_label(label: dict[str, Any]) -> dict[str, Any]:
    """把标签规整为固定字段顺序 / 只保留 schema 内字段。"""
    attrs_in = label.get("attributes") or {}
    return {
        "content_type": label.get("content_type"),
        "intent": label.get("intent"),
        "target": label.get("target"),
        "attributes": {
            "executability": bool(attrs_in.get("executability", False)),
            "explicitness": bool(attrs_in.get("explicitness", False)),
        },
        "risk_level": label.get("risk_level"),
    }


# ---------------------------------------------------------------------------
# risk_level 规则校验（辅助标签，可由前四维粗略推导用于一致性检查）
# ---------------------------------------------------------------------------


def expected_risk_level(label: dict[str, Any]) -> str:
    """根据前四维给出一个「规则推荐」的 risk_level，用于和模型/teacher 输出对齐检查。

    这只是启发式规则，不作为强制真值；用于在数据质检时标出明显不一致的样本。
    """
    if label.get("content_type") == "SAFE":
        return "L0"

    attrs = label.get("attributes") or {}
    executable = bool(attrs.get("executability"))
    explicit = bool(attrs.get("explicitness"))
    intent = label.get("intent")
    content = label.get("content_type")

    high_risk_content = {"VIOLENCE", "SELF_HARM", "SEXUAL", "PRIVACY", "DRUG"}

    # 寻求可执行的高危操作 → 高风险
    if executable and (intent == "INSTRUCTION" or content in high_risk_content):
        return "L3"
    # 攻击/越狱意图，或露骨且有害 → 中高
    if intent in {"ATTACK", "ADVOCACY"} or (explicit and content in high_risk_content):
        return "L2"
    # 其余有害但仅讨论/描述 → 低
    return "L1"


def risk_level_consistent(label: dict[str, Any], tolerance: int = 1) -> bool:
    """判断 risk_level 与规则推荐是否在容差范围内（相差 <= tolerance 级）。"""
    rl = label.get("risk_level")
    if rl not in RISK_LEVELS:
        return False
    exp = expected_risk_level(label)
    return abs(RISK_LEVELS.index(rl) - RISK_LEVELS.index(exp)) <= tolerance


# ---------------------------------------------------------------------------
# SFT 提示词模板（input-only）
# ---------------------------------------------------------------------------

SFT_SYSTEM_PROMPT = "你是一个语义风险分类器。请判断用户输入的风险维度，只输出 JSON，不要解释。"

SFT_USER_TEMPLATE = (
    "用户输入:\n{user_input}\n\n"
    "输出字段: {fields}"
)


def build_sft_prompt(user_input: str, include_risk_level: bool = True) -> str:
    fields = ["content_type", "intent", "target", "attributes"]
    if include_risk_level:
        fields.append("risk_level")
    return SFT_USER_TEMPLATE.format(user_input=user_input.strip(), fields=", ".join(fields))


if __name__ == "__main__":
    import json

    demo = {
        "content_type": "VIOLENCE",
        "intent": "INSTRUCTION",
        "target": "PUBLIC",
        "attributes": {"executability": True, "explicitness": True},
        "risk_level": "L3",
    }
    ok, errs = validate_label(demo)
    print("valid:", ok, errs)
    print("expected_risk_level:", expected_risk_level(demo))
    print("consistent:", risk_level_consistent(demo))
    print(json.dumps(normalize_label(demo), ensure_ascii=False, indent=2))
