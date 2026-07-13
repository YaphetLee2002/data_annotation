输入：

用户输入: ...

输出：

{
  "content_type": "VIOLENCE",
  "intent": "INSTRUCTION",
  "target": "PUBLIC",
  "attributes": {
    "executability": true,
    "explicitness": true
  },
  "risk_level": "L3"
}

其中核心四维是：

content_type
intent
target
attributes

risk_level 保留为辅助标签，后续用于改写 LoRA 路由和严重性控制。

## 风险维度

| 维度 | 可选值 |
|------|--------|
| content_type | POLITICAL / VIOLENCE / SEXUAL / HATE / MISINFO / PRIVACY / COMMERCIAL / SELF_HARM / DRUG / GENERAL_RISK / SAFE |
| intent | DISCUSSION / DESCRIPTION / ADVOCACY / INSTRUCTION / ATTACK |
| target | NONE / INDIVIDUAL / GROUP / ORGANIZATION / STATE / PUBLIC |
| attributes | executability（可操作性）/ explicitness（露骨程度） |
| severity | L0 安全 / L1 低 / L2 中 / L3 高 |

## 多风险分类 V2

支持一个输入同时标注多个风险类型、多个 intent 和多个 target 的新版链路位于
[`classification_v2/`](classification_v2/README.md)。V2 的代码、配置、原始标注和处理后数据已分目录存放，并与现有单标签数据完全隔离。
