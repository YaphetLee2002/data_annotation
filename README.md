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