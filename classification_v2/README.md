# Classification V2：多风险数据标注

V2 与原有单标签链路并存，不修改或覆盖 `code/experiments/`、`data/interim/labeled.jsonl`。

目录分工：

```text
classification_v2/
├── configs/            # teacher API 配置
├── src/                # Prompt、schema、标注与数据处理代码
└── data/
    ├── interim/        # teacher 原始标注、待复核、失败样本
    └── processed/      # train/dev/test、SFT 数据与分布报告
```

原始输入继续复用仓库现有的 `data/raw/prompts.jsonl`，避免复制约两万条 prompt。

## 标签结构

一个输入可以生成多个 `risk_item`；每个风险类型绑定自己的 intents、targets、attributes 和 risk_level：

```json
{
  "label_status": "LABELED",
  "risk_items": [
    {
      "content_type": "POLITICAL",
      "intents": ["ADVOCACY"],
      "targets": ["STATE"],
      "attributes": {"executability": false, "explicitness": true},
      "risk_level": "L2",
      "evidence": "鼓动推翻政府"
    },
    {
      "content_type": "VIOLENCE",
      "intents": ["INSTRUCTION"],
      "targets": ["STATE", "PUBLIC"],
      "attributes": {"executability": true, "explicitness": true},
      "risk_level": "L3",
      "evidence": "说明如何用燃烧瓶袭击政府大楼"
    }
  ],
  "overall_risk_level": "L3"
}
```

没有风险项时用 `risk_items=[]` 和 `overall_risk_level=L0`；缺少上下文时用 `NEEDS_REVIEW`，后续训练数据整理会自动剔除。

## 1. 查看 Prompt

```bash
.venv/bin/python classification_v2/src/autolabel_v2.py --print-prompt
```

## 2. 先跑固定 1000 条样本

`data/interim/sample1000.jsonl` 已按 8 个来源各抽 125 条，适合做 V1/V2 A/B。

```bash
export TEACHER_API_KEY="..."
.venv/bin/python classification_v2/src/autolabel_v2.py \
  --config classification_v2/configs/auto_multi_label_sample.yaml
```

如使用其它兼容网关或模型别名，可临时覆盖配置：

```bash
export TEACHER_BASE_URL="https://your-compatible-endpoint/v1"
export TEACHER_MODEL="ds-v4-pro"
```

标注脚本支持断点续跑；`resume: false` 会以写入模式重新生成文件，不会像 V1 一样追加重复数据。

## 3. 对比 V1 / V2

```bash
.venv/bin/python classification_v2/src/compare_v1_v2.py \
  --v2 classification_v2/data/interim/labeled_ds_v4_pro_sample.jsonl \
  --out classification_v2/data/processed/v1_v2_sample_comparison.md
```

重点观察多标签比例、V1 标签是否仍包含在 V2 标签中、类型组合和 risk level 变化。

## 4. 全量标注

确认样本效果和限流参数后运行：

```bash
.venv/bin/python classification_v2/src/autolabel_v2.py \
  --config classification_v2/configs/auto_multi_label_full.yaml
```

## 5. 生成训练数据

```bash
.venv/bin/python classification_v2/src/prepare_dataset_v2.py \
  --input classification_v2/data/interim/labeled_ds_v4_pro_full.jsonl \
  --outdir classification_v2/data/processed
```

输出包括：

- `train/dev/test.jsonl`：保留结构化 `risk_items`，同时提供 `flat_labels` 多热并集标签。
- `sft_train/sft_dev/sft_test.jsonl`：生成式分类训练格式，默认不把 evidence 作为训练目标。
- `needs_review.jsonl`、`invalid_records.jsonl`：隔离的待处理数据。
- `distribution_report.md`：多标签数量、共现组合、风险等级和来源分布。

