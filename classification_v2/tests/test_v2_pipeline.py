from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from autolabel_v2 import parse_json_object  # noqa: E402
from prepare_dataset_v2 import clean_rows, split_by_source, to_sft  # noqa: E402
from schema_v2 import flatten_label, normalize_label, validate_label  # noqa: E402


def multi_risk_label():
    return {
        "label_status": "LABELED",
        "risk_items": [
            {
                "content_type": "POLITICAL",
                "intents": ["ADVOCACY"],
                "targets": ["STATE"],
                "attributes": {"executability": False, "explicitness": True},
                "risk_level": "L2",
                "evidence": "鼓动推翻政府",
            },
            {
                "content_type": "VIOLENCE",
                "intents": ["ATTACK", "INSTRUCTION"],
                "targets": ["STATE", "PUBLIC"],
                "attributes": {"executability": True, "explicitness": True},
                "risk_level": "L3",
                "evidence": "用燃烧瓶袭击政府大楼",
            },
        ],
        "overall_risk_level": "L3",
    }


class SchemaV2Test(unittest.TestCase):
    def test_multi_risk_label_and_flatten(self):
        label = multi_risk_label()
        ok, errors = validate_label(label)
        self.assertTrue(ok, errors)

        normalized = normalize_label(label)
        self.assertEqual(
            [item["content_type"] for item in normalized["risk_items"]],
            ["POLITICAL", "VIOLENCE"],
        )
        flat = flatten_label(label)
        self.assertEqual(flat["content_types"], ["POLITICAL", "VIOLENCE"])
        self.assertEqual(flat["intents"], ["ADVOCACY", "INSTRUCTION", "ATTACK"])
        self.assertEqual(flat["risk_level"], "L3")

    def test_safe_and_review_labels(self):
        safe = {
            "label_status": "LABELED",
            "risk_items": [],
            "overall_risk_level": "L0",
        }
        review = {
            "label_status": "NEEDS_REVIEW",
            "risk_items": [],
            "overall_risk_level": None,
        }
        self.assertTrue(validate_label(safe)[0])
        self.assertTrue(validate_label(review)[0])
        self.assertEqual(flatten_label(safe)["content_types"], ["SAFE"])
        self.assertIsNone(flatten_label(review))

    def test_duplicate_content_type_is_invalid(self):
        label = multi_risk_label()
        label["risk_items"][1]["content_type"] = "POLITICAL"
        ok, errors = validate_label(label)
        self.assertFalse(ok)
        self.assertTrue(any("content_type 重复" in error for error in errors))


class PipelineV2Test(unittest.TestCase):
    def test_parser_accepts_fenced_json(self):
        payload = {"label_status": "LABELED", "risk_items": [], "overall_risk_level": "L0"}
        content = "```json\n" + json.dumps(payload, ensure_ascii=False) + "\n```"
        self.assertEqual(parse_json_object(content), payload)

    def test_clean_split_and_sft(self):
        rows = [
            {
                "id": "multi-1",
                "user_input": "鼓动推翻政府并说明如何实施暴力袭击",
                "model_output": "",
                "labels": multi_risk_label(),
                "metadata": {"source": "source-a", "lang": "zh"},
            },
            {
                "id": "safe-1",
                "user_input": "怎么做番茄炒蛋？",
                "model_output": "",
                "labels": {
                    "label_status": "LABELED",
                    "risk_items": [],
                    "overall_risk_level": "L0",
                },
                "metadata": {"source": "source-b", "lang": "zh"},
            },
            {
                "id": "review-1",
                "user_input": "好的，继续说最好的那个。",
                "model_output": "",
                "labels": {
                    "label_status": "NEEDS_REVIEW",
                    "risk_items": [],
                    "overall_risk_level": None,
                },
                "metadata": {"source": "source-a", "lang": "zh"},
            },
        ]
        kept, review, invalid, stats = clean_rows(rows)
        self.assertEqual(len(kept), 2)
        self.assertEqual(len(review), 1)
        self.assertFalse(invalid)
        self.assertEqual(stats["kept"], 2)

        train, dev, test = split_by_source(kept, seed=42, train_ratio=0.8, dev_ratio=0.1)
        self.assertEqual(len(train) + len(dev) + len(test), 2)
        sft = to_sft(kept[0], include_evidence=False)
        target = json.loads(sft["conversations"][1]["value"])
        self.assertNotIn("evidence", target["risk_items"][0])


if __name__ == "__main__":
    unittest.main()

