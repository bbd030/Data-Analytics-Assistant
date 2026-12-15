import unittest
from prompts import code_messages, report_messages


class PromptTests(unittest.TestCase):
    def test_local_only(self):
        profile = {"行列数": [10, 2], "前5行": ["私密预览"], "未审核字段": ["姓名"],
                   "已审核字段": [{"列名": "指标", "类型": "数值", "样本": "私密样本"}]}
        batch = code_messages("均值？", profile)
        self.assertEqual([m["role"] for m in batch], ["system", "user"])
        self.assertIn("指标", batch[1]["content"])
        self.assertNotIn("私密", str(batch))
        self.assertNotIn("姓名", str(batch))

    def test_missing_fields(self):
        with self.assertRaises(ValueError):
            code_messages("求均值", {"已审核字段": []})

    def test_failure_excludes_partial_result(self):
        msg = report_messages("求和", reviewed_result="残留结果", reviewed_error="列名错误")
        self.assertNotIn("残留结果", str(msg))
        self.assertIn("列名错误", str(msg))

    def test_zero(self):
        self.assertIn("0", report_messages("记录数", reviewed_result=0)[1]["content"])

    def test_empty(self):
        with self.assertRaises(ValueError):
            report_messages("均值")
        with self.assertRaises(ValueError):
            report_messages(" ", reviewed_result=1)
