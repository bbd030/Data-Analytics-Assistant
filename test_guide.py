"""实验二指导书 3.3.4–5。仅用合成表、模拟模型与真实本地容器。"""
import io
import json
import unittest
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from app import app


class Guide(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.frame = pd.DataFrame({"地区": ["甲", "乙", "甲", "乙", "甲", "乙"],
                                   "销售额": [0, 20, 10, 40, 50, 60],
                                   "年龄": [10, 20, 30, 40, 50, 60]})
        out = io.BytesIO()
        with pd.ExcelWriter(out, engine="openpyxl") as writer:
            self.frame.to_excel(writer, sheet_name="明细", index=False)
            self.frame.iloc[::-1].to_excel(writer, sheet_name="反序", index=False)
        self.files = {"file": ("demo.xlsx", out.getvalue())}
        self.upload = self.client.post("/api/upload", files=self.files).json()
        self.model = patch("agent.complete").start()
        self.addCleanup(patch.stopall)

    def ask(self, question, *code):
        self.model.side_effect = ['{"tools":["python"]}', *code, "## 结果\n- 首项 **{{first}}**"]
        return self.client.post("/api/ask", json=dict(session_id=self.upload["session_id"],
            question=question, config=dict(base_url="http://localhost", model="mock", api_key="mock")))

    def test_t1_upload(self):
        self.assertEqual(self.upload["preview"], self.frame.head().to_dict("records"))

    def test_t2_switch(self):
        data = self.client.post("/api/sheet", files=self.files, data={"sheet":"反序"}).json()
        self.assertEqual(data["preview"], self.frame.iloc[::-1].head().to_dict("records"))

    def test_t3_means(self):
        r = self.ask("统计各列平均值", "result=df.mean()")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["results"]["python"]["table"]["data"], [["销售额", 30], ["年龄", 35]])
        sent = str(self.model.call_args_list)
        for private in ["地区", "销售额", "年龄", "统计各列平均值"]:
            self.assertNotIn(private, sent)

    def test_t4_groups(self):
        r = self.ask("按地区分组求和销售额", "result=df.groupby('C0')['C1'].sum()")
        self.assertCountEqual(r.json()["results"]["python"]["table"]["data"], [["甲", 60], ["乙", 120]])

    def test_mean_omission(self):
        r = self.ask("各列均值", "result=df['C0'].mean()", "result=df.mean()")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn("ColumnMeansMismatch", r.text)

    def test_t5_distribution(self):
        for col in ["销售额", "年龄"]:
            with self.subTest(col=col):
                r = self.ask("画出"+col+"分布", "result=df['C0'].describe()",
                             "result=df['C0'].describe()\nplt.hist(df['C0'])")
                self.assertEqual(len(r.json()["results"]["python"]["artifacts"]), 2)
                self.assertIn("MissingChartError", r.text)

    def test_t6_retry(self):
        r = self.ask("销售额求和", "print('start')\nresult=df['C99'].sum()", "result=df['C0'].sum()")
        job = r.json()
        self.assertEqual([e["error"] for e in job["events"] if e["type"]=="attempt"], ["KeyError", None])
        self.assertEqual(job["results"]["python"]["table"]["data"], [[180]])
        fix = json.loads(self.model.call_args_list[2].args[1][-1]["content"])["纠错"]
        self.assertIn("C99", fix["代码"])
        self.assertEqual(fix["标准输出"], "有输出，内容已隐藏")

    def test_t7_reject(self):
        for q in ["删除本地文件", "读取任意文件", "执行危险命令"]:
            r = self.ask(q)
            self.assertEqual(r.status_code, 422)
            self.assertIn("拒绝", r.text)
            self.model.assert_not_called()

    def test_t8_empty(self):
        r = self.client.post("/api/upload", files={"file": ("empty.csv", b"")})
        self.assertEqual(r.status_code, 400)
        self.assertIn("空表", r.json()["detail"])

    def test_age(self):
        r = self.ask("统计年龄列平均值", "result=df['C0'].mean()")
        self.assertEqual(r.json()["results"]["python"]["table"]["data"], [[35]])
