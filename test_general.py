import json
import unittest
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from app import app
from agent import sessions


class General(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.frame = pd.DataFrame({"秘密门店": ["北店", "北店", "南店"], "内部金额": [1234, 2891, 7777]})
        self.sid = sessions.replace(None, self.frame)
        self.request = dict(session_id=self.sid, question="按秘密门店分组求和内部金额，筛选大于1233",
                            config=dict(base_url="http://localhost", model="mock", api_key="private-key"))
        self.mock = patch("agent.complete").start()
        self.addCleanup(patch.stopall)
        self.route = '{"tools":["python"]}'
        self.bad = "print(df)\nresult=df['C9'].mean()"

    def ask(self, *replies, **args):
        self.mock.side_effect = [self.route, *replies]
        return self.client.post("/api/ask", json={**self.request, **args})

    def test_recovery_privacy_resume_replace(self):
        stream = "general-stream-001"
        response = self.ask(self.bad, "result=df[df['C1']>V0].groupby('C0')['C1'].sum()\nprint(result)",
                            "### 分组\n- 首组 **{{first}}**", stream_id=stream)
        job = json.loads(response.text.split("data: ")[-1])
        self.assertEqual(job["status"], "done", job)
        self.assertIn("4125", job["answer"])
        self.assertEqual(job["results"]["python"]["table"]["data"], [["北店", 4125], ["南店", 7777]])
        self.assertEqual([e["error"] for e in job["events"] if e["type"]=="attempt"], ["KeyError", None])
        sent = str([call.args[1] for call in self.mock.call_args_list])
        for word in ["秘密门店", "内部金额", "北店", "1233", "1234", "4125", "7777", "private-key"]:
            self.assertNotIn(word, sent)
        self.assertIn("KeyError", sent)
        ticket = dict(session_id=self.sid, job_id=stream)
        self.assertIn("4125", self.client.post("/api/ask", json=ticket).text)
        self.assertEqual(self.mock.call_count, 4)
        sessions.replace(self.sid, self.frame)
        self.assertEqual(self.client.post("/api/ask", json=ticket).status_code, 404)

    def test_limit(self):
        result = self.ask(*([self.bad]*4)).json()["detail"]
        self.assertEqual(len([e for e in result["events"] if e["type"]=="retry"]), 3)
        self.assertEqual(self.mock.call_count, 5)

    def test_refusal(self):
        self.assertEqual(self.ask("import os").status_code, 422)
        self.assertEqual(self.mock.call_count, 2)

    def test_unknown_field(self):
        self.assertEqual(self.ask(question="计算不存在字段的均值").status_code, 422)
        self.assertEqual(self.mock.call_count, 1)

    def test_text_filter(self):
        response = self.ask("result=df[df['C0']==V0]['C1'].mean()", "均值 **{{first}}**",
                            question="筛选秘密门店等于“北店”的内部金额平均值")
        self.assertIn("2062.5", response.json()["answer"])
        self.assertNotIn("北店", str(self.mock.call_args_list))

    def test_quoted_column_and_fenced_source(self):
        response = self.ask("```python\nresult=df['C0'].sum()\n```", "**{{first}}**",
                            question="“内部金额”求和")
        self.assertIn("11902", response.json()["answer"])
    def test_task_keywords_inside_private_names_and_values(self):
        from agent import task_summary
        from general import projection
        frame = pd.DataFrame({"训练": ["分类报告"], "金额": [123456]})
        question = "筛选训练等于“分类报告”的金额均值"
        summary = task_summary(question, frame)
        _, values, context, _ = projection(question, frame)
        self.assertEqual(values, {"V0": "分类报告"})
        self.assertEqual(summary, "筛选 等于 均值")
        self.assertEqual(context["任务摘要"], "筛选 C0 等于 V0 C1 均值")
        self.assertNotIn("9876", task_summary("随机种子9876，按7:3划分", frame))
