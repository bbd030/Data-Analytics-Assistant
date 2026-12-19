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

    def test_missing_mean_contract(self):
        raw = "内部金额,备注\n10,甲\n,乙\n40,丙\n".encode()
        upload = self.client.post("/api/upload", files={"file": ("case.csv", raw)}).json()
        self.assertEqual(upload["fields"][0]["missing"], 1)
        response = self.ask("result=df['C0'].mean()\nprint(result)", "均值 {{first}}",
                            session_id=upload["session_id"], question="计算内部金额均值")
        self.assertEqual(response.json()["answer"], "均值 25.0")
        bodies = [json.loads(call.args[1][-1]["content"]) for call in self.mock.call_args_list]
        self.assertEqual(bodies, [
            {"任务摘要": "均值", "已完成": []},
            {"任务摘要": "C0 均值", "字段": {"C0": "数值"}, "参数": {}},
            {"任务摘要": "C0 均值", "结果结构": "单行", "含图": False,
             "占位符": ["{{rows}}", "{{cols}}", "{{first}}"]},
        ])

    def test_limit(self):
        result = self.ask(*([self.bad]*4)).json()["detail"]
        self.assertEqual(len([e for e in result["events"] if e["type"]=="retry"]), 3)
        self.assertEqual(self.mock.call_count, 5)

    def test_histogram_retries_plot_object_and_missing_chart(self):
        wrong = 'result = df["C0"].hist(color="red")\nprint(df["C0"].describe())'
        stats = 'result = df["C0"].describe()\nprint(result)'
        right = stats + '\nplt.hist(df["C0"].dropna(), color="red")'
        response = self.ask(wrong, stats, right, "有效记录 {{first}}",
                            question="画内部金额红色直方图")
        self.assertEqual(response.status_code, 200, response.text)
        job = response.json()
        self.assertEqual([e["error"] for e in job["events"] if e["type"] == "attempt"],
                         ["PlotResultError", "MissingChartError", None])
        result = job["results"]["python"]
        self.assertEqual(result["table"]["data"][0], ["count", 3.0])
        self.assertEqual({f["name"] for f in result["artifacts"]}, {"analysis.png", "analysis.pdf"})
        for index, kind in [(2, "PlotResultError"), (3, "MissingChartError")]:
            messages = self.mock.call_args_list[index].args[1]
            retry = json.loads(messages[-1]["content"])["纠错"]
            self.assertEqual(retry["异常类型"], kind)
            self.assertIn(kind, messages[0]["content"])
            self.assertNotIn("内部金额", str(messages))
            self.assertNotIn("1234", str(messages))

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

    def test_follow_up_preserves_filter_and_resets(self):
        code = "result=df[df['C0']==V0]['C1'].mean()"
        self.assertEqual(self.ask(code, "{{first}}", question="筛选秘密门店等于“北店”的内部金额平均值").status_code, 200)
        self.assertEqual(self.ask("import os", question="内部金额求和").status_code, 422)
        for q in ("换成柱状图", "刚才那个", "继续分析"):
            self.mock.side_effect = [code+"\nplt.bar(['mean'],[result])", "{{first}}"]
            result = self.client.post("/api/ask", json={**self.request, "question": q}).json()
            self.assertEqual(result["answer"], "2062.5")
            self.assertEqual(len(result["results"]["python"]["artifacts"]), 2)
            sent = self.mock.call_args_list[-2].args[1][-1]["content"]
            self.assertIn("V0", sent)
            self.assertIn("柱状图", sent)
            if q == "继续分析":
                self.assertIn("追加描述统计", sent)
            for secret in ("秘密门店", "北店", "内部金额", "2062.5", "刚才那个"):
                self.assertNotIn(secret, sent)
        sid = sessions.replace(self.sid, self.frame)
        response = self.client.post("/api/ask", json={**self.request,"session_id":sid,"question":"刚才那个"})
        self.assertEqual(response.status_code, 422)

    def test_nested_and_unclosed_filter_quotes(self):
        from agent import task_summary
        from general import projection
        from fastapi import HTTPException
        q = "筛选秘密门店等于“甲'训练报告”的内部金额均值"
        self.assertNotIn("训练", task_summary(q, self.frame))
        self.assertEqual(projection(q, self.frame)[1], {"V0": "甲'训练报告"})
        with self.assertRaises(HTTPException):
            task_summary("筛选秘密门店等于“训练报告", self.frame)

    def test_semantically_wrong_empty_filter_is_retried(self):
        response = self.ask("result=df[df['C1']==df['C1'].mean()]",
                            "result=df[df['C0']==V0]['C1'].mean()", "{{first}}",
                            question="筛选秘密门店等于“北店”的内部金额均值").json()
        self.assertEqual(response["answer"], "2062.5")
        feedback = self.mock.call_args_list[-2].args[1][-1]["content"]
        self.assertIn("FilteredMeanMismatch", feedback)
        for secret in ("北店", "2062.5", "内部金额"):
            self.assertNotIn(secret, feedback)

    def test_unquoted_filter_keyword_is_not_sent(self):
        for q in ("筛选“秘密门店”=训练报告的内部金额均值", "秘密门店==训练报告，内部金额均值"):
            self.assertEqual(self.ask(question=q).status_code, 422)
        for operator in ("等于", "="):
            response = self.ask(question="筛选秘密门店"+operator+"训练报告的内部金额均值")
            self.assertEqual(response.status_code, 422)
        self.mock.assert_not_called()

    def test_ambiguous_text_filters_fail_before_routing(self):
        for phrase in ("为训练报告", "是红色", "不为训练报告", "!=训练报告", "等于123训练报告",
                       "等于“甲“训练”报告”", "等于“甲”报告”", "等于“甲」报告", '等于"甲"训练"报告"',
                       "等于▶训练报告", "等于1e500"):
            with self.subTest(phrase=phrase):
                r = self.ask(question=f"筛选秘密门店{phrase}的内部金额均值")
                self.assertEqual(r.status_code, 422)
        self.mock.assert_not_called()

    def test_comparisons_and_repeated_quoted_fields(self):
        from general import projection
        for op in ("不等于", "不是", "不为", "!=", "≠", "<>"):
            with self.subTest(op=op):
                _, values, ctx, aliases = projection(f"秘密门店{op}“内部金额”的内部金额均值", self.frame)
                self.assertEqual(ctx["任务摘要"], "C0 不等于 V0 C1 均值")
                self.assertEqual(values, {"V0": "内部金额"})
                self.assertEqual(aliases, {"C0": "秘密门店", "C1": "内部金额"})
        question = "“内部金额” >= -1e-7 且“内部金额”不大于.5，求“内部金额”均值"
        _, values, ctx, aliases = projection(question, self.frame)
        self.assertEqual(ctx["任务摘要"], "C0 大于等于 V0 并且 C0 小于等于 V1 C0 均值")
        self.assertEqual(values, {"V0": -1e-7, "V1": .5})
        self.assertEqual(aliases, {"C0": "内部金额"})

    def test_target_and_numeric_filter_phrases(self):
        from agent import task_summary
        from general import projection
        for phrase in ("目标列为秘密门店", "目标列是「秘密门店」", "目标列=秘密门店"):
            self.assertIn("划分", task_summary(phrase+"，分层划分", self.frame))
        self.assertIn("均值", task_summary("内部金额是多少，求均值", self.frame))
        for phrase in ("内部金额大于10元的均值", "内部金额>10求和", "内部金额>=10 且内部金额<20",
                       "内部金额大于10小于20的均值", "内部金额>10."):
            self.assertEqual(projection(phrase, self.frame)[1]["V0"], 10)

    def test_column_named_like_target_directive_is_still_private(self):
        from agent import task_summary
        from fastapi import HTTPException
        frame = pd.DataFrame({"标签列": ["训练报告"], "金额": [20]})
        for op in ("=", "为", "是"):
            with self.assertRaises(HTTPException):
                task_summary(f"筛选标签列{op}训练报告的金额均值", frame)

    def test_percentage_filter(self):
        from general import projection
        _, values, context, _ = projection("内部金额大于10%的均值", self.frame)
        self.assertEqual(values, {"V0": .1})
        self.assertNotIn("10", str(context))

    def test_filtered_mean_nulls_and_small_numbers(self):
        from general import check_filtered_mean
        frame = pd.DataFrame({"C0": ["a", "b"], "C1": pd.array([None, 1e-11], dtype="Float64")})
        def check(op, result):
            return check_filtered_mean(f"C0 {op} V0 C1 均值", frame, {"V0": "a"}, {"data": [[result]]})
        self.assertIsNone(check("等于", None))
        self.assertEqual(check("等于", 0), "FilteredMeanMismatch")
        self.assertEqual(check("不等于", 0), "FilteredMeanMismatch")
        self.assertIsNone(check("不等于", 1e-11))

    @patch("general.isolated")
    def test_missing_scalar_has_readable_local_placeholder(self, isolated):
        isolated.return_value = dict(stdout="", table={"columns": ["结果"], "data": [[None]]},
                                     shape=[1, 1], charts={})
        result = self.ask("result=df['C0'].mean()", "均值 {{first}}", question="内部金额均值").json()
        self.assertEqual(result["answer"], "均值 无")
        self.assertIsNone(result["results"]["python"]["table"]["data"][0][0])

    @patch("model_check.httpx.post")
    def test_credential_echo_is_blocked(self, post):
        from model_check import Config, complete
        post.return_value.json.return_value = {"choices": [{"message": {"content": "echo private-key"}}]}
        with self.assertRaisesRegex(ValueError, "已拦截"):
            complete(Config(**self.request["config"]), [])
