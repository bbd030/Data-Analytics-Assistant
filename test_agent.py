"""Synthetic data, simulated Chat Completions responses and real local tools."""
import json
from threading import Event
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx

from app import app
from agent import sessions
from ml_tests.test_split import example


SMALL = {"folds": 2, "grid": {"n_estimators": [100], "learning_rate": [0.1], "max_depth": [3]}}


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.key = self.upload()
        self.config = dict(base_url="http://localhost/v1", model="mock", api_key="fixture-secret")
        mock = patch("model_check.httpx.post", side_effect=self.model)
        self.send = mock.start()
        self.addCleanup(mock.stop)

    def upload(self, previous=None, frame=None):
        csv = (example() if frame is None else frame).to_csv(index=False).encode()
        return self.client.post("/api/upload", files={"file": ("private.csv", csv)},
                                data={"session_id": previous} if previous else {}).json()["session_id"]

    def model(self, url, **kwargs):
        return httpx.Response(200, request=httpx.Request("POST", url),
                              json={"choices": [{"message": {"content": json.dumps(self.plan)}}]})

    def ask(self, *tools, **kwargs):
        self.plan = {"tools": list(tools)}
        return self.client.post("/api/ask", json=dict(
            {"session_id": self.key, "question": "查看数据并分层划分", "config": self.config}, **kwargs))

    def test_stream_and_resume(self):
        key = "synthetic-request-1"
        response = self.ask("split", target="label", stream_id=key)
        self.assertIn("text/event-stream", response.headers["content-type"])
        self.assertNotIn("fixture-secret", response.text)
        ticket = {"session_id": self.key, "job_id": key}
        result = self.client.post("/api/progress", json=ticket).json()
        self.assertEqual(result["status"], "done")
        events = result["events"]
        self.assertEqual([e["type"] for e in events if not e.get("tool")],
                         ["understanding", "planning", "plan", "computing", "concluding"])
        self.assertEqual(events[-3]["parameters"]["seed"], 42)
        self.assertGreaterEqual(events[-2]["duration_ms"], 0)
        for replay in (self.client.post("/api/ask", json=ticket), self.ask("split", stream_id=key)):
            self.assertEqual(json.loads(replay.text.split("data: ")[-1]), result)
        self.assertEqual(self.send.call_count, 1)
        failed = self.ask("split", target="absent", stream_id="synthetic-request-2")
        self.assertEqual(json.loads(failed.text.split("data: ")[-1])["code"], 422)
        self.assertEqual(self.client.post("/api/ask", json=ticket).status_code, 404)
        self.upload(previous=self.key)
        self.assertEqual(self.client.post("/api/ask", json=ticket).status_code, 404)

    def test_inspect_and_split(self):
        result = self.ask("inspect", target="label", question="读取数据，记录张三 13800000000").json()
        self.assertIn("60 条记录", result["answer"])
        self.assertEqual(result["results"]["inspect"]["class_counts"], dict(a=20, b=20, c=20))
        result = self.ask("split").json()
        self.assertIn("训练集 48 条", result["answer"])
        self.assertEqual(result["results"]["split"]["classes"], ["a", "b", "c"])
        self.assertTrue(any(e["type"] == "reused" and e["tool"] == "inspect" for e in result["events"]))
        for call in self.send.call_args_list:
            body = json.dumps(call.kwargs["json"], ensure_ascii=False)
            for secret in ("张三", "13800000000", "signal", "noise", "label", self.key, "fixture-secret", "private.csv"):
                self.assertNotIn(secret, body)

    def test_no_target_or_unknown(self):
        self.assertEqual(self.ask("inspect").status_code, 200)
        self.assertEqual(self.ask("split").status_code, 422)
        self.assertEqual(self.ask("split", target="absent").status_code, 422)

    def test_natural_target_and_model_parameters(self):
        self.plan = {"tools": ["split"], "seed": 12, "test_size": 0.3}
        request = dict(session_id=self.key, config=self.config,
                       question="目标列为「label」，随机种子12，按7:3分层划分")
        response = self.client.post("/api/ask", json=request).json()
        self.assertEqual(response["results"]["split"]["test_rows"], 18)
        self.assertEqual(response["results"]["split"]["seed"], 12)
        self.assertNotIn("label", self.send.call_args.kwargs["json"]["messages"][1]["content"])
        request["question"] = "检查数据"
        self.plan = {"tools": ["inspect"], "seed": 42}
        self.assertEqual(self.client.post("/api/ask", json=request).status_code, 422)
        self.assertEqual(sessions.items[self.key].split.seed, 12)

    def test_combined_and_failed_change(self):
        reply = self.ask("report", "roc", "confusion", question="准确率、ROC 与混淆矩阵",
                         target="label", parameters=SMALL).json()
        started = [e["tool"] for e in reply["events"] if e["type"] == "started"]
        self.assertEqual(started, ["inspect", "split", "rfecv", "train", "report", "roc", "confusion"])
        self.assertTrue(sessions.items[self.key].artifacts)
        self.assertEqual(self.ask("train", target="noise").status_code, 422)
        state = sessions.items[self.key]
        self.assertIsNone(state.model)
        self.assertFalse(state.artifacts)
        self.assertNotIn("report", state.results)
        self.assertEqual(self.ask(question="刚才那个").status_code, 422)
        self.assertFalse(state.last_tools)

    def test_long_seed_and_explicit_parameters(self):
        result = self.ask("split", target="label", question="按 7:3 分层划分，随机种子 123456").json()
        self.assertEqual(result["results"]["split"]["seed"], 123456)
        self.plan = {"tools": ["split"], "seed": 77}
        response = self.client.post("/api/ask", json=dict(session_id=self.key, config=self.config,
                                    question="分层划分", parameters={"seed": 77}))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"]["split"]["seed"], 77)
        for option in ("seed=-1", "随机种子4294967296", "测试集比例0.01", "folds=100"):
            with self.subTest(option=option):
                self.assertEqual(self.ask("split", question="分层划分，"+option).status_code, 422)
        self.assertEqual(sessions.items[self.key].params.seed, 77)

    def test_local_options_ignore_quoted_names_and_times(self):
        result = self.ask("split", target="label", question="12:30，检查「seed50」，分层划分").json()
        self.assertEqual(result["results"]["split"]["seed"], 42)
        result = self.ask("split", target="label", question="seed=12345划分，cv=3分层划分").json()
        self.assertEqual(result["results"]["split"]["seed"], 12345)
        self.assertEqual(sessions.items[self.key].params.folds, 3)

    def test_switch_during_planning(self):
        started, release = Event(), Event()
        def delayed(*args, **kwargs):
            started.set()
            release.wait(5)
            return self.model(*args, **kwargs)
        self.send.side_effect = delayed
        old = sessions.items[self.key]
        result = self.ask("train", target="label", background=True).json()
        self.assertTrue(started.wait(3))
        new = self.upload(self.key)
        release.set()
        ticket = {"session_id": self.key, "job_id": result["job_id"]}
        self.assertEqual(self.client.post("/api/progress", json=ticket).status_code, 404)
        for _ in range(100):
            if not old.busy:
                break
            time.sleep(0.02)
        self.assertEqual(old.job.status, "error")
        self.assertFalse(sessions.items[new].results)

    def test_validation(self):
        for bad in ({"tools": ["exec"]}, {"tools": ["split"], "seed": True},
                    {"tools": ["inspect"], "code": "bad"}, {"tools": ["split"], "test_size": 1}):
            self.plan = bad
            response = self.client.post("/api/ask", json=dict(session_id=self.key,
                                        question="划分", target="label", config=self.config))
            self.assertEqual(response.status_code, 422)
            self.assertNotIn("fixture-secret", response.text)
        self.assertFalse(sessions.items[self.key].results)

    def test_isolation_change_and_replace(self):
        self.ask("split", target="label")
        self.assertEqual(self.ask("split", session_id=self.upload()).status_code, 422)
        changed = self.ask("split", parameters={"test_size": 0.3}).json()
        self.assertEqual(changed["results"]["split"]["test_rows"], 18)
        self.ask("inspect", target="signal")
        self.assertIsNone(sessions.items[self.key].split)
        self.upload(self.key)
        self.assertEqual(self.ask("inspect").status_code, 404)

    def test_switch_sheet(self):
        self.ask("split", target="label")
        book = self.client.get("/example.xlsx").content
        data = self.client.post("/api/sheet", files={"file": ("test.xlsx", book)},
                                data={"sheet": "每日汇总", "session_id": self.key}).json()
        self.assertEqual(self.ask("inspect").status_code, 404)
        self.assertEqual(self.ask("inspect", session_id=data["session_id"]).json()
                         ["results"]["inspect"]["rows"], 3)

    def test_error_feedback(self):
        failed = self.ask("split", target="signal")
        self.assertEqual(failed.status_code, 422)
        self.assertEqual(failed.json()["detail"]["events"][-1]["type"], "failed")
        self.send.side_effect = httpx.ReadTimeout("private")
        error = self.ask("inspect")
        self.assertEqual(error.status_code, 502)
        self.assertNotIn("private", error.text)

    def test_background(self):
        started, release = Event(), Event()
        def delayed(*args, **kwargs):
            started.set()
            release.wait(5)
            return self.model(*args, **kwargs)
        self.send.side_effect = delayed
        reply = self.ask("inspect", background=True)
        self.assertEqual(reply.status_code, 202)
        ticket = dict(session_id=self.key, job_id=reply.json()["job_id"])
        self.assertTrue(started.wait(3))
        self.assertEqual(self.ask("inspect").status_code, 409)
        self.assertEqual(self.client.post("/api/progress", json=ticket).json()["status"], "running")
        other = dict(ticket, session_id=self.upload())
        self.assertEqual(self.client.post("/api/progress", json=other).status_code, 404)
        release.set()
        for _ in range(100):
            status = self.client.post("/api/progress", json=ticket).json()
            if status["status"] == "done":
                break
            time.sleep(0.02)
        self.assertEqual(status["results"]["inspect"]["rows"], 60)
        self.assertEqual(status["events"][-1]["type"], "completed")

    def test_rfecv_and_protected_plots(self):
        response = self.ask("rfecv", target="label", parameters={"folds": 2})
        result = response.json()["results"]["rfecv"]
        self.assertEqual(result["selected"], ["signal"])
        self.assertEqual(len(result["artifacts"]), 2)
        for plot in result["artifacts"]:
            magic = b"%PDF" if plot["name"].endswith(".pdf") else b"\x89PNG"
            body = dict(session_id=self.key, artifact_id=plot["artifact_id"])
            self.assertTrue(self.client.post("/api/artifact", json=body).content.startswith(magic))
            other = dict(body, session_id=self.upload())
            self.assertEqual(self.client.post("/api/artifact", json=other).status_code, 404)
        self.ask("split", parameters={"seed": 7})
        self.assertEqual(self.client.post("/api/artifact", json=body).status_code, 404)

    def train(self):
        reply = self.ask("train", target="label", parameters=SMALL, question="训练 XGBoost")
        self.assertEqual(reply.status_code, 200, reply.text)
        return reply.json()

    def test_train_and_reuse(self):
        result = self.train()
        self.assertEqual(result["results"]["train"]["candidates"], 1)
        state = sessions.items[self.key]
        model = state.model
        self.assertEqual(list(model.feature_names_in_), ["signal"])
        self.assertEqual(self.ask("train").json()["events"][-1]["type"], "reused")
        self.assertIs(state.model, model)
        self.ask("split", parameters={"folds": 3})
        self.assertIsNone(state.model)
        self.assertNotIn("train", state.results)

    def test_invalid_grid(self):
        for grid in ({}, {**SMALL["grid"], "max_depth": [99999]}, {**SMALL["grid"], "jobs": [5]}):
            self.assertEqual(self.ask("train", parameters={"grid": grid}).status_code, 422)
        self.send.assert_not_called()

    def test_report_and_confusion(self):
        self.train()
        with patch("agent_tools.train_xgboost", side_effect=AssertionError):
            report = self.ask("report", question="它的准确率是多少？").json()
            self.assertIn("100.00%", report["answer"])
            matrix = self.ask("confusion", question="画混淆矩阵").json()
        self.assertEqual(matrix["results"]["confusion"]["matrix"], [[4,0,0],[0,4,0],[0,0,4]])
        self.assertEqual(len(matrix["results"]["confusion"]["artifacts"]), 2)
        self.assertIn("没有误判", matrix["answer"])

    def test_roc_binary(self):
        frame = example().query('label != "c"').drop(columns="noise")
        self.key = self.upload(self.key, frame)
        result = self.ask("roc", target="label", parameters=SMALL, question="画 ROC 曲线").json()
        self.assertEqual(result["results"]["roc"]["auc"], {"0": 1, "1": 1, "macro": 1})
        self.assertIn("1.0000", result["answer"])
        self.assertEqual(len(result["results"]["roc"]["artifacts"]), 2)

    def test_shap_and_sample_change(self):
        self.train()
        state = sessions.items[self.key]
        model = state.model
        self.assertEqual(self.ask("shap", sample_position=61).status_code, 422)
        shap = self.ask("shap", question="SHAP 特征贡献图和瀑布图").json()["results"]["shap"]
        self.assertEqual(len(shap["artifacts"]), 8)
        self.assertEqual(shap["sample_position"], 2)
        self.assertEqual(shap["leading_feature"], "signal")
        changed = self.ask("shap", question="解释第3个样本").json()
        self.assertEqual(changed["results"]["shap"]["sample_position"], 3)
        self.assertNotIn(shap["artifacts"][0]["artifact_id"], state.artifacts)
        self.assertIs(model, state.model)

    def test_classification_follow_up(self):
        self.ask("inspect", target="label")
        result = self.ask(question="继续分析").json()
        self.assertIn("split", result["results"])
        self.assertIn("split", self.ask(question="刚才那个").json()["results"])
        self.assertEqual(self.send.call_count, 1)

    def test_complete_workflow_repairs_missing_branch(self):
        result = self.ask("report", "roc", "shap", question="执行完整流程",
                          target="label", parameters=SMALL).json()
        self.assertEqual(list(result["results"]),
                         ["inspect","split","rfecv","train","report","confusion","roc","shap"])
