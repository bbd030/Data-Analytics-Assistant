"""Local HTTP fixture for client integration. No live model or real records."""
from contextlib import chdir, redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from agent_cli import main, turn
from app import app
from ml_tests.test_split import example


class MockPlanner(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        summary = json.loads(body["messages"][1]["content"])["任务摘要"]
        tool = "rfecv" if "筛选" in summary else "split"
        if self.path != "/v1/chat/completions" or self.headers.get("Authorization") != "Bearer mock":
            return self.send_error(401)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        reply = {"tools": [tool]}
        self.wfile.write(json.dumps({"choices": [{"message": {"content": json.dumps(reply)}}]}).encode())


class CliTests(unittest.TestCase):
    def test_initial_target_survives_general_analysis(self):
        replies = ['{"tools":["python"]}', "result=df['C0'].mean()", "均值 {{first}}",
                   '{"tools":["split"]}', '{"tools":["inspect"]}']
        preview = dict(table={"columns": ["结果"], "data": [[1.0]]}, shape=[1, 1],
                       charts={}, stdout="1.0")
        inputs = ["http://localhost", "fixture", "计算 signal 的均值", "分层划分",
                  "目标列为「signal」，检查数据", ""]
        with TemporaryDirectory() as tmp, chdir(tmp), patch("agent_cli.httpx") as http, \
                patch("sys.argv", ["agent_cli.py", "test.csv", "--target", "label"]), \
                patch("builtins.input", side_effect=inputs), patch("agent_cli.getpass", return_value="mock"), \
                patch("agent.complete", side_effect=replies), patch("general.isolated", return_value=preview), \
                redirect_stdout(StringIO()) as output:
            http.Client.return_value = TestClient(app)
            example().to_csv("test.csv", index=False)
            main()
            self.assertNotIn("本轮失败", output.getvalue())
            self.assertIn("训练集 48 条", output.getvalue())
            results = [json.loads(path.read_text(encoding="utf8"))["results"]
                       for path in Path("data").glob("turn-*/results.json")]
            self.assertEqual(len(results), 3)
            self.assertEqual({r["inspect"]["target"] for r in results if "inspect" in r}, {"label", "signal"})

    def test_mock_http_two_turns(self):
        with HTTPServer(("127.0.0.1", 0), MockPlanner) as server, TemporaryDirectory() as tmp:
            server.requests = []
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                client = TestClient(app)
                config = dict(base_url=f"http://127.0.0.1:{server.server_port}/v1",
                              api_key="mock", model="fixture")
                csv = example().to_csv(index=False).encode()
                data = client.post("/api/upload", files={"file": ("test.csv", csv)}).json()
                sid = data["session_id"]
                with redirect_stdout(StringIO()):
                    turn(client, sid, config, "请分层划分", Path(tmp), "label")
                    folder = turn(client, sid, config, "继续做特征筛选", Path(tmp))
                raw = (folder / "results.json").read_text(encoding="utf8")
                self.assertNotIn(sid, raw)
                self.assertNotIn("mock", raw)
                self.assertNotIn("artifact_id", raw)
                self.assertEqual(len(server.requests), 2)
                self.assertNotIn("signal", json.dumps(server.requests))
                self.assertTrue((folder / "rfecv.png").read_bytes().startswith(b"\x89PNG"))
                self.assertTrue((folder / "rfecv.pdf").read_bytes().startswith(b"%PDF"))
                self.assertIn("split", [e.get("tool") for e in json.loads(raw)["events"]
                                        if e["type"] == "reused"])
            finally:
                server.shutdown()
                thread.join()
