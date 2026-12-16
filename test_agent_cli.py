"""Local HTTP fixture for client integration. No live model or real records."""
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from fastapi.testclient import TestClient

from agent_cli import turn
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
