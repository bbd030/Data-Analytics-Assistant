"""第 2 课时回归测试。仅使用合成数据和临时本地服务。"""
import io
import json
import runpy
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import httpx
import pandas as pd
from fastapi.testclient import TestClient

from app import app


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.book = cls.client.get("/example.xlsx").content

    def upload(self, filename, data, sheet=None):
        return self.client.post("/api/upload" if sheet is None else "/api/sheet",
                                files={"file": (filename, data)},
                                data={} if sheet is None else {"sheet": sheet})

    def test_preview_and_stats_use_different_ranges(self):
        d = self.upload("demo.xlsx", self.book).json()
        self.assertEqual((d["rows"], d["cols"], len(d["preview"])), (8, 4, 5))
        self.assertEqual(d["fields"][2]["missing"], 1)
        self.assertIsNone(d["preview"][2]["年龄（岁）"])
        self.assertEqual(d["preview"][3]["候诊时间（分钟）"], 0)
        self.assertEqual(d["stats"][0]["count"], 7)
        self.assertEqual(d["stats"][0]["mean"], (31+48+9+52+42+12+30)/7)
        self.assertEqual(d["stats"][1]["mean"], 80/8)

    def test_switch(self):
        d = self.upload("demo.xlsx", self.book, "每日汇总").json()
        self.assertEqual((d["rows"], d["cols"], len(d["preview"])), (3, 2, 3))
        self.assertEqual([f["name"] for f in d["fields"]], ["日期", "接诊量"])
        self.assertEqual(d["stats"][0]["mean"], 31)
        self.assertEqual(self.upload("demo.xlsx", self.book, "不存在").status_code, 400)

    def test_empty_first_sheet_can_switch(self):
        out = io.BytesIO()
        with pd.ExcelWriter(out, engine="openpyxl") as w:
            pd.DataFrame().to_excel(w, sheet_name="空", index=False)
            pd.DataFrame({"x":[42]}).to_excel(w, sheet_name="有值", index=False)
        self.assertIn("空表", self.upload("a.xlsx", out.getvalue()).json()["warning"])
        d = self.upload("a.xlsx", out.getvalue(), "有值").json()
        self.assertEqual(d["stats"][0]["mean"], 42)
        self.assertIsNone(d["stats"][0]["std"])

    def test_csv_encodings(self):
        for codec in ("utf-8-sig", "gb18030"):
            with self.subTest(codec=codec):
                raw = "类别,测量值\n甲,0\n乙,\nNA,12\n".encode(codec)
                d = self.upload("测试.CSV", raw).json()
                self.assertEqual(d["stats"][0]["mean"], 6)
                self.assertEqual(d["preview"][2]["类别"], "NA")
                self.assertEqual(d["fields"][1]["missing"], 1)

    def test_no_numbers(self):
        d = self.upload("words.csv", b"kind\nA\nB").json()
        self.assertEqual(d["stats"], [])
        self.assertEqual(d["rows"], 2)

    def test_reject_ambiguous_headers_and_implicit_index(self):
        book = io.BytesIO()
        pd.DataFrame([[1, 2]], columns=["x", "x"]).to_excel(book, index=False, engine="openpyxl")
        for name, raw in [("d.csv", b"x,x\n1,2"), ("d.xlsx", book.getvalue()),
                          ("shifted.csv", b"x,y\n1,2,3\n4,5,6")]:
            with self.subTest(name=name):
                self.assertEqual(self.upload(name, raw).status_code, 400)
        self.assertEqual(self.upload("valid.csv", b'"x,y",x,x.1\n1,2,3').status_code, 200)

    def test_tiny_value_preview(self):
        result = self.upload("tiny.csv", b"x\n1e-16\n").json()
        self.assertEqual(result["preview"][0]["x"], 1e-16)
        self.assertEqual(result["stats"][0]["mean"], 1e-16)

    def test_empty_and_bad_file(self):
        self.assertIn("空表", self.upload("empty.csv", b"").json()["detail"])
        self.assertIn("空表", self.upload("header.csv", b"a,b\n").json()["warning"])
        for name in ("bad.xlsx", "bad.xls", "bad.txt"):
            self.assertEqual(self.upload(name, b"invalid").status_code, 400)
        with patch("app.LIMIT", 3):
            self.assertEqual(self.upload("large.csv", b"a\n1\n").status_code, 413)

    def test_foreign_origin(self):
        r = self.client.post("/api/upload", headers={"origin": "https://example.org"},
                             files={"file": ("a.csv", b"a\n1")})
        self.assertEqual(r.status_code, 403)


class FakeModel(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        self.server.payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        if self.headers.get("Authorization") != "Bearer local-fixture":
            return self.send_error(401, "refused")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"choices":[{"message":{"content":"模拟回复"}}]}).encode())


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.server = HTTPServer(("127.0.0.1", 0), FakeModel)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}/v1"
        cls.cfg = dict(base_url=cls.base, model="demo", api_key="local-fixture")

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def test_api_only_sends_fixed_prompt(self):
        r = self.client.post("/api/test", json=self.cfg)
        self.assertEqual(r.json(), {"reply":"模拟回复"})
        self.assertEqual(self.server.payload, {"model":"demo", "messages":[
            {"role":"user", "content":"请只回复：连接成功"}]})

    def test_cli(self):
        buf = io.StringIO()
        with patch("builtins.input", side_effect=[self.base, "demo"]), \
             patch("getpass.getpass", return_value="local-fixture"), redirect_stdout(buf):
            runpy.run_module("model_check", run_name="__main__")
        self.assertIn("模拟回复", buf.getvalue())
        self.assertNotIn("local-fixture", buf.getvalue())

    def test_bad_key(self):
        r = self.client.post("/api/test", json={**self.cfg, "api_key":"fake-wrong-key"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("401", r.text)
        self.assertNotIn("fake-wrong-key", r.text)

    def test_invalid_config(self):
        with patch("model_check.httpx.post") as send:
            for invalid in ({"model":" "},{"base_url":"http://example.org"},{"api_key":""}):
                r = self.client.post("/api/test", json={**self.cfg, **invalid})
                self.assertEqual(r.status_code, 400)
            send.assert_not_called()

    def test_timeout(self):
        with patch("model_check.httpx.post", side_effect=httpx.ReadTimeout("timeout")):
            r = self.client.post("/api/test", json=self.cfg)
            self.assertIn("超时", r.json()["detail"])

    def test_empty_reply(self):
        res = httpx.Response(200, json={"choices":[]}, request=httpx.Request("POST", self.base))
        with patch("model_check.httpx.post", return_value=res):
            r = self.client.post("/api/test", json=self.cfg)
            self.assertIn("未返回有效", r.json()["detail"])


if __name__ == "__main__":
    unittest.main()
