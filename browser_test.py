"""Run the optional Chrome smoke test with an isolated local planner."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import subprocess
import threading
import time

import uvicorn
from app import app


class Planner(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        messages = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"]
        reply = "模拟连接"
        if len(messages) > 1:
            summary = json.loads(messages[-1]["content"])["任务摘要"]
            tools = ["inspect"]
            if "完整流程" in summary:
                tools = ["inspect","split","rfecv","train","report","confusion","roc","shap"]
            elif "SHAP" in summary:
                tools = ["shap"]
            elif "划分" in summary:
                tools = ["split"]
            elif "诊疗" in summary:
                tools = []
            elif "预览" in summary:
                time.sleep(2)
            reply = json.dumps({"tools": tools})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"choices":[{"message":{"content":reply}}]}).encode())


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    with ThreadingHTTPServer(("127.0.0.1", 0), Planner) as mock, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        threading.Thread(target=mock.serve_forever, daemon=True).start()
        threading.Thread(target=server.run, kwargs={"sockets":[sock]}, daemon=True).start()
        for _ in range(100):
            if server.started:
                break
            time.sleep(.05)
        try:
            subprocess.run(["node","browser_test.cjs",str(sock.getsockname()[1]),str(mock.server_port)], check=True)
        finally:
            server.should_exit = True
            mock.shutdown()
