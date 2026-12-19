"""Run the optional Chrome smoke test with an isolated local planner."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import subprocess
import threading
import time
from tempfile import TemporaryDirectory
from unittest.mock import patch

import uvicorn
from app import app
from sandbox import isolated


def timed_analysis(code, frame, values):
    # Exercise real Docker timeout cleanup without waiting 20 s in Chrome.
    return isolated(code, frame, values, timeout=.5 if "# timeout" in code else 20)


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
                # Deliberately incomplete. The full-workflow shortcut must fill every branch.
                tools = ["split"]
            elif "SHAP" in summary:
                tools = ["shap"]
            elif "划分" in summary:
                tools = ["split"]
            elif "诊疗" in summary:
                tools = []
            elif "预览" in summary:
                time.sleep(2)
            reply = json.dumps({"tools": tools})
            context = json.loads(messages[-1]["content"])
            if "结果结构" in context:
                reply = "### 统计结果\n- 首项 **{{first}}**\n\n<img src=x onerror=alert(1)>"
                if "分组" in summary and "Markdown 表格" in messages[0]["content"]:
                    reply += "\n\n|指标|数值|\n|---|---|\n|结果行数|{{rows}}|"
            elif "字段" in context:
                if "直方图" in summary:
                    color = "red" if "红色" in summary else "gray"
                    reply = f"result=df['C0'].mean()\nprint(result)\nplt.hist(df['C0'],color='{color}')"
                elif "柱状图" in summary:
                    reply = "result=df.groupby('C0')['C1'].sum()\nprint(result)\nplt.bar(result.index,result.values)"
                elif "分组" in summary and "纠错" in context:
                    reply = "result=df.groupby('C0')['C1'].sum()\nprint(result)"
                elif "散点图" in summary:
                    reply = "import os"
                elif "标准差" in summary:
                    reply = "result=df['C0'].std() # timeout"
                else:
                    reply = "print('start')\nresult=df['C99'].mean()"
            elif any(term in summary for term in ["直方图", "分组", "散点图", "中位数", "标准差"]):
                reply = '{"tools":["python"]}'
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
            with TemporaryDirectory() as folder, patch("memory_store.DB", Path(folder)/"test.db"), patch("general.isolated", timed_analysis):
                subprocess.run(["node","browser_test.cjs",str(sock.getsockname()[1]),str(mock.server_port)], check=True)
        finally:
            server.should_exit = True
            mock.shutdown()
