"""Minimal local client for /api/ask. Never put credentials in command arguments."""
import argparse
from getpass import getpass
import json
from pathlib import Path
import re
from tempfile import mkdtemp
import time

import httpx


def post(client, path, **kwargs):
    response = client.post(path, **kwargs)
    if not response.is_success:
        detail = response.json().get("detail", "请求失败")
        raise ValueError(detail.get("message") if isinstance(detail, dict) else detail)
    return response


def request_turn(client, session_id, config, question, target=None):
    ticket = {"session_id": session_id}
    response = post(client, "/api/ask", json=dict(ticket, question=question, target=target,
                    config=config, background=True)).json()
    ticket["job_id"] = response["job_id"]
    seen = 0
    while response["status"] in ("queued", "running"):
        response = post(client, "/api/progress", json=ticket).json()
        for event in response["events"][seen:]:
            print(event["elapsed_ms"], "ms", event["type"], event.get("tool", ""), flush=True)
        seen = len(response["events"])
        if response["status"] in ("queued", "running"):
            time.sleep(1)
    if response["status"] == "error":
        raise ValueError(response["message"])
    print(response["answer"])
    return response


def save_results(client, session_id, response, folder):
    destination = Path(mkdtemp(dir=folder, prefix="turn-"))
    # Keep only local results and events, never save config, question or session identifiers.
    local = {key: response[key] for key in ("answer", "events", "results")}
    for result in local["results"].values():
        for plot in result.get("artifacts", []):
            if not re.fullmatch(r"[a-z0-9_]+\.(png|pdf)", plot["name"]):
                raise ValueError("图表文件名无效。")
            image = post(client, "/api/artifact", json=dict(session_id=session_id,
                         artifact_id=plot.pop("artifact_id")))
            (destination / plot["name"]).write_bytes(image.content)
    (destination / "results.json").write_text(json.dumps(local, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    print("本轮结果", destination)
    return destination


def turn(client, session_id, config, question, folder, target=None):
    response = request_turn(client, session_id, config, question, target)
    return save_results(client, session_id, response, folder)


def main():
    parser = argparse.ArgumentParser(description="本机表格分析，需要先启动本机 FastAPI 服务。")
    parser.add_argument("file", type=Path)
    parser.add_argument("--target")
    parser.add_argument("--sheet")
    parser.add_argument("--port", default=8779, type=int)
    args = parser.parse_args()
    folder = Path("data")
    folder.mkdir(exist_ok=True)
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", trust_env=False, timeout=60) as client:
        with args.file.open("rb") as stream:
            data = post(client, "/api/sheet" if args.sheet else "/api/upload",
                        data={"sheet": args.sheet} if args.sheet else {},
                        files={"file": (args.file.name, stream)}).json()
        print(data["sheet"], data["rows"], "条记录，", data["cols"], "列")
        if args.target and args.target not in [f["name"] for f in data["fields"]]:
            raise ValueError("找不到目标列，请检查 --target。")
        config = dict(base_url=input("base_url > "), model=input("model > "),
                      api_key=getpass("api_key（不回显）> "))
        target = args.target
        print("请输入分析问题，留空退出。结果和图表仅保存至本地 data 目录。")
        while question := input("问题 > ").strip():
            try:
                response = request_turn(client, data["session_id"], config, question, target)
                # Only classification plans bind the target to the server-side session.
                if any(event["type"] == "plan" for event in response["events"]):
                    target = None
                save_results(client, data["session_id"], response, folder)
            except ValueError as exc:
                print("本轮失败", exc)


if __name__ == "__main__":
    try:
        main()
    except httpx.HTTPError:
        raise SystemExit("本机服务请求失败，请检查服务状态和端口。") from None
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
