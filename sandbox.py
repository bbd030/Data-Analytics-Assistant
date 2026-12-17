"""Only a local Linux Docker engine may receive the projected table."""
import base64
from datetime import date, time
import json
from pathlib import Path
import secrets
import subprocess
import sys

import pandas as pd
from fastapi import HTTPException

ENGINE = "npipe:////./pipe/dockerDesktopLinuxEngine" if sys.platform == "win32" else "unix:///var/run/docker.sock"
DOCKER = ["docker", "--host", ENGINE]
WORKER = Path(__file__).with_name("isolated_worker.py").read_bytes()
BOOT = "import base64;exec(base64.b64decode('" + base64.b64encode(WORKER).decode() + "'))"


def json_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, (date, time)):
        return value.isoformat()
    return value


def isolated(code, frame, values, timeout=20):
    if len(code) > 4000:
        raise HTTPException(422, "代码过长，已拒绝。")
    # pandas.to_json rounds small measurements and turns infinities into missing values.
    data = {key: [json_value(v) for v in series.tolist()] for key, series in frame.items()}
    try:
        payload = json.dumps(dict(code=code, values=values, data=data), ensure_ascii=False,
                             allow_nan=False, separators=(",", ":")).encode()
    except (TypeError, ValueError):
        raise HTTPException(422, "请检查所选字段的无穷值和不支持的数据类型。") from None
    if len(payload) > 16000000:
        raise HTTPException(422, "数据过大，请缩小分析范围。")
    name = "analysis-" + secrets.token_hex(12)
    args = DOCKER + ["run", "--name", name, "--pull=never", "--rm", "-i", "--network=none",
                     "--read-only", "--user=65534:65534", "--cap-drop=ALL",
                     "--security-opt=no-new-privileges", "--pids-limit=8", "--memory=512m",
                     "--memory-swap=512m", "--cpus=1", "--ulimit=cpu=8:9", "--log-driver=none",
                     "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=32m", "analytics-python:7", BOOT]
    try:
        proc = subprocess.run(args, input=payload, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=timeout)
        if proc.returncode in (137, 142, 152):
            raise HTTPException(408, "隔离执行超时或资源超限。")
        if not proc.returncode and len(proc.stdout) < 3000000:
            result = json.loads(proc.stdout)
            if result.get("blocked"):
                raise HTTPException(422, "安全策略拒绝该代码或输出超限。")
            return result
    except subprocess.TimeoutExpired:
        try:
            subprocess.run(DOCKER + ["rm", "-f", name], capture_output=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass
        raise HTTPException(408, "隔离执行超时，已停止等待。") from None
    except (OSError, ValueError):
        pass
    raise HTTPException(503, "隔离环境不可用，请检查 Docker Desktop 和 analytics-python:7 镜像。")
