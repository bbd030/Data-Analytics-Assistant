"""Offline course-data acceptance. Mock only the planner, never the calculations."""
import argparse
import json
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

from app import app

STEPS = ["inspect", "split", "rfecv", "train", "report", "confusion", "roc", "shap"]


def verify(source):
    with TestClient(app) as client, patch("agent.complete", return_value=json.dumps({"tools": STEPS})) as planner:
        raw = source.read_bytes()
        upload = client.post("/api/upload", files={"file": ("case.csv", raw)})
        upload.raise_for_status()
        sid = upload.json()["session_id"]
        response = client.post("/api/ask", json={
            "session_id": sid, "target": "fetal_health", "question": "完整流程",
            "config": {"base_url": "http://localhost", "model": "mock", "api_key": "mock"},
        })
        response.raise_for_status()
        planner.assert_called_once()
        output = response.json()
        results = output["results"]
        if set(results) != set(STEPS):
            raise ValueError("分类工具未执行完整")
        df = pd.read_csv(source)
        train, test = train_test_split(df, test_size=.2, random_state=42, stratify=df.fetal_health)
        rows = set(train.itertuples(index=False, name=None))
        overlap = sum(row in rows for row in test.itertuples(index=False, name=None))
        split = results["split"]
        if (len(train), len(test), overlap) != (split["train_rows"], split["test_rows"], split["overlap_rows"]):
            raise ValueError("独立划分核对失败")
        folder = Path("data")
        folder.mkdir(exist_ok=True)
        dest = Path(mkdtemp(dir=folder, prefix="formal-"))
        expected = {f"{name}.{ext}" for name in ("rfecv", "confusion", "roc", "contributions",
                    "waterfall_0", "waterfall_1", "waterfall_2") for ext in ("png", "pdf")}
        for step in results.values():
            for plot in step.get("artifacts", []):
                name = plot["name"]
                expected.remove(name)
                file = client.post("/api/artifact", json={"session_id": sid, "artifact_id": plot["artifact_id"]})
                file.raise_for_status()
                if not file.content.startswith(b"%PDF" if name.endswith(".pdf") else b"\x89PNG"):
                    raise ValueError(name)
                (dest / name).write_bytes(file.content)
        if expected:
            raise ValueError(expected)
        print(output["answer"], results["confusion"]["matrix"], dest, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    verify(parser.parse_args().csv)
