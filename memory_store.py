"""Local, opt-in preference and workflow store. Only whitelisted tokens persist."""
from contextlib import closing
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
import re
import sqlite3

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent / "data" / "memory"
DB = ROOT / "preferences.sqlite3"
LABELS = dict(color="图表颜色", seed="随机种子", folds="交叉验证折数", test_size="测试集比例")
TOOLS = dict(inspect="数据检查", split="分层划分", rfecv="特征筛选", train="分类训练",
             report="分类报告", confusion="混淆矩阵", roc="ROC 曲线", shap="SHAP 解释")
COLORS = ("红色", "蓝色", "绿色")
PROFILE = r"^[a-zA-Z0-9_-]{32,80}$"


def describe(key):
    if key in LABELS:
        return LABELS[key]
    if key.startswith("flow:"):
        steps = key[5:].split(",")
        if 1 <= len(steps) <= 8 and len(set(steps)) == len(steps) and all(s in TOOLS for s in steps):
            return " → ".join(TOOLS[s] for s in steps)
    raise HTTPException(422, "不支持的记忆类型。")


def validate(key, value):
    if key == "color" and value in COLORS:
        return value
    if key in ("seed", "folds") and re.fullmatch("[0-9]{1,10}", value):
        if (key == "seed" and int(value) < 2**32) or (key == "folds" and 2 <= int(value) <= 10):
            return str(int(value))
    if key == "test_size" and re.fullmatch(r"0\.\d{1,6}", value) and .1 <= float(value) <= .5:
        return str(float(value))
    raise HTTPException(422, "请核对颜色、种子、折数或测试集比例。")


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile: str = Field(pattern=PROFILE)
    session_id: str = Field(default="", max_length=100)
    action: str = Field(default="list", max_length=16)
    key: str = Field(default="", max_length=120)
    value: str = Field(default="", max_length=64)
    query: str = Field(default="", max_length=240)


def store(profile, action="list", key="", value=""):
    owner = sha256(profile.encode()).hexdigest()
    DB.parent.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS items(
            owner TEXT, k TEXT, v TEXT, updated TEXT, PRIMARY KEY(owner,k))""")
        if action == "save":
            value = validate(key, value)
        elif action == "confirm":
            describe(key)
            if not key.startswith("flow:"):
                raise HTTPException(422, "请选择流程。")
            value = ""
        elif action == "clear":
            db.execute("DELETE FROM items WHERE owner=?", (owner,))
        elif action == "delete":
            db.execute("DELETE FROM items WHERE owner=? AND k=?", (owner, key))
        elif action not in ("list", "search"):
            raise HTTPException(422, "未知记忆操作。")
        if action in ("save", "confirm"):
            db.execute("INSERT OR REPLACE INTO items VALUES(?,?,?,datetime('now','localtime'))",
                       (owner, key, value))
        return [dict(key=k, label=describe(k), value=v, updated=t) for k,v,t in
                db.execute("SELECT k,v,updated FROM items WHERE owner=? ORDER BY updated DESC,k", (owner,))]


@dataclass
class History:
    turns: list = field(default_factory=list)
    count: int = 0
    summary: dict = field(default_factory=dict)
    milestones: dict = field(default_factory=dict)
    pending: str = ""

    def add(self, state):
        self.count += 1
        key = "flow:" + ",".join(state.last_tools) if not state.memory else ""
        label = describe(key) if key else state.memory[1]["任务摘要"][:120]
        self.turns.append((self.count, label, state.memory, state.last_tools, state.target,
                           state.params, state.sample_position))
        if key and key != "flow:inspect":
            self.pending = key
        if len(self.turns) > 10:
            number, label, memory, tools, _, params, _ = self.turns.pop(0)
            category = "表格分析" if memory else TOOLS[tools[-1]]
            self.summary[category] = self.summary.get(category, 0) + 1
            settings = "" if memory or tools == ("inspect",) else (
                f" · 种子 {params.seed} · 测试集 {params.test_size:.1%} · {params.folds} 折")
            self.milestones[category] = f"第 {number} 轮 · {label}{settings}"

    def public(self):
        return dict(turns=[dict(number=t[0], label=t[1]) for t in reversed(self.turns)],
                    summary=self.summary.copy(), milestones=list(self.milestones.values()), pending=self.pending)

    def find(self, number):
        for t in self.turns:
            if t[0] == number:
                return t
        raise HTTPException(422, "本表最近十轮中没有该任务，请重新指定。")


def ordinal(q):
    match = re.fullmatch(r"(?:请)?(?:回到|重做|重复|再做|恢复|重新执行)第([一二三四五六七八九十]|\d{1,6})(?:轮|次)(?:的)?(?:分析|统计)?(?:结果)?[。！]?", q)
    if match:
        value = match[1]
        return int(value) if value.isdigit() else "一二三四五六七八九十".index(value)+1


def preference(q):
    if not re.match(r"^(?:请)?(?:记住|以后|默认)", q):
        return {}
    out = {}
    for key, pattern in (("color", r"(红色|蓝色|绿色)"), ("seed", r"(?:随机种子|seed)\s*[为是设成:=：]*\s*(\d+)"),
                         ("folds", r"(\d+)\s*折"), ("test_size", r"测试集(?:占比|比例)?\s*[为是:=：]*\s*(\d+)%")):
        match = re.search(pattern, q)
        if match:
            value = match[1]
            out[key] = validate(key, str(int(value)/100) if key=="test_size" else value)
    if re.search(r"8\s*[:：]\s*2", q):
        out["test_size"] = "0.2"
    return out
