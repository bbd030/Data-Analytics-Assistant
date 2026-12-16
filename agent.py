"""Bounded local sessions and a closed set of classification operations."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import re
from secrets import token_urlsafe
from threading import BoundedSemaphore, Lock
from time import monotonic
from typing import Literal

from fastapi import HTTPException
from fastapi.responses import JSONResponse
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ml_engine.inspection import inspect_dataset
from ml_engine.preprocessing import prepare_dataset, Split
from model_check import Config, complete


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)


Tool = Literal["inspect", "split"]


class Plan(Parameters):
    tools: list[Tool] = Field(min_length=1, max_length=2)


class Ask(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    session_id: str = Field(min_length=1, max_length=100)
    question: str = Field(min_length=1, max_length=2000)
    config: Config
    target: str | None = Field(default=None, min_length=1, max_length=256)
    parameters: Parameters = Field(default_factory=Parameters)
    background: bool = Field(False, strict=True)


class Ticket(BaseModel):
    session_id: str
    job_id: str


@dataclass
class Job:
    id: str = field(default_factory=token_urlsafe)
    status: str = "queued"
    events: list = field(default_factory=list)
    output: dict = field(default_factory=dict)
    start: float = field(default_factory=monotonic)

    def emit(self, kind, **details):
        self.events.append({"type": kind, "elapsed_ms": round((monotonic()-self.start)*1000), **details})

    def snapshot(self):
        return {"job_id": self.id, "status": self.status, "events": self.events.copy(), **self.output}


@dataclass
class Session:
    frame: pd.DataFrame
    touched: float = field(default_factory=monotonic)
    busy: bool = False
    job: Job | None = None
    target: str | None = None
    params: Parameters = field(default_factory=Parameters)
    split: Split | None = None
    results: dict = field(default_factory=dict)

    def configure(self, target, params):
        if target != self.target or params != self.params:
            self.target, self.params = target, params
            self.split = None
            self.results.clear()


class Sessions:
    def __init__(self):
        self.items = {}
        self.lock = Lock()

    def expire(self):
        for key, state in list(self.items.items()):
            if not state.busy and monotonic() - state.touched > 3600:
                del self.items[key]

    def replace(self, previous, frame):
        with self.lock:
            self.expire()
            if previous:
                self.items.pop(previous, None)
            if len(self.items) >= 16:
                idle = [key for key, s in self.items.items() if not s.busy]
                if not idle:
                    raise HTTPException(503, "本机分析繁忙，请稍后重试。")
                del self.items[min(idle, key=lambda k: self.items[k].touched)]
            key = token_urlsafe(32)
            self.items[key] = Session(frame)
            return key

    def get(self, key):
        self.expire()
        if key not in self.items:
            raise HTTPException(404, "会话已失效，请重新上传并使用新会话。")
        return self.items[key]


sessions = Sessions()
SYSTEM = """你是数值表分类任务规划器。只返回一个 JSON 对象，如 {"tools":["inspect","split"]}。
inspect 检查数据，split 标签编码并分层划分。可按需组合，依赖自动补齐。
只有问题明确要求修改时才附加 seed（非负整数）或 test_size（0.1 到 0.5 的小数）。
目标列由用户在本地指定。禁止生成代码、猜测字段、输出结论或给出诊疗建议。超出能力或不明确时返回 {"tools":[]}。"""


# Only task vocabulary and explicit numeric options may leave the machine.
TERMS = re.compile(
    r"不要|不需要|而是|仅|只|再|继续|重新|上一步|上一轮|之前|相同|复用|它的|查看|读取|加载|显示|输出|打印|检查|分析|"
    r"数据|表格|当前表|基本信息|概况|形状|缺失|重复|类别|分布|预览|前五行|编码|标签|分层|划分|切分|拆分|"
    r"训练集|测试集|随机种子|比例|inspect|split|shape|LabelEncoder|stratify|train_test_split|"
    r"诊断|诊疗|治疗|处方|执行代码", re.I)
OPTIONS = re.compile(r"(?:seed|random_state|随机种子|test_size|测试集比例|测试集占比)\s*[为是=:：]?\s*"
                     r"(?:0?\.\d{1,3}|\d{1,4}%?)(?![\d.])|[1-9]\s*[:：∶]\s*[1-9](?!\d)", re.I)


def task_summary(text):
    items = sorted((m.start(), m.group()) for pattern in (TERMS, OPTIONS)
                   for m in pattern.finditer(text))
    return " ".join(token for _, token in items)


def plan(request, state, target):
    context = {"任务摘要": task_summary(request.question), "已指定目标": bool(target),
               "已完成": list(state.results) if target == state.target else [],
               "当前参数": state.params.model_dump()}
    if not context["任务摘要"]:
        raise HTTPException(422, "请描述具体分类任务，例如检查数据或分层划分。")
    try:
        reply = complete(request.config, [{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": json.dumps(context, ensure_ascii=False)}])
    except ValueError as exc:
        raise HTTPException(502, str(exc)) from None
    try:
        proposal = Plan.model_validate_json(reply)
        if len(set(proposal.tools)) != len(proposal.tools):
            raise ValueError()
    except (ValidationError, ValueError):
        raise HTTPException(422, "未获得有效的分类工具计划，请明确分析任务和参数。") from None
    changes = proposal.model_dump(exclude_unset=True, exclude={"tools"})
    changes.update(request.parameters.model_dump(exclude_unset=True))
    return proposal.tools, Parameters(**{**state.params.model_dump(), **changes})


def execute(state, tool):
    df, target, params = state.frame, state.target, state.params
    if tool == "inspect":
        if not target:
            return {"rows": len(df), "columns": list(df), "missing": df.isna().sum().to_dict()}
        return inspect_dataset(df, target)
    if tool == "split":
        state.split = prepare_dataset(df, target, seed=params.seed, test_size=params.test_size)
        data = state.split
        overlap = df.loc[data.test.index].merge(df.loc[data.train.index].drop_duplicates())
        return {"classes": data.classes, "train_rows": len(data.train), "test_rows": len(data.test),
                "overlap_rows": len(overlap), "seed": data.seed, "test_size": params.test_size}
    raise ValueError("不支持的操作")


def describe(tool, result):
    if tool == "inspect":
        count = len(result["missing"])
        return f"当前表共 {result['rows']} 条记录、{count} 列，缺失 {sum(result['missing'].values())} 个单元格。"
    if tool == "split":
        return (f"按标签分层划分，训练集 {result['train_rows']} 条，测试集 {result['test_rows']} 条。"
                f"测试集中与训练集完全相同的记录有 {result['overlap_rows']} 条。")


DEPENDENCIES = {"inspect": [], "split": ["inspect"]}


def run(request, state, job):
    job.emit("planning")
    target = request.target or state.target
    if target and target not in state.frame:
        raise HTTPException(422, "找不到目标列，请核对当前表的列名。")
    tools, params = plan(request, state, target)
    if not target and tools != ["inspect"]:
        raise HTTPException(422, "请先通过 target 指定当前表的目标列。")
    state.configure(target, params)
    job.emit("plan", tools=tools, parameters=params.model_dump(), target=target)
    steps = dict.fromkeys(step for tool in tools for step in [*DEPENDENCIES[tool], tool])
    for step in steps:
        with sessions.lock:
            sessions.get(request.session_id)
        if step in state.results:
            job.emit("reused", tool=step)
            continue
        job.emit("started", tool=step)
        try:
            state.results[step] = execute(state, step)
        except Exception:
            job.emit("failed", tool=step)
            raise HTTPException(422, "请检查数值特征、缺失值、离散标签和每类样本量。") from None
        job.emit("completed", tool=step)
    return {"results": {k: state.results[k] for k in steps},
            "answer": "\n".join(describe(t, state.results[t]) for t in tools)}


workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="analysis")
capacity = BoundedSemaphore(8)


def process(request, state, job):
    with sessions.lock:
        job.status = "running"
    try:
        with sessions.lock:
            sessions.get(request.session_id)
        output = run(request, state, job)
        code = 200
    except HTTPException as exc:
        code, output = exc.status_code, {"message": exc.detail}
    except Exception:
        code, output = 500, {"message": "分析失败，请检查当前数据及配置。"}
    finally:
        capacity.release()
    with sessions.lock:
        state.busy = False
        state.touched = monotonic()
        job.status = "done" if code == 200 else "error"
        job.output = {**output, "code": code}
        return job.snapshot()


def progress(ticket: Ticket):
    with sessions.lock:
        state = sessions.get(ticket.session_id)
        if not state.job or ticket.job_id != state.job.id:
            raise HTTPException(404, "任务不存在或已被新一轮替代。")
        return state.job.snapshot()


def ask(request: Ask):
    with sessions.lock:
        state = sessions.get(request.session_id)
        if state.busy:
            raise HTTPException(409, "本会话正在执行分析，请稍后再试。")
        if not capacity.acquire(blocking=False):
            raise HTTPException(503, "任务队列已满，请稍后重试。")
        state.busy = True
        job = state.job = Job()
        future = workers.submit(process, request, state, job)
        if request.background:
            return JSONResponse(job.snapshot(), status_code=202)
    result = future.result()
    with sessions.lock:
        sessions.get(request.session_id)
    if result["code"] != 200:
        raise HTTPException(result["code"], result)
    return result
