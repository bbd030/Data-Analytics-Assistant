"""Bounded local sessions and a closed set of classification operations."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from io import BytesIO
import asyncio
import json
import re
from secrets import token_urlsafe
from threading import BoundedSemaphore, Lock
from time import monotonic
from typing import Literal, get_args

from fastapi import HTTPException
from fastapi.responses import JSONResponse, Response, StreamingResponse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_tools import execute, describe
import general
import memory_store as ms
from ml_engine.preprocessing import Split
from ml_engine.training import COURSE_GRID
from model_check import Config, complete


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    folds: int = Field(default=5, ge=2, le=10)


class Training(Parameters):
    grid: dict[str, list[int | float]] = Field(default_factory=lambda: COURSE_GRID)

    @model_validator(mode="after")
    def check_grid(self):
        if self.grid.keys() != COURSE_GRID.keys():
            raise ValueError("需要指定三项网格参数")
        for key, values in self.grid.items():
            if (not values or len(set(values)) != len(values)
                    or not set(values) <= set(COURSE_GRID[key])
                    or (key != "learning_rate" and not all(type(v) is int for v in values))):
                raise ValueError("只允许使用课程参数网格的非空子集")
        return self


Tool = Literal["inspect", "split", "rfecv", "train", "report", "confusion", "roc", "shap", "python"]


class Plan(Parameters):
    tools: list[Tool] = Field(min_length=1, max_length=len(get_args(Tool)))


class Ask(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    session_id: str = Field(min_length=1, max_length=100)
    question: str = Field(min_length=1, max_length=2000)
    profile_id: str | None = Field(None, pattern=ms.PROFILE)
    use_memory: bool = True
    workflow: str = Field("", max_length=120)
    config: Config
    target: str | None = Field(default=None, min_length=1, max_length=256)
    parameters: Training = Field(default_factory=Training)
    stream_id: str | None = Field(None, pattern=r"^[a-zA-Z0-9_-]{16,80}$")
    background: bool = Field(False, strict=True)
    sample_position: int | None = Field(None, strict=True, ge=1)


class Ticket(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    job_id: str


class Artifact(BaseModel):
    session_id: str
    artifact_id: str


@dataclass
class Job:
    id: str = field(default_factory=token_urlsafe)
    status: str = "queued"
    events: list = field(default_factory=list)
    output: dict = field(default_factory=dict)
    start: float = field(default_factory=monotonic)

    streaming: bool = False

    def emit(self, kind, **details):
        self.events.append({"type": kind, "elapsed_ms": round((monotonic()-self.start)*1000), **details})

    def snapshot(self):
        return {"job_id": self.id, "status": self.status, "events": self.events.copy(),
                "elapsed_ms": round((monotonic() - self.start) * 1000), **self.output}


@dataclass
class Session:
    frame: pd.DataFrame
    history: ms.History = field(default_factory=ms.History)
    preference_base: dict = field(default_factory=dict)
    touched: float = field(default_factory=monotonic)
    busy: bool = False
    job: Job | None = None
    target: str | None = None
    params: Training = field(default_factory=Training)
    model: object | None = None
    split: Split | None = None
    results: dict = field(default_factory=dict)
    artifacts: dict = field(default_factory=dict)
    memory: tuple | None = None
    last_tools: tuple[str, ...] = ()
    sample_position: int = 2

    def configure(self, target, params):
        if target != self.target or params != self.params:
            self.target, self.params = target, params
            self.split = None
            self.model = None
            self.results.clear()
            self.artifacts.clear()
            self.sample_position = 2
            self.last_tools = ()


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
        self.items[key].touched = monotonic()
        return self.items[key]


sessions = Sessions()


def memories(command: ms.Command):
    history = ms.History()
    with sessions.lock:
        if command.session_id:
            state = sessions.get(command.session_id)
            if state.busy:
                raise HTTPException(409, "请等待当前分析完成。")
            if command.action in ("clear", "forget"):
                state.history = ms.History()
                state.memory = None
                state.last_tools = ()
            history = state.history
        if command.action == "confirm" and command.key != history.pending:
            raise HTTPException(422, "请确认当前表的候选流程。")
        if command.action == "dismiss":
            history.pending = ""
        action = "list" if command.action in ("forget","dismiss","remember") else command.action
        if command.action == "remember":
            changes = ms.preference(command.query)
            if not changes:
                raise HTTPException(422, "请指定颜色、随机种子、测试集比例或折数。")
            for key,value in changes.items():
                ms.store(command.profile, "save", key, value)
        items = ms.store(command.profile, action, command.key, command.value)
        if any(i["key"] == history.pending for i in items):
            history.pending = ""
        data = history.public()
    hits, source = [], ""
    if command.action == "search" and command.query.strip():
        from memory_vector import search
        hits, source = search(command.query, items)
    return dict(**data, items=items, hits=hits, source=source)
SYSTEM = """你是数值表分类任务规划器。只返回一个 JSON 对象，如 {"tools":["inspect","split"]}。
inspect 检查数据，split 标签编码并分层划分，rfecv 随机森林特征筛选及绘图。可按需组合，依赖自动补齐。
仅输出 tools，所有训练参数均由本机处理。
train 用已选特征训练 XGBoost 并网格调参。网格由本地配置，不要返回 grid。
report 测试集分类报告、准确率和召回率，confusion 混淆矩阵热力图及误判分析。
roc 绘制测试集 ROC 并计算每类和宏平均 AUC。
shap 计算全表平均绝对贡献、绘制堆叠图和单样本各类别瀑布图，样本位置由本地指定。
完整流程必须返回 {"tools":["inspect","split","rfecv","train","report","confusion","roc","shap"]}。后续提问只需返回本轮需要的工具。
特征筛选、ROC 曲线、混淆矩阵与 SHAP 属于分类。按字段筛选记录、分组聚合、统计图属于 python。
通用统计、均值、分组、求和、条件筛选、非分类绘图仅返回 {"tools":["python"]}，不需要目标。
目标列由用户在本地指定。禁止生成代码、猜测字段、输出结论或给出诊疗建议。超出能力或不明确时返回 {"tools":[]}。"""


# Numeric options are parsed locally and never included in planner messages.
TERMS = re.compile(
    r"不要|不需要|而是|仅|只|再|继续|重新|上一步|上一轮|之前|相同|复用|它的|查看|读取|加载|显示|输出|打印|检查|分析|"
    r"数据|表格|当前表|基本信息|概况|形状|缺失|重复|类别|分布|预览|前五行|编码|标签|分层|划分|切分|拆分|"
    r"训练集|测试集|随机种子|比例|inspect|split|shape|LabelEncoder|stratify|train_test_split|"
    r"多少行|多少列|维度|几行|几列|基本情况|信息|字段|划出|分成|样本量|参数|最优|"
    r"特征|选择|筛选|随机森林|递归|消除|交叉验证|RFECV|绘制|可视化|画图|折线图|分数|得分|"
    r"训练|构建|模型|分类器|建模|网格|搜索|调参|最优参数|XGBoost|GridSearchCV|train|完整流程|全流程|"
    r"分类报告|报告|准确率|性能|精确率|召回率|查全率|误判|混淆矩阵|热力图|评价|评估|预测|表现|"
    r"classification_report|recall|precision|accuracy|confusion_matrix|F1|最低|最高|ROC|AUC|宏平均|曲线|"
    r"SHAP|解释|贡献度|贡献|重要性|样本|瀑布图|堆叠|条形图|"
    r"诊断|诊疗|治疗|处方|执行代码", re.I)
OPTIONS = re.compile(
    r"(?P<name>seed|random_state|随机种子|test_size|测试集比例|测试集占比|cv|folds)\s*[为是=:：]?\s*"
    r"(?P<number>[+-]?(?:\d+(?:\.\d+)?|\.\d+))(?P<percent>[%％]?)"
    r"|(?<![\d.])(?P<train>\d+)\s*[:：∶]\s*(?P<test>\d+)(?![\d.])"
    r"|(?<![\d.])(?P<folds>[+-]?\d+)\s*折", re.I)


def task_summary(text, frame):
    _, matches = general.scan(text, frame, general.WORDS+"|"+TERMS.pattern)
    return " ".join(m[0] for m in matches if m.lastindex is None)


def local_options(question):
    changes = {}
    # Quoted column names and filter values are never training instructions.
    for match in OPTIONS.finditer(re.sub(general.QUOTED, " ", question)):
        name = (match["name"] or "").lower()
        if match["train"]:
            if (len(match["train"]) > 1 or len(match["test"]) > 1) and not re.search(
                    r"(?:按|比例|分成|划分为)\s*$", match.string[:match.start()]):
                continue
            train, test = int(match["train"]), int(match["test"])
            if not train or not test:
                raise HTTPException(422, "训练集和测试集比例都应大于零。")
            changes["test_size"] = test / (train + test)
        elif name in ("test_size", "测试集比例", "测试集占比"):
            changes["test_size"] = float(match["number"]) / (100 if match["percent"] else 1)
        else:
            number = match["number"] or match["folds"]
            if match["percent"] or "." in number:
                raise HTTPException(422, "随机种子和折数须为整数。")
            key = "seed" if name in ("seed", "random_state", "随机种子") else "folds"
            changes[key] = int(number)
    return changes


def resolve_target(request, state):
    if request.target:
        target = request.target
    else:
        match = re.search(r"(?:目标列|目标变量|标签列)\s*(?:设为|改为|设置为|是|为|[:：=])\s*"
                          r"(?:[「‘“'\"《](.+?)[」’”'\"》]|([^\s，。；,;！？?]+))", request.question)
        target = (match[1] or match[2]) if match else state.target
    if target and target not in state.frame:
        raise HTTPException(422, "找不到目标列，请核对当前表的列名。")
    return target


def plan(request, state, target):
    instruction = re.sub(general.QUOTED, "", request.question)
    if re.search(r"(?:删除|读取|写入|清空)(?:本地|任意|外部|系统|所有)*文件|执行(?:危险|系统|任意|shell)*命令", instruction, re.I):
        raise HTTPException(422, "拒绝访问本地文件或执行系统命令，仅支持当前表的分析。")
    context = {"任务摘要": task_summary(request.question, state.frame),
               "已完成": list(state.results) if target == state.target else []}
    if not context["任务摘要"]:
        raise HTTPException(422, "请描述具体分类任务，例如检查数据或分层划分。")
    try:
        reply = complete(request.config, [{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": json.dumps(context, ensure_ascii=False)}])
    except ValueError as exc:
        raise HTTPException(502, str(exc)) from None
    try:
        proposal = Plan.model_validate_json(re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", reply.strip(), flags=re.I))
        if "python" in proposal.tools and (proposal.tools != ["python"] or proposal.model_fields_set != {"tools"}):
            raise ValueError()
        if len(set(proposal.tools)) != len(proposal.tools):
            raise ValueError()
    except ValueError:
        raise HTTPException(422, "未获得有效的分类工具计划，请明确分析任务和参数。") from None
    if context["任务摘要"] in ("完整流程", "全流程") and "python" not in proposal.tools:
        # A valid classification plan may still omit an independent branch.
        proposal.tools = list(DEPENDENCIES)
    changes = {} if proposal.tools == ["python"] else local_options(request.question)
    changes.update(request.parameters.model_dump(exclude_unset=True))
    for name, value in proposal.model_dump(exclude_unset=True, exclude={"tools"}).items():
        if value != changes.get(name, getattr(state.params, name)):
            raise HTTPException(422, "模型建议修改未指定的训练条件，请明确参数后重试。")
    try:
        return proposal.tools, Training.model_validate({**state.params.model_dump(), **changes})
    except ValueError:
        raise HTTPException(422, "请核对随机种子、测试集比例和折数。") from None


plot_lock = Lock()


def figures(state, plots):
    # Matplotlib and SHAP share pyplot's current figure across threads.
    pending, manifest = {}, []
    with plot_lock:
        for name, draw in plots.items():
            before = set(plt.get_fignums())
            try:
                fig = draw()
                for ext in ("pdf", "png"):
                    buffer = BytesIO()
                    fig.savefig(buffer, format=ext, dpi=160, bbox_inches="tight")
                    key = token_urlsafe()
                    filename = f"{name}.{ext}"
                    pending[key] = filename, buffer.getvalue()
                    manifest.append({"name": filename, "artifact_id": key})
            finally:
                for number in set(plt.get_fignums()) - before:
                    plt.close(number)
    state.artifacts.update(pending)
    return manifest


def artifact(request: Artifact):
    with sessions.lock:
        state = sessions.get(request.session_id)
        if state.busy:
            raise HTTPException(409, "请等待分析完成。")
        if request.artifact_id not in state.artifacts:
            raise HTTPException(404, "图表不存在或已失效。")
        filename, content = state.artifacts[request.artifact_id]
    mime = "image/png" if filename.endswith(".png") else "application/pdf"
    return Response(content, media_type=mime, headers={"Content-Disposition": f'inline; filename="{filename}"'})


DEPENDENCIES = {"inspect": [], "split": ["inspect"], "rfecv": ["split"], "train": ["rfecv"],
                "report": ["train"], "confusion": ["report"], "roc": ["train"], "shap": ["train"]}


def expand(tools):
    steps = []

    def visit(tool):
        if tool not in steps:
            for dependency in DEPENDENCIES[tool]:
                visit(dependency)
            steps.append(tool)

    for tool in tools:
        visit(tool)
    return steps


def run(request, state, job, used):
    if job.streaming:
        job.emit("understanding")
    target = resolve_target(request, state)
    saved = ms.store(request.profile_id) if request.use_memory and request.profile_id else []
    prefs = {i["key"]:i["value"] for i in saved if i["key"] in ms.LABELS}
    preference_base = {}
    if prefs or state.preference_base:
        explicit = request.parameters.model_dump(exclude_unset=True)
        local = local_options(request.question)
        for k in ("seed","folds","test_size"):
            if k in explicit or k in local:
                continue
            if k in prefs:
                preference_base[k] = state.preference_base.get(k, getattr(state.params,k))
                explicit[k] = float(prefs[k]) if k=="test_size" else int(prefs[k])
                used.append("长期偏好 · "+ms.LABELS[k]+" "+prefs[k])
            elif k in state.preference_base:
                explicit[k] = state.preference_base[k]
        request.parameters = Training(**explicit)
    job.emit("planning")
    follow = re.fullmatch(r"(?:继续分析|刚才那个|上一个|再来一次|(?:把?(?:刚才那个|它))?(?:换成|改成|改为|画成)(?:"+general.CHART.pattern+r"))[。！!？?]*",
                          request.question.replace(" ", ""), re.I)
    number = ms.ordinal(request.question)
    old = None
    question = request.question
    if not request.use_memory and (follow or number is not None or request.workflow):
        raise HTTPException(422, "记忆已关闭，请明确指定任务。")
    if request.workflow:
        if not any(i["key"] == request.workflow and i["key"].startswith("flow:") for i in saved):
            raise HTTPException(422, "该流程已删除或尚未确认。")
        tools = request.workflow[5:].split(",")
        params = Training(**{**state.params.model_dump(), **request.parameters.model_dump(exclude_unset=True)})
        used.append("已确认流程 · "+ms.describe(request.workflow))
    elif number is not None:
        used.clear()
        preference_base.clear()
        _, label, old, previous, target, params, position = state.history.find(number)
        used.append(f"本表第 {number} 轮 · {label}")
        tools = ["python"] if old else list(previous)
        request.sample_position = position
        question = "刚才那个"
    elif request.use_memory and state.memory and re.fullmatch(r"(?:把)?(?:颜色)?(?:改为|改成|换成)(红色|蓝色|绿色)[。！]?",question):
        if not general.CHART.search(state.memory[1]["任务摘要"]):
            raise HTTPException(422, "请先指定图表。")
        old = state.memory
        tools = ["python"]
        used.append("本表最近图表")
    elif request.use_memory and state.memory and re.fullmatch(r"按(?:照)?.+分组[。！]?",question):
        old = general.regroup(question, state.frame, state.memory)
        tools = ["python"]
        used.append("本表最近统计指标")
    elif follow and state.memory:
        used.append("本表最近分析")
        tools, params = ["python"], state.params
    elif follow and state.last_tools and target == state.target and not general.CHART.search(request.question):
        used.append("本表最近分类任务")
        tools = list(state.last_tools)
        params = Training(**{**state.params.model_dump(), **request.parameters.model_dump(exclude_unset=True)})
        if request.question.startswith("继续"):
            order = ("inspect", "split", "rfecv", "train", "report", "confusion", "roc", "shap")
            tools = next(([t] for t in order if t not in state.results), tools)
    elif follow:
        raise HTTPException(422, "没有可复用的分析，请先写出字段和任务，或指定分类任务。")
    else:
        tools, params = plan(request, state, target)
    if tools == ["python"]:
        def check():
            with sessions.lock:
                sessions.get(request.session_id)
        used[:] = [s for s in used if not s.startswith("长期偏好")]
        return general.analyze(request.model_copy(update={"question":question}), state, job, complete,
                               check, old or (state.memory if follow else None), prefs.get("color"), used)
    if not target and tools != ["inspect"]:
        raise HTTPException(422, "请先通过 target 指定当前表的目标列。")
    position = request.sample_position
    match = re.search(r"第\s*(\d+)\s*(?:个|条|行)", request.question)
    if position is None and match and "shap" in tools:
        position = int(match.group(1))
    if "shap" in tools and position is not None and not 1 <= position <= len(state.frame):
        raise HTTPException(422, "样本位置超出当前表，请从第 1 条记录开始计数。")
    state.preference_base = preference_base
    state.configure(target, params)
    if "shap" in tools and position is not None and position != state.sample_position:
        old = state.results.pop("shap", {})
        for plot in old.get("artifacts", []):
            state.artifacts.pop(plot["artifact_id"], None)
        state.sample_position = position
    job.emit("plan", tools=tools, parameters=params.model_dump(), target=target,
             sample_position=state.sample_position)
    steps = expand(tools)
    if job.streaming:
        job.emit("computing", steps=steps)
    for step in steps:
        with sessions.lock:
            sessions.get(request.session_id)
        options = {"target": target}
        if step == "split":
            options.update(seed=params.seed, test_size=params.test_size)
        if step in ("rfecv", "train"):
            options["folds"] = params.folds
        if step == "train":
            options.update(grid=params.grid, features=state.results["rfecv"]["selected"])
        if step == "shap":
            options["sample_position"] = state.sample_position
        options["inputs"] = DEPENDENCIES[step]
        if step in state.results:
            job.emit("reused", tool=step, parameters=options, duration_ms=0)
            continue
        job.emit("started", tool=step, parameters=options)
        started = monotonic()
        try:
            state.results[step] = execute(state, step, figures)
        except Exception:
            job.emit("failed", tool=step, duration_ms=round((monotonic()-started)*1000))
            hint = {
                "inspect": "请确认当前表至少有一行记录，且特征与目标列同时存在。",
                "split": "特征须为有限数值且全表无缺失，请确认标签离散、类型一致并且各类足够分层。",
                "rfecv": "请确认训练集中每类记录数不少于折数，或降低 folds。",
                "train": "请检查各类训练记录数和特征名，XGBoost 不支持列名包含 [、] 或 <。",
                "shap": "请检查样本位置、解释库与可用内存。",
            }.get(step, "请核对测试集类别及绘图库依赖。")
            raise HTTPException(422, f"{step} 失败。{hint}") from None
        job.emit("completed", tool=step, duration_ms=round((monotonic()-started)*1000))
    if job.streaming:
        job.emit("concluding")
    state.memory = None
    state.last_tools = tuple(tools)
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
        used = []
        output = run(request, state, job, used)
        if request.use_memory:
            state.history.add(state)
            if request.profile_id:
                output["recall"] = dict(used=used, **state.history.public())
        else:
            state.memory = None
            state.last_tools = ()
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
        if code != 200 and (not job.events or job.events[-1]["type"] != "failed"):
            job.emit("failed", code=code)
        job.output = {**output, "code": code, "elapsed_ms": round((monotonic()-job.start)*1000)}
        return job.snapshot()


def progress(ticket: Ticket):
    with sessions.lock:
        state = sessions.get(ticket.session_id)
        if not state.job or ticket.job_id != state.job.id:
            raise HTTPException(404, "任务不存在或已被新一轮替代。")
        return state.job.snapshot()


def event_stream(ticket):
    async def frames():
        cursor = -1
        heartbeat = monotonic()
        while True:
            try:
                snapshot = progress(ticket)
            except HTTPException as exc:
                snapshot = dict(status="error", message=exc.detail, code=exc.status_code,
                                job_id=ticket.job_id, events=[])
            events = snapshot["events"]
            terminal = snapshot["status"] in ("done", "error")
            if cursor != len(events) or terminal:
                kind = "result" if terminal else "progress"
                yield f"event: {kind}\ndata: {json.dumps(snapshot, ensure_ascii=False)}\n\n"
                cursor = len(events)
                if terminal:
                    return
            if monotonic() - heartbeat >= 10:
                yield ": keep-alive\n\n"
                heartbeat = monotonic()
            await asyncio.sleep(.08)

    return StreamingResponse(frames(), media_type="text/event-stream",
                             headers={"X-Accel-Buffering": "no"})


def ask(request: Ask | Ticket):
    # Reconnects can only observe an existing job, never schedule work.
    if isinstance(request, Ticket):
        progress(request)
        return event_stream(request)
    with sessions.lock:
        state = sessions.get(request.session_id)
        if request.stream_id and state.job and request.stream_id == state.job.id:
            return event_stream(Ticket(session_id=request.session_id, job_id=state.job.id))
        if state.busy:
            raise HTTPException(409, "本会话正在执行分析，请稍后再试。")
        if not capacity.acquire(blocking=False):
            raise HTTPException(503, "任务队列已满，请稍后重试。")
        state.busy = True
        job = state.job = Job(id=request.stream_id or token_urlsafe(), streaming=bool(request.stream_id))
        future = workers.submit(process, request, state, job)
        if request.stream_id:
            return event_stream(Ticket(session_id=request.session_id, job_id=job.id))
        if request.background:
            return JSONResponse(job.snapshot(), status_code=202)
    result = future.result()
    with sessions.lock:
        sessions.get(request.session_id)
    if result["code"] != 200:
        raise HTTPException(result["code"], result)
    return result
