"""Bounded local sessions and a closed set of classification operations."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from io import BytesIO
import json
import re
from secrets import token_urlsafe
from threading import BoundedSemaphore, Lock
from time import monotonic
from typing import Literal

from fastapi import HTTPException
from fastapi.responses import JSONResponse, Response
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ml_engine.inspection import inspect_dataset
from ml_engine.preprocessing import prepare_dataset, Split
from ml_engine.selection import select_features, selection_plot
from ml_engine.training import COURSE_GRID, train_xgboost
from ml_engine.evaluation import evaluate_model, confusion_plot
from ml_engine.roc import roc_plot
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


Tool = Literal["inspect", "split", "rfecv", "train", "report", "confusion", "roc", "shap"]


class Plan(Parameters):
    tools: list[Tool] = Field(min_length=1, max_length=8)


class Ask(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    session_id: str = Field(min_length=1, max_length=100)
    question: str = Field(min_length=1, max_length=2000)
    config: Config
    target: str | None = Field(default=None, min_length=1, max_length=256)
    parameters: Training = Field(default_factory=Training)
    background: bool = Field(False, strict=True)
    sample_position: int | None = Field(None, strict=True, ge=1)


class Ticket(BaseModel):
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
    params: Training = field(default_factory=Training)
    model: object | None = None
    split: Split | None = None
    results: dict = field(default_factory=dict)
    artifacts: dict = field(default_factory=dict)
    sample_position: int = 2

    def configure(self, target, params):
        if target != self.target or params != self.params:
            self.target, self.params = target, params
            self.split = None
            self.model = None
            self.results.clear()
            self.artifacts.clear()
            self.sample_position = 2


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
inspect 检查数据，split 标签编码并分层划分，rfecv 随机森林特征筛选及绘图。可按需组合，依赖自动补齐。
可选 folds 为 2 至 10 的交叉验证折数，未要求修改时省略。
train 用已选特征训练 XGBoost 并网格调参。网格由本地配置，不要返回 grid。
report 测试集分类报告、准确率和召回率，confusion 混淆矩阵热力图及误判分析。
roc 绘制测试集 ROC 并计算每类和宏平均 AUC。
shap 计算全表平均绝对贡献、绘制堆叠图和单样本各类别瀑布图，样本位置由本地指定。
完整流程返回全部八项工具。后续提问只需返回本轮需要的工具。
只有问题明确要求修改时才附加 seed（非负整数）或 test_size（0.1 到 0.5 的小数）。
目标列由用户在本地指定。禁止生成代码、猜测字段、输出结论或给出诊疗建议。超出能力或不明确时返回 {"tools":[]}。"""


# Only task vocabulary and explicit numeric options may leave the machine.
TERMS = re.compile(
    r"不要|不需要|而是|仅|只|再|继续|重新|上一步|上一轮|之前|相同|复用|它的|查看|读取|加载|显示|输出|打印|检查|分析|"
    r"数据|表格|当前表|基本信息|概况|形状|缺失|重复|类别|分布|预览|前五行|编码|标签|分层|划分|切分|拆分|"
    r"训练集|测试集|随机种子|比例|inspect|split|shape|LabelEncoder|stratify|train_test_split|"
    r"特征|选择|筛选|随机森林|递归|消除|交叉验证|RFECV|绘制|可视化|画图|折线图|分数|得分|"
    r"训练|构建|模型|分类器|建模|网格|搜索|调参|最优参数|XGBoost|GridSearchCV|train|完整流程|全流程|"
    r"分类报告|报告|准确率|性能|精确率|召回率|查全率|误判|混淆矩阵|热力图|评价|评估|预测|表现|"
    r"classification_report|recall|precision|accuracy|confusion_matrix|F1|最低|最高|ROC|AUC|宏平均|曲线|"
    r"SHAP|解释|贡献度|贡献|重要性|样本|瀑布图|堆叠|条形图|"
    r"诊断|诊疗|治疗|处方|执行代码", re.I)
OPTIONS = re.compile(r"(?:seed|random_state|随机种子|test_size|测试集比例|测试集占比)\s*[为是=:：]?\s*"
                     r"(?:0?\.\d{1,3}|\d{1,4}%?)(?![\d.])|[1-9]\s*[:：∶]\s*[1-9](?!\d)|"
                     r"\d{1,2}\s*折|(?:cv|folds)\s*=\s*\d{1,2}(?!\d)", re.I)


def task_summary(text):
    items = sorted((m.start(), m.group()) for pattern in (TERMS, OPTIONS)
                   for m in pattern.finditer(text))
    return " ".join(token for _, token in items)


def plan(request, state, target):
    context = {"任务摘要": task_summary(request.question), "已指定目标": bool(target),
               "已完成": list(state.results) if target == state.target else [],
               "当前参数": state.params.model_dump(exclude={"grid"})}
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
    return proposal.tools, Training(**{**state.params.model_dump(), **changes})


plot_lock = Lock()


def figures(state, plots):
    # Matplotlib and SHAP share pyplot's current figure across threads.
    pending, manifest = {}, []
    with plot_lock:
        for name, draw in plots.items():
            before = set(plt.get_fignums())
            try:
                fig = draw()
                for ext in ("png", "pdf"):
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
    if tool == "rfecv":
        if state.split.train.shape[1] == 1:
            return {"selected": list(state.split.train), "cv_accuracy": [], "artifacts": []}
        selector = select_features(state.split, folds=params.folds)
        return {"selected": selector.get_feature_names_out().tolist(),
                "cv_accuracy": selector.cv_results_["mean_test_score"].tolist(),
                "artifacts": figures(state, {"rfecv": lambda: selection_plot(selector)})}
    if tool == "train":
        selected = state.results["rfecv"]["selected"]
        search = train_xgboost(state.split, selected, grid=params.grid, folds=params.folds, jobs=1)
        state.model = search.best_estimator_
        return {"best_params": search.best_params_, "best_neg_log_loss": float(search.best_score_),
                "candidates": len(search.cv_results_["params"]), "folds": params.folds,
                "objective": state.model.objective, "features": selected}
    if tool == "report":
        return evaluate_model(state.split, state.model)
    if tool == "confusion":
        report = state.results["report"]
        return {"matrix": report["matrix"], "classes": report["classes"],
                "artifacts": figures(state, {"confusion": lambda: confusion_plot(report)})}
    if tool == "roc":
        scores = {}
        def draw_roc():
            auc, fig = roc_plot(state.split, state.model)
            scores.update(auc)
            return fig
        plots = figures(state, {"roc": draw_roc})
        return {"auc": scores, "classes": state.split.classes, "artifacts": plots}
    if tool == "shap":
        from ml_engine.explanation import explain_model, contribution_plot, waterfall_plot
        importance, sample = explain_model(df, state.model, sample_index=state.sample_position - 1)
        plots = {"contributions": lambda: contribution_plot(importance)}
        for label in state.model.classes_:
            plots[f"waterfall_{label}"] = lambda i=label: waterfall_plot(sample, i)
        return {"mean_abs_shap": importance.to_dict(), "sample_position": state.sample_position,
                "leading_feature": importance.sum(axis=1).idxmax(), "artifacts": figures(state, plots)}
    raise ValueError("不支持的操作")


def describe(tool, result):
    if tool == "inspect":
        count = len(result["missing"])
        return f"当前表共 {result['rows']} 条记录、{count} 列，缺失 {sum(result['missing'].values())} 个单元格。"
    if tool == "split":
        return (f"按标签分层划分，训练集 {result['train_rows']} 条，测试集 {result['test_rows']} 条。"
                f"测试集中与训练集完全相同的记录有 {result['overlap_rows']} 条。")


    if tool == "rfecv":
        if not result["cv_accuracy"]:
            return "只有一个输入特征，直接保留，未执行 RFECV。"
        return (f"RFECV 在训练集选出 {len(result['selected'])} 个特征，"
                f"交叉验证平均准确率为 {max(result['cv_accuracy']):.2%}。")


    if tool == "train":
        best = result["best_params"]
        return (f"XGBoost 在训练集用 {result['folds']} 折交叉验证比较了 {result['candidates']} 组参数，"
                f"最优组合为 {best['n_estimators']} 棵树、最大深度 {best['max_depth']}、"
                f"学习率 {best['learning_rate']}。")


    if tool == "report":
        report = result["report"]
        recalls = [report[str(i)]["recall"] for i in range(len(result["classes"]))]
        lowest = min(recalls)
        codes = "、".join(str(i) for i, recall in enumerate(recalls) if recall == lowest)
        return (f"测试集 {sum(map(sum, result['matrix']))} 条记录，准确率 {report['accuracy']:.2%}。"
                f"编码类别 {codes} 召回率最低，为 {lowest:.2%}。")
    if tool == "confusion":
        count, actual, predicted = max((n, i, j) for i, row in enumerate(result["matrix"])
                                       for j, n in enumerate(row) if i != j)
        if not count:
            return "测试集混淆矩阵中没有误判记录。"
        return f"按误判条数统计，真实编码 {actual} 被判为 {predicted} 的记录最多，共 {count} 条。"


    if tool == "roc":
        scores = result["auc"]
        details = "、".join(f"编码 {k} 为 {v:.4f}" for k, v in scores.items() if k != "macro")
        return f"测试集各类 AUC 中，{details}。插值后宏平均 ROC 的 AUC 为 {scores['macro']:.4f}。"


    if tool == "shap":
        return (f"全表各类平均绝对 SHAP 值之和最高的特征为「{result['leading_feature']}」。"
                f"瀑布图解释原表第 {result['sample_position']} 条记录的模型原始分数，不能据此推断因果。")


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


def run(request, state, job):
    job.emit("planning")
    target = request.target or state.target
    if target and target not in state.frame:
        raise HTTPException(422, "找不到目标列，请核对当前表的列名。")
    tools, params = plan(request, state, target)
    if not target and tools != ["inspect"]:
        raise HTTPException(422, "请先通过 target 指定当前表的目标列。")
    position = request.sample_position
    match = re.search(r"第\s*(\d+)\s*(?:个|条|行)", request.question)
    if position is None and match and "shap" in tools:
        position = int(match.group(1))
    if "shap" in tools and position is not None and not 1 <= position <= len(state.frame):
        raise HTTPException(422, "样本位置超出当前表，请从第 1 条记录开始计数。")
    state.configure(target, params)
    if "shap" in tools and position is not None and position != state.sample_position:
        old = state.results.pop("shap", {})
        for plot in old.get("artifacts", []):
            state.artifacts.pop(plot["artifact_id"], None)
        state.sample_position = position
    job.emit("plan", tools=tools, parameters=params.model_dump(), target=target,
             sample_position=state.sample_position)
    steps = expand(tools)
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
            raise HTTPException(422, f"{step} 失败，请检查数值特征、缺失值、离散标签和每类样本量是否满足折数。") from None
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
