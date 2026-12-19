"""Alias-only model context and local result substitution."""
import base64
import json
import re
from secrets import token_urlsafe
from time import monotonic
from math import isclose, isfinite

from fastapi import HTTPException
from pandas import isna
from pandas.api.types import is_numeric_dtype

from sandbox import isolated

COMPARISONS = {
    "等于": ("等于", "为", "是", "=", "==", "＝"),
    "不等于": ("不等于", "不为", "不是", "!=", "≠", "<>"),
    "大于": ("大于", "高于", "超过", ">"),
    "小于": ("小于", "低于", "少于", "<"),
    "大于等于": ("大于等于", "大于或等于", "不少于", "不小于", "不低于", ">=", "≥"),
    "小于等于": ("小于等于", "小于或等于", "不超过", "不大于", "不高于", "<=", "≤"),
}
OPERATORS = {word: op for op, words in COMPARISONS.items() for word in words}
NORMALIZED = {**OPERATORS, "且": "并且", "或": "或者"}
# Longest match first so negations and multi-character operators stay intact.
COMPARISON = "|".join(map(re.escape, sorted(OPERATORS, key=len, reverse=True)))
QUOTES = {"「": "」", "‘": "’", "“": "”", "'": "'", '"': '"', "《": "》"}
MARKS = set(QUOTES) | set(QUOTES.values())
QUOTED = "|".join(f"{left}[^{left}{right}]*{right}" for left, right in QUOTES.items())
NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
OPERAND = re.compile(rf"(?:{QUOTED})|({NUMBER})(?:元|岁|个|条|天|年|小时|分钟|秒|次|分(?!层|组|布|析|类|成)|折|%|％)?")
VALUE_END = re.compile(
    rf"$|\.$|[\s，。；、,;!?！？)）]|的|且|并|或|后|时|再|及|以上|以下|之间|求|计算|统计|按|均值|平均|画|绘制|{COMPARISON}")
INTENT = re.compile(r"均值|平均|分组|求和|合计|总和|总计|中位数|最大值|最小值|标准差|计数|"
                    r"直方图|分布图|柱状图|散点图|箱线图|饼图|相关性|相关系数|排序|频数|"
                    rf"{COMPARISON}|groupby|mean|sum|histogram", re.I)
WORDS = INTENT.pattern + r"|按|每个|分别|各|筛选|过滤|保留|统计|数量|多少|行数|绘制|画|分布|折线图|条形图|降序|升序|并且|或者|且|或|去重|缺失|前|后|蓝色|红色|绿色|横向|竖向|网格|透明度|分箱|宽度|大小|虚线|频率|占比|改为|换成"
GENERATE = """仅返回 Python 源码，不要代码围栏。按任务摘要及字段代号分析 df，V 开头的值代号是已绑定变量。
各数值列均值任务中 df 已只含数值列，请用 result=df.mean() 保留列代号索引。ColumnMeansMismatch 表示应返回每列均值。
必须赋值 result 为标量、Series 或 DataFrame，同时 print(result)。画图也返回相关统计，如 describe()。
绘图和返回统计必须分开。PlotResultError 表示 result 缺失或误用了绘图返回值。
MissingChartError 表示只返回了统计，必须补画所要求的图。禁止把 hist、plot、bar 等绘图调用赋给 result。
例如“画 C0 红色 直方图”应返回以下四行，实际按要求调整列、筛选和颜色：
data = df["C0"].dropna()
result = data.describe()
print(result)
plt.hist(data, color="red")
可用 pd np plt，无导入、循环、文件、网络、反射、函数定义。可用布尔索引、groupby、sum、mean、
median、min、max、std、size、count、value_counts、reset_index、sort_values、head、describe、
corr、plt.hist/scatter/plot/bar/boxplot/pie/title/xlabel/ylabel。图只画一张，不调用 show 或 savefig。
字段是列名字符串，值参数是变量，禁止猜测常量。先过滤后聚合，保留分组键。
单列柱状图可用 value_counts()，分组柱状图用 plt.bar(result.index, result.values)，横向用 plt.barh。
支持 plt.figure、plt.grid、plt.tight_layout。颜色翻译为英语。不要用 astype、tolist、show 或属性访问列。
筛选 C0 等于 V0 C1 均值表示 result = df[df["C0"] == V0]["C1"].mean()，只返回一个数。
FilteredMeanMismatch 表示先筛选行再求均值，禁止用全表均值筛选。
追加描述统计时沿用筛选及分组，对原分析指标列使用 describe()，以描述统计作为新 result。
纠错时保留筛选、统计和绘图要求。KeyError 检查列代号及索引，NameError 检查变量。
如 result = df.groupby('C0')['C1'].sum()。筛选如 df[df['C1'] > V0]。纠错时根据已有代码和异常类型修改。"""
CONCLUDE = """根据任务和实际结果结构，用简短中文 Markdown 写结论，使用 ## 小标题、列表和加粗关键值。
多组指标用 Markdown 表格整理可用的占位符，完整分组数据见本地结果表。不输出代码块。
只引用给出的占位符，**{{first}}** 是预览首行末格，{{rows}} 是结果行数，{{cols}} 是结果列数。
多行只描述首行示例，不能当作整体结果。不编造数值、趋势或原因。空结果只说明无记录。"""


def scan(question, frame, vocabulary):
    names = {str(c): c for c in frame if str(c) in question and str(c)}
    pattern = "|".join(map(re.escape, sorted(names, key=len, reverse=True))) or "(?!)"
    pattern = rf"({pattern})|({QUOTED})|({NUMBER})|(?i:{vocabulary})"
    matches = []
    # Reject unmatched delimiters instead of tokenizing pieces of private text.
    end = 0
    for match in re.finditer(pattern, question):
        gap = question[end:match.start()]
        if MARKS.intersection(gap):
            raise HTTPException(422, "请用成对引号标注文本筛选值。")
        end = match.end()
        if match.lastindex is None and match[0] in OPERATORS:
            operand = question[end:].lstrip()
            prev = matches[-1] if matches else None
            after_column = bool(not gap.strip() and prev and (prev[1] or prev[2] and prev[2][1:-1] in names))
            if not after_column and match[0] in ("为", "是", "=") and re.search(
                    r"(?:目标列|目标变量|标签列)\s*$", question[:match.start()]):
                continue
            if match[0] in ("为", "是", "不是", "不为"):
                # Only interpret copulas immediately after a column as comparisons.
                if not after_column or operand.startswith(("多少", "什么", "否", "几", "哪")):
                    continue
            # Reject a partial match such as 123训练报告 or "甲"训练"报告" before routing.
            value = OPERAND.match(operand)
            if not value or not (VALUE_END.match(operand, value.end())
                                 or operand.startswith(tuple(names), value.end())
                                 or not after_column and operand.startswith(("划分", "分层", "切分"), value.end())):
                raise HTTPException(422, "文本筛选值请使用成对引号，例如等于“甲”。")
            if value[1] and not isfinite(float(value[1])):
                raise HTTPException(422, "筛选数值超出范围。")
        matches.append(match)
    if MARKS.intersection(question[end:]):
        raise HTTPException(422, "请用成对引号标注文本筛选值。")
    return names, matches


def projection(question, frame):
    if re.fullmatch(r"(?:请)?(?:统计|计算|求)?(?:各|每|所有|全部)(?:个)?(?:数值)?列的?(?:平均值|均值)[。？?]?", question.strip()):
        local = frame.select_dtypes(include="number").copy()
        if not 1 <= len(local.columns) <= 30:
            raise HTTPException(422, "各列均值需要 1 至 30 个数值列，请检查类型或指定字段。")
        aliases = {f"C{i}": str(name) for i, name in enumerate(local.columns)}
        local.columns = list(aliases)
        return local, {}, {"任务摘要": "各数值列均值", "字段": dict.fromkeys(aliases, "数值"), "参数": {}}, aliases
    names, matches = scan(question, frame, WORDS)
    if not names or len(names) > 30:
        raise HTTPException(422, "请在问题中写出当前表的完整字段名，最多 30 列。")
    tokens, fields, values = [], {}, {}
    for match in matches:
        name, literal, number = match.groups()
        if literal is not None:
            literal = literal[1:-1]
        after_operator = tokens and tokens[-1] in COMPARISONS
        if name or (literal in names and not after_operator):
            tokens.append(fields.setdefault(names[name or literal], f"C{len(fields)}"))
        elif literal is not None or number:
            alias = f"V{len(values)}"
            if literal is not None:
                values[alias] = literal
            else:
                values[alias] = float(number) if re.search("[.eE]", number) else int(number)
                if question.startswith(("%", "％"), match.end()):
                    values[alias] /= 100
            tokens.append(alias)
        else:
            tokens.append(NORMALIZED.get(match[0], match[0]))
    if not fields:
        raise HTTPException(422, "请直接写字段名，仅给文本筛选值加引号。")
    local = frame[list(fields)].rename(columns=fields)
    if "分布" in tokens and ("画" in tokens or "绘制" in tokens):
        tokens[tokens.index("分布")] = "直方图"
    context = {"任务摘要": " ".join(tokens),
               "字段": {c: "数值" if is_numeric_dtype(local[c]) else "文本" for c in local},
               "参数": {k: "文本" if isinstance(v, str) else "数值" for k, v in values.items()}}
    return local, values, context, {v: str(k) for k, v in fields.items()}


CHART = re.compile("直方图|分布图|柱状图|散点图|箱线图|饼图|折线图|条形图|histogram", re.I)


def regroup(question, frame, memory):
    values, context, aliases = memory
    _, _, group, names = projection(question, frame)
    operation = re.search("均值|平均|求和|合计|中位数|最大值|最小值", context["任务摘要"])
    if (values or len(aliases) != 1 or len(names) != 1 or names == aliases or not operation):
        raise HTTPException(422, "请写出分组字段和统计指标。")
    return {}, {"任务摘要": "按 C0 分组 C1 "+operation[0], "参数": {},
                "字段":{"C0":group["字段"]["C0"],"C1":context["字段"]["C0"]}}, {
                    "C0":names["C0"], "C1":aliases["C0"]}


def follow_up(question, memory):
    """Reuse only the previous successful projection, never a transcript."""
    values, previous, aliases = memory
    summary = previous["任务摘要"]
    chart = CHART.search(question)
    if question.startswith("继续") and "追加描述统计" not in summary:
        summary += " 追加描述统计"
    if chart:
        summary = CHART.sub("", summary)
        summary = " ".join(summary.split()) + " " + chart[0]
    color = re.search("红色|蓝色|绿色", question)
    if color:
        summary = re.sub("红色|蓝色|绿色", "", summary).strip()+" "+color[0]
    return values, {**previous, "任务摘要": summary}, aliases


def check_filtered_mean(summary, frame, values, table):
    """Independently check simple equality and inequality means on this machine."""
    match = re.fullmatch(r"(?:筛选 |过滤 )?(C\d+) (等于|不等于|=) (V\d+) (C\d+) (?:均值|平均|mean)", summary)
    if not match or not is_numeric_dtype(frame[match[4]]):
        return None
    mask = frame[match[1]] == values[match[3]]
    expected = frame.loc[~mask if match[2] == "不等于" else mask, match[4]].mean()
    rows = table["data"]
    if len(rows) == 1 and len(rows[0]) == 1:
        value = rows[0][0]
        if isna(expected):
            return None if value is None else "FilteredMeanMismatch"
        if type(value) in (int, float) and isclose(value, expected, rel_tol=1e-12):
            return None
    return "FilteredMeanMismatch"


def analyze(request, state, job, complete, check, follow=None, color=None, used=None):
    if follow:
        values, context, aliases = follow_up(request.question, follow)
        names = {str(c): c for c in state.frame}
        frame = state.frame[[names[n] for n in aliases.values()]].copy()
        frame.columns = list(aliases)
    else:
        frame, values, context, aliases = projection(request.question, state.frame)
    memory = values, context.copy(), aliases
    if color and CHART.search(context["任务摘要"]) and not re.search("红色|蓝色|绿色",context["任务摘要"]):
        context["任务摘要"] += " "+color
        used.append("长期偏好 · 图表颜色 "+color)

    def chat(prompt, body):
        check()
        try:
            return complete(request.config, [{"role": "system", "content": prompt},
                            {"role": "user", "content": json.dumps(body, ensure_ascii=False)}])
        except ValueError as exc:
            raise HTTPException(502, str(exc)) from None

    job.emit("generating", aliases=aliases)
    for attempt in range(1, 5):
        code = chat(GENERATE, context)
        code = re.sub(r"^```(?:python|py)?\s*|\s*```$", "", code, flags=re.I)
        check()
        job.emit("computing", attempt=attempt, source=code[:4000])
        start = monotonic()
        try:
            result = isolated(code, frame, values)
        except HTTPException as exc:
            job.emit("failed", attempt=attempt, error=exc.detail, duration_ms=round((monotonic()-start)*1000))
            raise
        error = result.get("error")
        if not error and CHART.search(context["任务摘要"]) and not result["charts"]:
            error = "MissingChartError"
        if not error:
            error = check_filtered_mean(context["任务摘要"], frame, values, result["table"])
        if not error and context["任务摘要"] == "各数值列均值":
            rows = result["table"]["data"]
            if len(rows) != len(aliases) or any(
                len(row) != 2 or row[0] != key or not (
                    row[1] is None if isna(mean) else
                    type(row[1]) in (int, float) and isclose(row[1], mean, rel_tol=1e-12))
                for row, (key, mean) in zip(rows, frame.mean().items())
            ):
                error = "ColumnMeansMismatch"
            else:
                for row in rows:
                    row[0] = aliases[row[0]]
                result["table"]["columns"] = ["字段", "均值"]
        job.emit("attempt", attempt=attempt, stdout=result["stdout"], error=error,
                 duration_ms=round((monotonic()-start)*1000))
        if not error:
            break
        if attempt == 4:
            raise HTTPException(422, "初次执行及 3 次纠错均失败，请核对字段和分析条件。")
        job.emit("retry", attempt=attempt+1)
        context["纠错"] = {"代码": code, "标准输出": "有输出，内容已隐藏" if result["stdout"] else "无输出",
                           "异常类型": error}
    check()
    table = result["table"]
    table["columns"] = [aliases.get(str(c), str(c)) for c in table["columns"]]
    rows, cols = result["shape"]
    job.emit("concluding", table=table, shape=result["shape"])
    slots = {"rows": rows, "cols": cols}
    if rows and cols:
        first = table["data"][0][-1]
        slots["first"] = "无" if first is None else first
    structure = {"任务摘要": context["任务摘要"], "结果结构": "空" if not rows else "单行" if rows == 1 else "多行",
                 "含图": bool(result["charts"]), "占位符": ["{{"+k+"}}" for k in slots]}
    try:
        template = chat(CONCLUDE, structure)[:2000]
    except HTTPException as exc:
        if exc.status_code != 502:
            raise
        template = "### 本地计算完成\n模型结论生成失败，请查看结果表。"
    if not any("{{"+k+"}}" in template for k in slots):
        template += "\n\n结果共 **{{rows}}** 行。"
    check()
    files = []
    for ext, encoded in result.pop("charts").items():
        key, name = token_urlsafe(), "analysis." + ext
        state.artifacts[key] = (name, base64.b64decode(encoded))
        files.append(dict(name=name, artifact_id=key))
    old = [k for k, (n, _) in state.artifacts.items() if n.startswith("analysis.")]
    for k in old[:-16]:
        del state.artifacts[k]
    result.update(artifacts=files, template=template, slots=slots, aliases=aliases, source=code)
    answer = re.sub(r"\{\{(first|rows|cols)\}\}", lambda m: str(slots.get(m[1], "无")), template)
    state.memory = memory
    return {"answer": answer, "results": {"python": result}}
