"""Alias-only model context and local result substitution."""
import base64
import json
import re
from secrets import token_urlsafe
from time import monotonic
from math import isclose

from fastapi import HTTPException
from pandas.api.types import is_numeric_dtype

from sandbox import isolated

INTENT = re.compile(r"均值|平均|分组|求和|合计|总和|总计|中位数|最大值|最小值|标准差|计数|"
                    r"直方图|分布图|柱状图|散点图|箱线图|饼图|相关性|相关系数|排序|频数|"
                    r"大于等于|小于等于|大于|小于|高于|低于|不超过|不少于|超过|等于|[<>=]|groupby|mean|sum|histogram", re.I)
WORDS = INTENT.pattern + r"|按|每个|分别|各|筛选|过滤|保留|统计|数量|多少|行数|绘制|画|分布|折线图|条形图|降序|升序|并且|或者|去重|缺失|前|后|蓝色|红色|绿色|横向|竖向|网格|透明度|分箱|宽度|大小|虚线|频率|占比|改为|换成"
GENERATE = """仅返回 Python 源码，不要代码围栏。按任务摘要及字段代号分析 df，V 开头的值代号是已绑定变量。
必须赋值 result 为标量、Series 或 DataFrame，同时 print(result)。画图也返回相关统计，如 describe()。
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
CONCLUDE = """根据任务和实际结果结构，用简短中文 Markdown 写结论，包含小标题和列表。
只引用给出的占位符，**{{first}}** 是首行最后一格，{{rows}} 是结果行数，{{cols}} 是结果列数。
多行只描述首行示例，不能当作整体结果。不编造数值、趋势或原因。空结果只说明无记录。"""


def scan(question, frame, vocabulary):
    names = {str(c): c for c in frame if str(c) in question and str(c)}
    pattern = "|".join(map(re.escape, sorted(names, key=len, reverse=True))) or "(?!)"
    quotes = {"「": "」", "‘": "’", "“": "”", "'": "'", '"': '"', "《": "》"}
    quoted = "|".join(f"{left}[^{right}]*{right}" for left, right in quotes.items())
    pattern = rf"({pattern})|({quoted})|(-?\d+(?:\.\d+)?)|(?i:{vocabulary})"
    matches = list(re.finditer(pattern, question))
    # Reject unmatched delimiters instead of tokenizing pieces of private text.
    end = 0
    for match in matches:
        if any(q in question[end:match.start()] for q in quotes):
            raise HTTPException(422, "请用成对引号标注文本筛选值。")
        if match.lastindex is None and (match[0] in ("等于", "大于", "小于", "高于", "低于", "超过",
                                                       "不少于", "不超过", "大于等于", "小于等于")
                                        or match[0] in "=<>" and not (
                                            match[0] == "=" and not any(
                                                question[:match.start()].rstrip().endswith(n) for n in names)
                                            and re.search(
                                                r"(?:目标列|目标变量|标签列)\s*$", question[:match.start()]))):
            operand = question[match.end():].lstrip("= ").strip()
            if not operand.startswith(tuple(quotes)) and not re.match(r"-?\d+(?:\.\d+)?", operand):
                raise HTTPException(422, "文本筛选值请使用成对引号，例如等于“甲”。")
        end = match.end()
    if any(q in question[end:] for q in quotes):
        raise HTTPException(422, "请用成对引号标注文本筛选值。")
    return names, matches


def projection(question, frame):
    names, matches = scan(question, frame, WORDS)
    if not names or len(names) > 30:
        raise HTTPException(422, "请在问题中写出当前表的完整字段名，最多 30 列。")
    tokens, fields, values = [], {}, {}
    for match in matches:
        name, literal, number = match.groups()
        if literal is not None:
            literal = literal[1:-1]
        after_operator = tokens and tokens[-1] in (
            "等于", "=", "大于", "小于", "超过", ">", "<", "高于", "低于",
            "不少于", "不超过", "大于等于", "小于等于")
        if name or (literal in names and names[literal] not in fields and not after_operator):
            tokens.append(fields.setdefault(names[name or literal], f"C{len(fields)}"))
        elif literal is not None or number:
            alias = f"V{len(values)}"
            values[alias] = literal if literal is not None else float(number) if "." in number else int(number)
            tokens.append(alias)
        else:
            tokens.append(match[0])
    if not fields:
        raise HTTPException(422, "请直接写字段名，仅给文本筛选值加引号。")
    local = frame[list(fields)].rename(columns=fields)
    context = {"任务摘要": " ".join(tokens),
               "字段": {c: "数值" if is_numeric_dtype(local[c]) else "文本" for c in local},
               "参数": {k: "文本" if isinstance(v, str) else "数值" for k, v in values.items()}}
    return local, values, context, {v: str(k) for k, v in fields.items()}


CHART = re.compile("直方图|分布图|柱状图|散点图|箱线图|饼图|折线图|条形图|histogram", re.I)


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
    return values, {**previous, "任务摘要": summary}, aliases


def check_filtered_mean(summary, frame, values, table):
    """Independently check the simple equality-filtered mean on this machine."""
    match = re.fullmatch(r"(?:筛选 |过滤 )?(C\d+) (?:等于|=) (V\d+) (C\d+) (?:均值|平均|mean)", summary)
    if not match or not is_numeric_dtype(frame[match[3]]):
        return None
    expected = frame.loc[frame[match[1]] == values[match[2]], match[3]].mean()
    rows = table["data"]
    if len(rows) == 1 and len(rows[0]) == 1:
        value = rows[0][0]
        if value is None and expected != expected:
            return None
        if type(value) in (int, float) and isclose(value, expected, abs_tol=1e-9):
            return None
    return "FilteredMeanMismatch"


def analyze(request, state, job, complete, check, follow=False):
    if follow:
        values, context, aliases = follow_up(request.question, state.memory)
        names = {str(c): c for c in state.frame}
        frame = state.frame[[names[n] for n in aliases.values()]].copy()
        frame.columns = list(aliases)
    else:
        frame, values, context, aliases = projection(request.question, state.frame)
    memory = values, context.copy(), aliases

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
        error = result.get("error") or check_filtered_mean(
            context["任务摘要"], frame, values, result["table"])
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
        slots["first"] = table["data"][0][-1]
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
