"""Container entry script. Never import or run on the application host."""
import sys
if sys.platform != "linux" or not sys.flags.isolated:
    raise SystemExit(1)
sys.path.insert(0, "/opt/libs")
import ast
import base64
import io
import json
import signal
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

signal.alarm(10)
allowed = (ast.Module, ast.Assign, ast.Expr, ast.Name, ast.Load, ast.Store, ast.Call,
           ast.Attribute, ast.Subscript, ast.Constant, ast.List, ast.Tuple, ast.Dict,
           ast.keyword, ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.Gt, ast.LtE, ast.GtE,
           ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.BitAnd, ast.BitOr,
           ast.UnaryOp, ast.USub, ast.Invert, ast.Slice)
methods = set("""groupby mean sum min max nunique median std var quantile count size agg
    value_counts reset_index sort_values sort_index head tail dropna fillna isna notna isin
    between round abs corr describe rename loc iloc index values columns shape to_frame
    hist scatter bar barh plot boxplot pie title xlabel ylabel legend grid tight_layout
    figure xticks yticks DataFrame Series sqrt log where""".split())
calls = dict(len=len, round=round, abs=abs, sum=sum, min=min, max=max)
output = io.StringIO()
aggregations = {"mean", "sum", "min", "max", "nunique", "median", "std", "var", "count", "size"}


def safe_aggregation(node):
    # pandas also accepts method names as strings. Only permit literal reducers.
    if isinstance(node, ast.Constant):
        return node.value in aggregations
    if isinstance(node, (ast.List, ast.Tuple)):
        return all(safe_aggregation(item) for item in node.elts)
    if isinstance(node, ast.Dict):
        return all(safe_aggregation(item) for item in node.values)
    return False


def display(*args):
    if output.tell() < 4096:
        output.write((" ".join(map(str, args)) + "\n")[:4096-output.tell()])


def analyze(payload):
    tree = ast.parse(payload["code"])
    safe_calls = {call.func for call in ast.walk(tree) if isinstance(call, ast.Call)
                  and isinstance(call.func, ast.Attribute) and call.func.attr == "agg"
                  and len(call.args) == 1 and not call.keywords and safe_aggregation(call.args[0])}
    for node in ast.walk(tree):
        if (not isinstance(node, allowed)
                or isinstance(node, ast.Attribute) and node.attr not in methods
                or isinstance(node, ast.Attribute) and node.attr == "agg" and node not in safe_calls
                or isinstance(node, ast.Name) and node.id.startswith("_")
                or isinstance(node, ast.keyword) and (not node.arg or node.arg.startswith("_"))
                or isinstance(node, ast.Call) and not (isinstance(node.func, ast.Attribute)
                    or isinstance(node.func, ast.Name) and node.func.id in {*calls, "print"})):
            return {"blocked": True}
    df = pd.DataFrame(payload["data"])
    env = dict(df=df, pd=pd, np=np, plt=plt, print=display, __builtins__=calls, **payload["values"])
    exec(compile(tree, "<analysis>", "exec"), env)
    if plt.get_fignums() and ("result" not in env or env["result"] is None or not (
            isinstance(env["result"], (pd.Series, pd.DataFrame)) or pd.api.types.is_scalar(env["result"]))):
        return {"error": "PlotResultError"}
    result = env["result"]
    if isinstance(result, pd.Series):
        result = result.reset_index(allow_duplicates=True)
    elif not isinstance(result, pd.DataFrame):
        result = pd.DataFrame({"结果": [result]})
    elif any(name is not None for name in result.index.names) or not result.index.equals(pd.RangeIndex(len(result))):
        # Group keys and correlation labels are part of the answer.
        result = result.reset_index(allow_duplicates=True)
    preview = result.iloc[:50, :15]
    cells = preview.astype(object).where(preview.notna(), None)
    table = {"columns": [str(col) for col in preview.columns], "data": cells.values.tolist()}
    if len(json.dumps(table, allow_nan=False)) > 64000:
        return {"blocked": True}
    charts = {}
    if plt.get_fignums():
        for ext in ("png", "pdf"):
            buf = io.BytesIO()
            plt.savefig(buf, format=ext, dpi=110)
            if buf.tell() > 1000000:
                return {"blocked": True}
            charts[ext] = base64.b64encode(buf.getvalue()).decode()
    return dict(table=table, shape=result.shape, charts=charts)


try:
    response = analyze(json.load(sys.stdin))
except Exception as exc:
    response = {"error": type(exc).__name__}
print(json.dumps(dict(response, stdout=output.getvalue()), allow_nan=False))
