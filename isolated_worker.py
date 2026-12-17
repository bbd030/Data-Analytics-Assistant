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


def display(*args):
    if output.tell() < 4096:
        output.write((" ".join(map(str, args)) + "\n")[:4096-output.tell()])


def analyze(payload):
    tree = ast.parse(payload["code"])
    for node in ast.walk(tree):
        if (not isinstance(node, allowed)
                or isinstance(node, ast.Attribute) and node.attr not in methods
                or isinstance(node, ast.Name) and node.id.startswith("_")
                or isinstance(node, ast.keyword) and (not node.arg or node.arg.startswith("_"))
                or isinstance(node, ast.Call) and not (isinstance(node.func, ast.Attribute)
                    or isinstance(node.func, ast.Name) and node.func.id in {*calls, "print"})):
            return {"blocked": True}
    df = pd.DataFrame(payload["data"])
    env = dict(df=df, pd=pd, np=np, plt=plt, print=display, __builtins__=calls, **payload["values"])
    exec(compile(tree, "<analysis>", "exec"), env)
    result = env["result"]
    if isinstance(result, pd.Series):
        result = result.reset_index()
    elif not isinstance(result, pd.DataFrame):
        result = pd.DataFrame({"结果": [result]})
    preview = result.iloc[:50, :15]
    table = json.loads(preview.to_json(orient="split", index=False, date_format="iso"))
    if len(json.dumps(table)) > 64000:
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
