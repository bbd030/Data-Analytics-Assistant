from io import BytesIO
from pathlib import Path
import json
import zipfile

import pandas as pd
from fastapi import FastAPI, Form, HTTPException, UploadFile, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from model_check import Config, check
from agent import artifact, ask, progress, sessions, memories
from ml_engine.tables import TableFormatError, check_header, read_csv

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.post("/api/ask")(ask)
app.post("/api/memory")(memories)
app.post("/api/progress")(progress)
app.post("/api/artifact")(artifact)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
web = Path(__file__).parent / "web"
app.mount("/web", StaticFiles(directory=web))
LIMIT = 25 * 1024**2


@app.middleware("http")
async def local_only(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method == "POST" and origin and origin != str(request.base_url).rstrip("/"):
        return JSONResponse({"detail": "仅允许本机页面提交。"}, 403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'"
    return response


@app.exception_handler(RequestValidationError)
async def invalid_input(request, exc):
    return JSONResponse({"detail": "输入不完整，请检查配置或上传文件。"}, 422)


@app.get("/")
def home():
    return FileResponse(web / "index.html")


@app.post("/api/test")
def test_connection(config: Config):
    try:
        return {"reply": check(config)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@app.get("/example.xlsx")
def example():
    out = BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        pd.DataFrame({"记录编号": [f"R{i:03}" for i in range(1, 9)],
                      "科室": ["内科", "外科", "内科", "儿科", "外科", "内科", "儿科", "外科"],
                      "年龄（岁）": [31, 48, None, 9, 52, 42, 12, 30],
                      "候诊时间（分钟）": [8, 12, 6, 0, 16, 11, 9, 18]}).to_excel(
                          writer, sheet_name="门诊记录", index=False)
        pd.DataFrame({"日期": ["周一", "周二", "周三"], "接诊量": [28, 34, 31]}).to_excel(
            writer, sheet_name="每日汇总", index=False)
    return Response(out.getvalue(), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def read_table(raw, ext, sheet):
    if ext == ".csv":
        if sheet and sheet != "CSV":
            raise HTTPException(400, "CSV 文件没有其他工作表。")
        if b"\x00" in raw:
            raise ValueError()
        for encoding in ("utf-8-sig", "gb18030"):
            try:
                return read_csv(BytesIO(raw), encoding), ["CSV"], "CSV"
            except UnicodeDecodeError:
                continue
        raise HTTPException(400, "无法识别编码，请另存为 UTF-8 CSV。")
    if ext == ".xlsx":
        with zipfile.ZipFile(BytesIO(raw)) as archive:
            if sum(i.file_size for i in archive.infolist()) > 150 * 1024**2:
                raise HTTPException(413, "解压后工作簿过大，请拆分后上传。")
    with pd.ExcelFile(BytesIO(raw), engine="openpyxl" if ext == ".xlsx" else "xlrd") as book:
        names = book.sheet_names
        selected = sheet or names[0]
        if selected not in names:
            raise HTTPException(400, "找不到所选工作表，请重新选择。")
        check_header(pd.read_excel(book, sheet_name=selected, header=None, nrows=1, keep_default_na=False))
        return pd.read_excel(book, sheet_name=selected, keep_default_na=False, na_values=[""]), names, selected


def records(df):
    return json.loads(df.to_json(orient="records", date_format="iso", double_precision=15))


def profile(file, sheet=None, session_id=None):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in (".csv", ".xlsx", ".xls"):
        raise HTTPException(400, "请选择 CSV、XLSX 或 XLS 文件。")
    raw = file.file.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise HTTPException(413, "文件超过 25 MB，请先拆分。")
    try:
        df, names, selected = read_table(raw, ext, sheet)
    except TableFormatError as exc:
        raise HTTPException(400, str(exc)) from None
    except pd.errors.EmptyDataError:
        raise HTTPException(400, "空表，没有可分析的记录。") from None
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "读取失败，请检查文件格式、分隔符以及是否加密。") from None
    df.columns = df.columns.map(str)
    if not df.columns.is_unique:
        raise HTTPException(400, "字段名称重复，请调整表头后重试。")
    numeric = df.select_dtypes(include="number")
    stats = []
    if not numeric.empty:
        summary = numeric.describe().T
        summary.insert(0, "字段", summary.index)
        stats = records(summary)
    result = {"sheets": names, "sheet": selected, "rows": len(df), "cols": len(df.columns),
            "fields": [{"name": col, "type": str(df[col].dtype), "missing": int(df[col].isna().sum())}
                       for col in df.columns],
            "preview": records(df.head(5)), "stats": stats,
            "warning": "空表，没有可分析的记录。请切换工作表或更换文件。" if df.empty else ""}
    result["session_id"] = sessions.replace(session_id, df)
    return result


@app.post("/api/upload")
def upload(file: UploadFile, session_id: str | None = Form(None)):
    return profile(file, session_id=session_id)


@app.post("/api/sheet")
def select_sheet(file: UploadFile, sheet: str = Form(...), session_id: str | None = Form(None)):
    return profile(file, sheet, session_id)
