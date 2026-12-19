"""Loopback-only Milvus REST index of generic workflow templates, never user data."""
from functools import lru_cache
from hashlib import sha256
from threading import Lock
import sys

import httpx
import numpy as np

from memory_store import ROOT

COLLECTION = "analytics_bge_zh_v15_q8"
LOCK = Lock()


@lru_cache(maxsize=1)
def encoder():
    model = ROOT/"bge"/"model.onnx"
    tokenizer = model.with_name("tokenizer.json")
    for path, digest in [(model,"15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc"),
                         (tokenizer,"48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26")]:
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("BGE 文件校验失败")
    sys.path.append(str(ROOT/"packages"))
    import onnxruntime as rt
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer))
    tok.enable_truncation(max_length=256)
    options = rt.SessionOptions()
    options.intra_op_num_threads = 2
    return tok, rt.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])


def embed(text):
    tok, session = encoder()
    seq = tok.encode(text)
    inputs = dict(input_ids=seq.ids, attention_mask=seq.attention_mask, token_type_ids=seq.type_ids)
    x = session.run(None,{i.name:np.array([inputs[i.name]],dtype=np.int64) for i in session.get_inputs()})[0]
    v = x[0,0] if x.ndim == 3 else x[0]
    return (v/np.linalg.norm(v)).tolist()


def search(query, items):
    flows = {int(sha256(i["key"].encode()).hexdigest()[:12],16):i
             for i in items if i["key"].startswith("flow:")}
    if not flows:
        return [],"尚未确认流程"
    with LOCK, httpx.Client(base_url="http://127.0.0.1:19731/v2/vectordb/",trust_env=False,timeout=8) as client:
        def post(route, **body):
            result = client.post(route,json=dict(collectionName=COLLECTION,**body)).raise_for_status().json()
            if result.get("code") != 0:
                raise RuntimeError(result.get("message"))
            return result["data"]
        try:
            q = embed(query)
            docs = [dict(id=k,vector=embed("分类分析流程 "+i["label"])) for k,i in flows.items()]
        except (ImportError,OSError,ValueError,RuntimeError):
            return [],"本地 BGE 不可用，请核对模型和依赖"
        try:
            if not post("collections/has")["has"]:
                post("collections/create",dimension=len(q),metricType="COSINE",autoId=False)
            ids = "id in ["+",".join(map(str,flows))+"]"
            known = post("entities/query",filter=ids,outputFields=["id"],consistencyLevel="Strong")
            missing = [d for d in docs if d["id"] not in {int(i["id"]) for i in known}]
            if missing:
                post("entities/upsert",data=missing)
            hits = post("entities/search",data=[q],filter=ids,limit=3,consistencyLevel="Strong")
            scores = [(int(h["id"]),float(h["distance"])) for h in hits]
            source = "BGE · Milvus"
        except (httpx.HTTPError,KeyError,ValueError,RuntimeError):
            scores = sorted(((d["id"],float(np.dot(q,d["vector"]))) for d in docs),
                            key=lambda x:-x[1])[:3]
            source = "BGE · 本机余弦检索（Milvus 不可用）"
        return [dict(**flows[k],score=round(score,4)) for k,score in scores if k in flows and score>=.45],source

