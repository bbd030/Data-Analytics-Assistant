"""Optional four-call verification. No live endpoint is contacted without --live."""
import argparse
from datetime import datetime
from getpass import getpass
import json
from pathlib import Path

from general import CONCLUDE
from model_check import Config, complete

PREVIOUS = """根据任务和实际结果结构，用简短中文 Markdown 写结论，包含小标题和列表。
只引用给出的占位符，**{{first}}** 是预览首行末格，{{rows}} 是结果行数，{{cols}} 是结果列数。
多行只描述首行示例，不能当作整体结果。不编造数值、趋势或原因。空结果只说明无记录。"""


def cases():
    shape = json.dumps({"任务摘要":"按 C0 分组 C1 求和","结果结构":"多行","含图":False,
                        "占位符":["{{rows}}","{{cols}}","{{first}}"]},ensure_ascii=False)
    def user(s):
        return {"role":"user","content":s}
    return {
        "connection":[user("请只回复：连接成功")],
        "supplementary_baseline":[user("一份虚构的文具销售表有类别和金额两列，未提供行数据。各类别的金额合计是多少？")],
        "before":[{"role":"system","content":PREVIOUS},user(shape)],
        "after":[{"role":"system","content":CONCLUDE},user(shape)]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live",action="store_true",help="向手动提供的服务发出四次可能收费的合成请求")
    args = parser.parse_args()
    if not args.live:
        print("仅预览，不联网。",json.dumps(cases(),ensure_ascii=False,indent=2))
        return
    config = Config(base_url=input("base_url > "),model=input("model > "),api_key=getpass("新密钥（不回显）> "))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = Path("data")/f"verification-{stamp}.jsonl"
    path.parent.mkdir(exist_ok=True)
    with path.open("x",encoding="utf8") as file:
        for name,messages in cases().items():
            reply = complete(config,messages)
            file.write(json.dumps(dict(time=datetime.now().isoformat(),case=name,model=config.model,
                                       messages=messages,reply=reply),ensure_ascii=False)+"\n")
            file.flush()
            print(name,reply)
    print("本机记录",path)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc))
