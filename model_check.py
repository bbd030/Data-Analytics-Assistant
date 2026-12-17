"""网页和命令行共用的最小对话测试。"""
from getpass import getpass
from urllib.parse import urlsplit
import httpx
from pydantic import BaseModel, SecretStr


class Config(BaseModel):
    base_url: str
    api_key: SecretStr
    model: str


def complete(config: Config, messages):
    base = config.base_url.strip().rstrip("/")
    key = config.api_key.get_secret_value().strip()
    model = config.model.strip()
    if not base or not key or not model:
        raise ValueError("请填写服务地址、密钥和模型名称。")
    try:
        url = urlsplit(base)
        _ = url.port
    except ValueError:
        raise ValueError("请检查服务地址和端口。") from None
    local = url.hostname in ("localhost", "127.0.0.1", "::1")
    if (not url.hostname or url.username is not None or url.query or url.fragment
            or "\\" in base or any(c.isspace() for c in base)
            or not (url.scheme == "https" or (local and url.scheme == "http"))):
        raise ValueError("请使用 HTTPS 服务地址，只有本机服务可用 HTTP。地址中请勿带密钥或查询参数。")
    if not key.isascii() or any(not 33 <= ord(c) <= 126 for c in key):
        raise ValueError("请检查密钥中是否有空格或无效字符。")
    endpoint = base if url.path.endswith("/chat/completions") else base + "/chat/completions"
    try:
        response = httpx.post(endpoint, headers={"Authorization": "Bearer " + key},
                              json={"model": model, "messages": messages},
                              timeout=25, follow_redirects=False, trust_env=False)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        reason = {401: "密钥无效", 403: "没有访问权限", 404: "请检查地址和模型名称",
                  429: "请求受限，请检查额度或稍后重试"}.get(status, "请检查服务地址和模型配置")
        raise ValueError(f"HTTP {status}，{reason}。") from None
    except httpx.TimeoutException:
        raise ValueError("连接超时，请检查网络和服务状态。") from None
    except (httpx.HTTPError, httpx.InvalidURL):
        raise ValueError("无法连接，请检查网络、服务地址和证书。") from None
    except (ValueError, KeyError, IndexError, TypeError):
        raise ValueError("服务未返回有效的 Chat Completions 文本。") from None
    if key in content:
        raise ValueError("模型回复包含密钥，已拦截。")
    return content.strip()


def check(config: Config):
    reply = complete(config, [{"role": "user", "content": "请只回复：连接成功"}])
    return reply.replace(config.api_key.get_secret_value().strip(), "[已隐藏]")[:160]


if __name__ == "__main__":
    try:
        data = Config(base_url=input("base_url > "), model=input("model > "),
                      api_key=getpass("api_key（输入不回显）> "))
        print("模型回复", check(data))
    except ValueError as exc:
        raise SystemExit(str(exc))
