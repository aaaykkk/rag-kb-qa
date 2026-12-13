"""接口冒烟测试：不依赖第三方库，只用标准库。

用法：先启动服务（uvicorn app:app），再另开一个终端运行
    python smoke_test.py
"""

import json
import sys
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"


def request(method: str, path: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload else None
    req = urllib.request.Request(
        BASE + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    try:
        health = request("GET", "/health")
        print("[health]", health)
        if health.get("chunks", 0) == 0:
            print("!! 知识库为空，请先运行 python ingest.py")
            return 1

        result = request("POST", "/chat", {"question": "这个知识库里主要有哪些内容？", "top_k": 3})
        print("[answer]", result.get("answer"))
        print("[sources]", json.dumps(result.get("sources"), ensure_ascii=False, indent=2))
        return 0
    except urllib.error.URLError as exc:
        print(f"连接失败，确认服务已启动：{exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
