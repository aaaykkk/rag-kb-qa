"""集中管理配置。所有可变项都从环境变量读，代码里不出现密钥。"""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# chromadb 的匿名遥测在新版 posthog 上会报错刷屏，这里静音（不影响功能）
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# --- 模型服务（阿里云百炼 DashScope 的 OpenAI 兼容接口）---
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()
BASE_URL = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen-plus")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-v3")

# --- 向量库 ---
PERSIST_DIR = Path(os.getenv("CHROMA_DIR", str(BASE_DIR / "chroma_db")))
COLLECTION = os.getenv("COLLECTION", "private_kb")

# --- 切分与检索 ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))
TOP_K = int(os.getenv("TOP_K", "4"))

DOCS_DIR = BASE_DIR / "data" / "docs"


def require_key() -> None:
    """没有 key 时给出人能看懂的报错，而不是让请求在深处失败。"""
    if not DASHSCOPE_API_KEY:
        raise RuntimeError(
            "未检测到 DASHSCOPE_API_KEY。请把 .env.example 复制为 .env，"
            "填入百炼控制台申请的 API Key 后再启动。"
        )
