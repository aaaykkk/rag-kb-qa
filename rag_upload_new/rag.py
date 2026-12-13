"""RAG 核心：切分 -> 向量化 -> 入库 -> 检索 -> 生成。

这一层不依赖 FastAPI，可以被 CLI、脚本或接口复用。
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb.config
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

SYSTEM_PROMPT = (
    "你是一个严谨的知识库问答助手。\n"
    "规则：\n"
    "1. 只能依据【资料】中的内容回答，不要使用资料之外的知识。\n"
    "2. 如果资料中没有相关信息，直接回答“资料中未提及这个问题”，不要猜测。\n"
    "3. 回答用中文，先给结论，再给依据，尽量控制在 200 字以内。\n\n"
    "【资料】\n{context}"
)

PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", "{question}")]
)

SUPPORTED_SUFFIXES = {".md", ".txt", ".json", ".py", ".csv"}


def _embeddings() -> OpenAIEmbeddings:
    """百炼的 embedding 接口单次最多 10 条，所以 chunk_size 必须调小。"""
    return OpenAIEmbeddings(
        model=config.EMBED_MODEL,
        api_key=config.DASHSCOPE_API_KEY,
        base_url=config.BASE_URL,
        check_embedding_ctx_length=False,  # 非 OpenAI 官方接口必须关掉，否则会走 tiktoken
        chunk_size=10,
    )


def _chat_model() -> ChatOpenAI:
    return ChatOpenAI(
        model=config.CHAT_MODEL,
        api_key=config.DASHSCOPE_API_KEY,
        base_url=config.BASE_URL,
        temperature=0,
        timeout=60,
    )


@lru_cache(maxsize=1)
def get_store() -> Chroma:
    """整个进程只建一个向量库连接，避免每次请求重复初始化。"""
    config.require_key()
    config.PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=config.COLLECTION,
        embedding_function=_embeddings(),
        persist_directory=str(config.PERSIST_DIR),
        collection_metadata={"hnsw:space": "cosine"},
        # 关掉匿名遥测：否则每次启动都会打几条 posthog 报错刷屏
        client_settings=chromadb.config.Settings(anonymized_telemetry=False),
    )


def split_documents(text: str, source: str) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )
    chunks = [c for c in splitter.split_text(text) if c.strip()]
    docs: list[Document] = []
    for index, chunk in enumerate(chunks):
        # 用内容哈希做 id：同一段文本重复入库不会产生重复记录
        digest = hashlib.sha1(f"{source}:{index}:{chunk}".encode("utf-8")).hexdigest()
        docs.append(
            Document(
                page_content=chunk,
                metadata={"source": source, "chunk": index, "id": digest},
            )
        )
    return docs


def _existing_ids(store: Chroma, ids: list[str]) -> set[str]:
    try:
        return set(store.get(ids=ids).get("ids", []))
    except Exception:
        return set()


def ingest_text(store: Chroma, text: str, source: str) -> int:
    """把一段文本切分后写入向量库，返回实际新增的块数。"""
    docs = split_documents(text, source)
    if not docs:
        return 0
    ids = [doc.metadata["id"] for doc in docs]
    skip = _existing_ids(store, ids)
    fresh = [doc for doc in docs if doc.metadata["id"] not in skip]
    if not fresh:
        return 0
    store.add_documents(fresh, ids=[doc.metadata["id"] for doc in fresh])
    return len(fresh)


def ingest_dir(store: Chroma, directory: Path | str) -> tuple[int, list[str]]:
    """批量导入一个目录下的文本文件，返回 (新增块数, 处理过的文件列表)。"""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"目录不存在：{root}")

    total, files = 0, []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="ignore")
            added = ingest_text(store, text, str(path.relative_to(root)))
            total += added
            files.append(f"{path.relative_to(root)}（{added} 块）")
    return total, files


def count_chunks(store: Chroma) -> int:
    try:
        return len(store.get().get("ids", []))
    except Exception:
        return 0


def answer_with_context(question: str, context: str) -> dict[str, Any]:
    """给定上下文直接生成回答，不经过检索。

    评测里的 oracle 组走这里：把金标文档直接塞进来，用来区分
    「检索没找对」和「找到了但没答对」。
    """
    messages = PROMPT.format_messages(context=context, question=question)
    reply = _chat_model().invoke(messages)
    return {"answer": reply.content, "sources": []}


def answer(store: Chroma, question: str, top_k: int | None = None) -> dict[str, Any]:
    """检索相关片段，拼进 prompt 后交给大模型生成回答。"""
    if count_chunks(store) == 0:
        return {
            "answer": "知识库还是空的，请先运行 `python ingest.py` 导入文档。",
            "sources": [],
        }

    hits = store.similarity_search_with_score(question, k=top_k or config.TOP_K)
    if not hits:
        return {"answer": "资料中未提及这个问题。", "sources": []}

    context_parts, sources = [], []
    for doc, distance in hits:
        similarity = max(0.0, 1.0 - float(distance))  # cosine 距离转相似度
        context_parts.append(f"[{doc.metadata.get('source', 'unknown')}]\n{doc.page_content}")
        sources.append(
            {
                "source": doc.metadata.get("source", "unknown"),
                "chunk": doc.metadata.get("chunk", -1),
                "score": round(similarity, 4),
                "snippet": doc.page_content[:120].replace("\n", " "),
            }
        )

    result = answer_with_context(question, "\n\n".join(context_parts))
    result["sources"] = sources
    return result