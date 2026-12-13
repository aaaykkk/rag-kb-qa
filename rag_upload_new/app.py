"""FastAPI 服务层：把 rag.py 的能力包成 HTTP 接口。

设计原则：这一层只做参数校验、调用和异常转换，业务逻辑一律留在 rag.py，
这样以后换 Web 框架或接其他调用方都不用动核心代码。
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import config
import rag

app = FastAPI(
    title="RAG 私有知识库问答服务",
    description="基于 DashScope（Qwen）+ ChromaDB 的检索增强问答接口",
    version="1.0.0",
)


class IngestRequest(BaseModel):
    source: str = Field(..., min_length=1, description="文档来源标识，如 handbook.md")
    text: str = Field(..., min_length=1, description="文档正文")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户问题")
    top_k: int = Field(default=config.TOP_K, ge=1, le=10, description="召回条数")


@app.get("/health", summary="健康检查")
def health() -> dict:
    try:
        chunks = rag.count_chunks(rag.get_store())
        status = "ok"
    except Exception as exc:  # 没配 key 或向量库损坏时仍能返回，方便排错
        chunks, status = 0, f"degraded: {exc}"
    return {
        "status": status,
        "chunks": chunks,
        "chat_model": config.CHAT_MODEL,
        "embed_model": config.EMBED_MODEL,
    }


@app.post("/documents", summary="写入一段文档")
def add_document(payload: IngestRequest) -> dict:
    try:
        added = rag.ingest_text(rag.get_store(), payload.text, payload.source)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"入库失败：{exc}") from exc
    return {"source": payload.source, "chunks_added": added}


@app.post("/chat", summary="基于知识库提问")
def chat(payload: ChatRequest) -> dict:
    try:
        return rag.answer(rag.get_store(), payload.question, payload.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"生成回答失败：{exc}") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
