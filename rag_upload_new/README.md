# RAG 私有知识库问答服务

把一堆本地文档变成一个可以提问的接口：文档切片入库，提问时先检索相关段落，再让大模型**只依据这些段落**回答，从而减少凭空编造。

- 技术栈：Python · LangChain · ChromaDB · 阿里云百炼（Qwen）· FastAPI
- 三行接口：`POST /documents` 入库、`POST /chat` 提问、`GET /health` 存活检查

## 数据流

```
data/docs/*.md
     │  ① 加载 + 递归切分（500 字 / 重叠 80）
     ▼
文本块 ──② text-embedding-v3 向量化──► ChromaDB（cosine）
                                          │
提问 ──③ 同模型向量化 ──④ 检索 top-k ─────┘
                              │
                              ▼
                  ⑤ 拼进 Prompt（限定只依据资料）
                              │
                              ▼
                        Qwen 生成回答 + 返回来源片段
```

## 快速开始

### 1. 建一个干净的虚拟环境

本机已装 Python 3.10，直接用它建环境（**不要用桌面上那个 Anaconda，它是 Python 3.6，太旧跑不了**）：

```bat
cd /d C:\Users\LENOVO\Documents\deepseek-harness\default-workspace\rag_service
C:\Users\LENOVO\AppData\Local\Programs\Python\Python310\python.exe -m venv .venv
.venv\Scripts\activate
```

激活成功后命令行前面会出现 `(.venv)`。之后所有 `python` 命令都走这个环境。

### 2. 安装依赖

```bat
pip install -r requirements.txt
```

如果下载很慢卡住，换国内镜像（推荐）：

```bat
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3. 配置密钥

```bash
copy .env.example .env        # macOS / Linux 用 cp
```

打开 `.env`，把 `DASHSCOPE_API_KEY` 换成你在[百炼控制台](https://bailian.console.aliyun.com/)申请的 Key。**这个文件已经在 `.gitignore` 里，不会被提交。**

### 4. 导入文档

```bash
python ingest.py
```

默认读 `data/docs/`，也可以指定目录：`python ingest.py D:\我的文档`。支持 `.md / .txt / .json / .py / .csv`。
重复运行不会产生重复数据（相同内容按 id 跳过）。

### 5. 启动服务

```bash
uvicorn app:app --reload
```

打开 http://127.0.0.1:8000/docs 就是自动生成的接口文档，可以直接在网页上试。

### 6. 冒烟测试

另开一个终端：

```bash
python smoke_test.py
```

## 接口说明

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 返回状态、库内文本块数量、当前模型名 |
| POST | `/documents` | 写入一段文本，自动切分入库 |
| POST | `/chat` | 提问，返回回答与命中来源 |

```bash
curl -X POST http://127.0.0.1:8000/chat ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"数据平台的数据分几级？\",\"top_k\":3}"
```

返回：

```json
{
  "answer": "平台数据分为三级：公开级、内部级、机密级。机密级数据默认脱敏展示……",
  "sources": [
    {"source": "数据平台使用规范.md", "chunk": 2, "score": 0.83, "snippet": "..."}
  ]
}
```

## 目录结构

```
rag_service/
├── app.py            # FastAPI 服务层：只做参数校验、调用、异常转换
├── rag.py            # 业务核心：切分、入库、检索、生成
├── ingest.py         # 命令行入库
├── config.py         # 配置与密钥读取
├── smoke_test.py     # 接口冒烟测试（仅用标准库）
├── requirements.txt
├── .env.example      # 密钥模板
├── .gitignore
└── data/docs/        # 示例文档
```

## 几个设计决定

| 决定 | 原因 |
|---|---|
| 切分 500 字、重叠 80 | 太短则上下文不完整，太长则检索不精准、且浪费 token；重叠保证句子不被切在中间 |
| embedding `chunk_size=10` | 百炼 embedding 接口单次最多 10 条，默认的 1000 会直接报 400 |
| `check_embedding_ctx_length=False` | 否则 LangChain 会按 OpenAI 的 tokenizer 预处理，对非官方接口不适用 |
| 用内容哈希做文档 id | 重复入库自动跳过，避免同一段落出现多次、把检索结果挤满 |
| 向量库用 cosine | 文本检索场景下 cosine 更稳定，且相似度可直接由 `1 - 距离` 换算 |
| 服务层与业务层分离 | 换 Web 框架或改成命令行/定时任务时，`rag.py` 一行不用动 |
| 检索为空时直接拒答 | 比让模型"自由发挥"更可控，这是抑制幻觉最便宜的一招 |

## 常见报错

| 报错 | 原因 | 解决 |
|---|---|---|
| `401 invalid_api_key` | `.env` 里 key 没填或多了空格 | 重新复制 key，注意不要带引号 |
| `400 batch size is invalid` | embedding 批量超限 | 确认 `rag.py` 里 `chunk_size=10` |
| `sqlite3` 版本过低 | Python 自带的 sqlite 太老，chromadb 起不来 | 用 Python 3.11 建环境 |
| `pydantic` 相关 ImportError | base 环境里 pydantic 版本冲突 | 按第 1 步新建 conda 环境 |
| 回答总是"资料中未提及" | 文档没入库，或问题与文档表述差异太大 | 先看 `/health` 的 `chunks` 是否大于 0 |

## 后续可以做的

- 流式输出（`StreamingResponse` + `astream`）
- 多轮对话：把历史消息一起喂进 prompt
- 检索后重排（rerank），提升 top-k 命中质量
- 建一个评测集，量化改动的效果（命中率、拒答率）
