# RAG Q&A Agent — 智能文档问答系统

基于 **DeepSeek + ChromaDB + LangChain** 的 RAG（检索增强生成）智能问答系统。

支持上传 PDF/Word/TXT/Markdown 文档，自动解析、分块、向量化，提供语义检索 + LLM 生成的智能问答，答案附带引用溯源。

---

## 架构总览

```mermaid
flowchart TB
    subgraph DOC_UPLOAD["📄 文档上传链路"]
        A1[用户上传文档] --> A2[文档加载器<br/>PDF/Word/TXT/MD]
        A2 --> A3[文本分块<br/>中文优化分割]
        A3 --> A4[向量化<br/>text2vec-large-chinese]
        A4 --> A5[(ChromaDB<br/>向量存储)]
    end

    subgraph QA_CHAIN["💬 问答链路"]
        B1[用户提问] --> B2[对话历史处理<br/>多轮上下文]
        B2 --> B3[Query 重写<br/>优化检索查询]
        B3 --> B4[语义检索<br/>Cosine + MMR]
        B4 --> B5[上下文组装<br/>Prompt 模板]
        B5 --> B6[DeepSeek LLM<br/>流式生成]
        B6 --> B7[返回答案 + 来源引用]
    end

    A5 -.-> B4
```

## 技术栈

| 层级 | 技术 |
|------|------|
| Web 框架 | FastAPI + Uvicorn |
| 向量数据库 | ChromaDB (PersistentClient) |
| LLM | DeepSeek (OpenAI 兼容接口) |
| 嵌入模型 | shibing624/text2vec-large-chinese (768维) |
| 文档解析 | pdfplumber / python-docx |
| LLM 编排 | LangChain (LCEL) |
| 部署 | Docker + docker-compose |

## 快速开始

### 1. 环境准备

- Python 3.11+
- 磁盘空间 ≥ 3GB（嵌入模型约 1.3GB）

### 2. 安装依赖

```bash
# 克隆项目
cd rag-qa-agent

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 3. 配置环境变量

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env，填入你的 DeepSeek API Key
# DEEPSEEK_API_KEY=sk-your-key-here
```

> 📌 国内用户建议设置 `HF_ENDPOINT=https://hf-mirror.com` 加速模型下载。

### 4. 启动服务

```bash
python -m app.main
```

服务启动后将自动下载嵌入模型（首次运行约需 1-2 分钟）。

启动后访问：
- API 文档（Swagger UI）：http://localhost:8000/docs
- ReDoc 文档：http://localhost:8000/redoc
- 健康检查：http://localhost:8000/api/health

### 5. 使用 Docker 启动

```bash
# 构建并启动
docker-compose up -d

# 查看日志
docker-compose logs -f app

# 停止
docker-compose down
```

## API 文档

### 文档管理

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/api/documents/upload` | 上传文档（multipart/form-data） |
| `GET` | `/api/documents/` | 列出所有已索引文档 |
| `DELETE` | `/api/documents/{document_id}` | 删除指定文档 |

**上传文档示例：**
```bash
curl -X POST http://localhost:8000/api/documents/upload \
  -F "file=@your-document.pdf"
```

**响应示例：**
```json
{
  "document_id": "a1b2c3d4e5f67890",
  "filename": "your-document.pdf",
  "chunk_count": 42,
  "status": "processed"
}
```

### 对话问答

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/api/chat` | 同步问答 |
| `POST` | `/api/chat/stream` | 流式问答（SSE） |

**同步问答示例：**
```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "什么是人工智能？",
    "conversation_id": null,
    "top_k": 5
  }'
```

**响应示例：**
```json
{
  "answer": "根据文档内容，人工智能（AI）是计算机科学的一个分支...[来源: ai_intro.pdf 第1页]",
  "sources": [
    {
      "content": "人工智能（AI）是计算机科学的一个分支...",
      "filename": "ai_intro.pdf",
      "page": 1,
      "score": 0.95
    }
  ],
  "conversation_id": "a1b2c3d4e5f67890",
  "tokens_used": 150
}
```

**流式问答（SSE）：**
```javascript
// JavaScript 客户端示例
const response = await fetch('http://localhost:8000/api/chat/stream', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ question: '什么是人工智能？' })
});

const reader = response.body.getReader();
const decoder = new TextDecoder();

while (true) {
  const { done, value } = await reader.read();
  if (done) break;
  
  const text = decoder.decode(value);
  // 解析 SSE 事件: "data: {...}\n\n"
  const lines = text.split('\n');
  for (const line of lines) {
    if (line.startsWith('data: ')) {
      const event = JSON.parse(line.slice(6));
      if (event.type === 'token') console.log(event.data); // 逐字输出
      if (event.type === 'sources') console.log('引用:', event.data);
      if (event.type === 'done') console.log('完成:', event.data);
    }
  }
}
```

### 系统

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/api/health` | 健康检查 |

## 项目结构

```
rag-qa-agent/
├── app/
│   ├── main.py                 # FastAPI 入口
│   ├── config.py               # 配置管理（pydantic-settings）
│   ├── api/
│   │   ├── schemas.py          # Pydantic 数据模型
│   │   └── routes/
│   │       ├── document.py     # 文档上传/管理接口
│   │       └── chat.py         # 对话问答接口
│   ├── core/
│   │   ├── document_loader.py  # 多格式文档加载器
│   │   ├── text_splitter.py    # 中文文本分块策略
│   │   ├── embeddings.py       # 向量化服务（含缓存）
│   │   ├── vector_store.py     # ChromaDB 操作封装
│   │   ├── retriever.py        # 语义检索 + MMR 重排序
│   │   ├── llm_client.py       # DeepSeek API 封装
│   │   ├── prompt_templates.py # Prompt 模板管理
│   │   └── rag_chain.py        # RAG 核心链路编排
│   └── utils/
│       └── logger.py           # 日志工具
├── tests/                      # 单元测试
├── data/
│   ├── uploads/                # 上传文档存储
│   ├── chroma/                 # ChromaDB 持久化目录
│   └── models/                 # 嵌入模型缓存
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## 核心特性

### 1. 多格式文档支持
- PDF：使用 pdfplumber，比 PyPDF2 对中文支持更准确
- Word(.docx)：python-docx 解析，保留段落结构
- TXT：自动编码检测（UTF-8/GBK/GB2312）
- Markdown：按标题层级分块，保留文档结构

### 2. 中文优化的文本分块
- 中文标点感知的分隔符（。！？；，）
- 块大小 500 字符 + 50 字符重叠
- 保留来源元数据（文件名、页码）

### 3. 高性能检索
- Cosine 相似度 + MMR（Max Marginal Relevance）去重
- 可选的 LLM Query 重写（优化短查询的召回率）
- 嵌入缓存（基于内容 hash，避免重复计算）

### 4. 生产级特性
- 异步架构（FastAPI + asyncio）
- SSE 流式输出（逐字返回，低延迟）
- 指数退避重试（DeepSeek API 调用）
- 对话历史管理（LRU 淘汰 + TTL 失效）
- 完整的类型注解和错误处理

### 5. 引用溯源
每个回答都附带引用来源，包含：
- 来源文件名
- 页码（PDF）
- 相似度分数
- 内容片段

## 配置说明

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `DEEPSEEK_API_KEY` | (必填) | DeepSeek API 密钥 |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com/v1` | API 地址 |
| `DEEPSEEK_MODEL` | `deepseek-chat` | 模型名称 |
| `EMBEDDING_MODEL_NAME` | `shibing624/text2vec-large-chinese` | 嵌入模型 |
| `CHROMA_PERSIST_DIR` | `./data/chroma` | ChromaDB 存储路径 |
| `CHUNK_SIZE` | `500` | 文本分块大小 |
| `CHUNK_OVERLAP` | `50` | 分块重叠大小 |
| `TOP_K` | `5` | 检索返回文档数 |
| `MAX_HISTORY` | `10` | 最大对话轮数 |
| `HF_ENDPOINT` | (空) | HuggingFace 镜像，国内设 `https://hf-mirror.com` |

## 部署

### Docker 部署

```bash
# 1. 配置环境变量
cp .env.example .env
# 编辑 .env 填入 API Key

# 2. 启动服务
docker-compose up -d

# 3. 验证
curl http://localhost:8000/api/health
```

### 生产环境部署建议

1. **反向代理**：使用 Nginx/Caddy 处理静态文件、SSL、限流
2. **进程管理**：使用 gunicorn + uvicorn workers（而非单进程）
3. **存储**：挂载 `data/` 目录到持久化存储卷
4. **监控**：接入 Prometheus + Grafana 监控 API 延迟和错误率
5. **对话存储**：生产环境替换内存存储为 Redis

## 测试

```bash
# 运行所有测试
pytest tests/ -v

# 运行指定测试文件
pytest tests/test_document_loader.py -v

# 带覆盖率报告
pytest tests/ -v --cov=app --cov-report=html
```

## 许可证

MIT License
