# 📚 PaperAssistant — 智能论文助手 Agent

基于 RAG (Retrieval-Augmented Generation) 的智能论文阅读助手，支持 PDF 解析问答、结构化摘要、中英翻译、关键信息提取和文献综述生成。

## Features

- **PDF Q&A** — 上传论文 PDF，基于 RAG 进行智能问答，回答附带页码引用
- **结构化摘要** — 一键生成包含背景、方法、结果、结论、贡献的结构化摘要
- **中英翻译** — 支持全文或自定义文本的中英互译，保留学术术语
- **关键信息提取** — 提取研究目标、方法、数据集、指标、贡献、局限性等
- **文献综述生成** — 基于多篇论文摘要生成连贯的文献综述段落

## Quick Start

### Prerequisites

- Python 3.9+
- OpenAI API Key

### Installation

```bash
git clone https://github.com/your-username/PaperAssistant.git
cd PaperAssistant
pip install -r requirements.txt
```

### Configuration

```bash
cp .env.example .env
# Edit .env and add your OpenAI API Key
```

Or enter the API Key directly in the app sidebar.

### Run

```bash
streamlit run app.py
```

## Architecture

```
PDF Upload → pdfplumber 解析 → tiktoken 分块 (500 tokens, 50 overlap)
→ OpenAI text-embedding-3-small 嵌入 → FAISS IndexFlatIP 索引
→ 用户提问 → 查询嵌入 → Top-5 检索 → GPT-4o-mini 生成回答 (带页码引用)
```

## Project Structure

```
PaperAssistant/
├── app.py                  # Streamlit entry point
├── config.py               # Global configuration
├── core/                   # RAG pipeline core
│   ├── pdf_parser.py       # PDF text extraction
│   ├── chunker.py          # Token-aware text splitting
│   ├── embeddings.py       # OpenAI embedding wrapper
│   ├── vector_store.py     # FAISS index management
│   ├── retriever.py        # RAG retrieval orchestration
│   └── llm.py              # LLM call wrapper
├── features/               # Feature modules
│   ├── qa.py               # RAG-based Q&A
│   ├── summarizer.py       # Structured summarization
│   ├── translator.py       # Academic translation
│   ├── extractor.py        # Key information extraction
│   └── literature_review.py# Literature review generation
├── ui/                     # Streamlit UI pages
│   ├── sidebar.py          # Sidebar (API key, upload, settings)
│   ├── page_qa.py          # Q&A chat interface
│   ├── page_summary.py     # Summary page
│   ├── page_translate.py   # Translation page
│   ├── page_extract.py     # Extraction page
│   └── page_review.py      # Literature review page
└── prompts/                # Prompt templates (easy to customize)
```

## Optimizable Features (TODO)

The following features are marked with `TODO [OPTIMIZE]` in the codebase for contributors:

| Feature | Description |
|---------|-------------|
| Map-Reduce Summary | 超长论文使用分段摘要再合并，而非截断 |
| Streaming Output | 使用 `st.write_stream` 实现流式输出 |
| Multi-PDF Management | 同时管理多篇论文的向量索引 |
| Hybrid Search | BM25 + 语义检索混合搜索提升召回率 |
| Persistent Index | FAISS 索引持久化到磁盘，避免重复计算 |
| Embedding Cache | 缓存已计算的 embedding，节省 API 调用 |
| arXiv URL Input | 支持直接输入 arXiv URL 自动下载解析 |
| Export | 导出摘要/翻译结果为 Markdown 或 Word |
| PDF Table Extraction | 提取论文中的表格并结构化展示 |
| Domain-Adaptive Prompts | 根据论文领域自动选择优化的 prompt |

## Tech Stack

- **LLM**: OpenAI GPT-4o-mini / GPT-4o
- **Embedding**: text-embedding-3-small
- **Vector Store**: FAISS (CPU)
- **PDF Parsing**: pdfplumber
- **Tokenizer**: tiktoken
- **UI**: Streamlit
- **No LangChain** — lightweight manual RAG implementation (~200 lines)

## License

MIT
