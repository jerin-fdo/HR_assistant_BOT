# HR Assistant BOT - RAG System

A production-grade HR Policy Assistant using local LLMs, FAISS, PostgreSQL, LangChain, and NeMo Guardrails.

## Architecture

```
PDF (pdf_context/)
    → LlamaParse (local extraction)
    → Metadata Extraction
    → Version Management
    → Semantic Chunking
    → Embedding Generation
         ├── PostgreSQL (Metadata + Versions + Citations + Entities + Audit Log)
         └── FAISS (Embeddings)

Employee Query
    → FastAPI
    → NeMo Guardrails (Input Validation)
    → Hybrid Retrieval (FAISS + PostgreSQL FTS)
    → Metadata & Conflict Filtering
    → Cross-Encoder Re-ranking
    → Context Builder
    → Local Llama (Ollama)
    → NeMo Guardrails (Groundedness + Citations + Confidence)
    → Final Answer (Document, Section, Page, Effective Date, Confidence)
    → Audit Log (PostgreSQL)
```

## Folder Structure

```
HR_assistant_BOT/
├── pdf_context/             # Source HR policy PDFs
├── ingestion/               # PDF parsing, chunking, embedding pipeline
├── knowledge_rag/           # Core RAG logic (retrieval, reranking, context)
├── guardrails/              # NeMo Guardrails configs and actions
├── api/                     # FastAPI application
├── database/                # PostgreSQL models, migrations, FAISS store
├── config/                  # All configuration files
├── utils/                   # Shared utilities
└── tests/                   # Unit and integration tests
```

## Quick Start

### 1. Prerequisites
- Python 3.10+
- PostgreSQL 14+
- Ollama (local LLM server)
- `qwen2.5:1.5b` model pulled in Ollama

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment
```bash
cp config/.env.example config/.env
# Edit config/.env with your PostgreSQL credentials
```

### 4. Setup database
```bash
python database/setup_db.py
```

### 5. Ingest PDFs
```bash
python ingestion/run_ingestion.py
```

### 6. Start API
```bash
uvicorn api.main:app --reload --port 8000
```

### 7. Query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the leave policy?"}'
```
