"""
FastAPI application — HR Policy Assistant API.
"""
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from api.schemas import QueryRequest, QueryResponse, HealthResponse, CitationModel
from config.settings import settings
from database.db_engine import init_db
from knowledge_rag.rag_pipeline import run_rag_pipeline, get_faiss_store
from knowledge_rag.audit_logger import log_query
# eval_routes imported after startup so deepeval telemetry doesn't block lifespan


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: init DB and warm up FAISS store."""
    logger.info("HR Assistant API starting up...")
    init_db()
    get_faiss_store()   # pre-load FAISS index
    logger.info("Startup complete.")
    yield
    logger.info("HR Assistant API shutting down.")


app = FastAPI(
    title="HR Policy Assistant",
    description="AI-powered HR policy Q&A using local LLM (qwen2.5:1.5b) + RAG",
    version="1.0.0",
    lifespan=lifespan,
)

# Deferred import so deepeval telemetry check doesn't block uvicorn startup
from api.eval_routes import router as eval_router  # noqa: E402
app.include_router(eval_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health_check():
    faiss_store = get_faiss_store()
    return HealthResponse(
        status="ok",
        model=settings.OLLAMA_MODEL,
        faiss_vectors=faiss_store.index.ntotal if faiss_store.index else 0,
    )


@app.post("/query", response_model=QueryResponse)
def query_hr(request: QueryRequest):
    session_id = request.session_id or str(uuid.uuid4())
    logger.info(f"Query [{session_id}]: {request.question[:80]}")

    try:
        result = run_rag_pipeline(request.question, session_id=session_id)
    except Exception as e:
        logger.error(f"Pipeline error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error. Please try again.")

    # Write audit log (non-blocking, best-effort)
    log_query(
        query=request.question,
        answer=result["answer"],
        citations=result.get("citations", []),
        confidence_score=result.get("confidence_score", 0.0),
        retrieved_chunk_ids=result.get("retrieved_chunk_ids", []),
        guardrail_triggered=result.get("guardrail_triggered", False),
        guardrail_reason=result.get("guardrail_reason", ""),
        latency_ms=result.get("latency_ms", 0),
        session_id=session_id,
    )

    citations = [CitationModel(**c) for c in result.get("citations", [])]

    return QueryResponse(
        answer=result["answer"],
        citations=citations,
        confidence_score=result["confidence_score"],
        guardrail_triggered=result["guardrail_triggered"],
        latency_ms=result["latency_ms"],
    )
