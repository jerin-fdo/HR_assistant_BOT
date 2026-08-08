"""
Main RAG pipeline: orchestrates retrieval → filter → rerank → generate → guard.
Uses LangChain LCEL-style chaining concepts.
"""
import time
from typing import Dict, Any

from loguru import logger

from config.settings import settings
from database.faiss_store.faiss_manager import FAISSStore
from knowledge_rag.retriever import hybrid_retrieve
from knowledge_rag.metadata_filter import filter_candidates
from knowledge_rag.reranker import rerank
from knowledge_rag.context_builder import build_context, build_kg_context, build_prompt
from knowledge_rag.llm_client import generate_answer
from knowledge_rag.confidence_scorer import compute_confidence
from guardrails.guardrails_engine import validate_input, validate_output

# Singleton FAISS store (loaded once at startup)
_faiss_store: FAISSStore | None = None


def get_faiss_store() -> FAISSStore:
    global _faiss_store
    if _faiss_store is None:
        _faiss_store = FAISSStore()
    return _faiss_store


def run_rag_pipeline(question: str, session_id: str | None = None) -> Dict[str, Any]:
    """
    Full RAG pipeline. Returns structured response dict.
    """
    start_time = time.time()

    # --- Step 1: Input Guardrail ---
    is_valid, rejection_reason, query_category = validate_input(question)
    if not is_valid:
        logger.warning(f"Input guardrail blocked query: {rejection_reason}")
        return {
            "answer": rejection_reason,
            "citations": [],
            "confidence_score": 0.0,
            "guardrail_triggered": True,
            "guardrail_reason": rejection_reason,
            "latency_ms": int((time.time() - start_time) * 1000),
        }

    # --- Step 2: Hybrid Retrieval ---
    faiss_store = get_faiss_store()
    candidates = hybrid_retrieve(question, faiss_store, top_k=settings.TOP_K_FAISS)

    if not candidates:
        return {
            "answer": "I could not find relevant HR policy information for your question.",
            "citations": [],
            "confidence_score": 0.0,
            "guardrail_triggered": False,
            "guardrail_reason": "",
            "latency_ms": int((time.time() - start_time) * 1000),
        }

    # --- Step 3: Metadata & Conflict Filtering ---
    filtered = filter_candidates(candidates, category_hint=query_category)

    # --- Step 4: Cross-Encoder Re-ranking ---
    ranked = rerank(question, filtered, top_k=settings.TOP_K_RERANK)

    # --- Step 5: Context Building (FAISS/PG chunks + KG enrichment) ---
    context_str, citations = build_context(ranked)
    kg_context = build_kg_context(ranked)
    prompt = build_prompt(question, context_str, kg_context)

    # --- Step 6: LLM Generation ---
    raw_answer = generate_answer(prompt)

    # --- Step 7: Confidence Scoring ---
    confidence = compute_confidence(ranked, raw_answer)

    # --- Step 8: Output Guardrail ---
    final_answer, guardrail_triggered, guardrail_reason = validate_output(
        raw_answer, confidence, citations,
        query_category=query_category,
        threshold=settings.CONFIDENCE_THRESHOLD,
    )

    latency_ms = int((time.time() - start_time) * 1000)
    chunk_ids = [c.get("chunk_id") for c in ranked if c.get("chunk_id")]

    return {
        "answer": final_answer,
        "citations": citations,
        "confidence_score": confidence,
        "guardrail_triggered": guardrail_triggered,
        "guardrail_reason": guardrail_reason,
        "latency_ms": latency_ms,
        "retrieved_chunk_ids": chunk_ids,
        "session_id": session_id,
        "_ranked_chunks": ranked,  # used by DeepEval evaluator for retrieval context
    }
