"""
Hybrid retrieval: FAISS semantic search + database full-text search.
Uses PostgreSQL FTS when available; falls back to SQLite LIKE search.
"""
from typing import List, Dict, Any

import numpy as np
from loguru import logger
from sqlalchemy import text

from config.settings import settings
from database.db_engine import get_db_session
from database.models import DocumentChunk, Document
from database.faiss_store.faiss_manager import FAISSStore
from ingestion.embedder import embed_query


def _faiss_search(
    faiss_store: FAISSStore, query_embedding: np.ndarray, top_k: int
) -> List[Dict[str, Any]]:
    """Semantic search via FAISS."""
    results = faiss_store.search(query_embedding, top_k=top_k)
    candidates = []
    for meta, score in results:
        candidates.append({
            "faiss_id": meta.get("faiss_id"),
            "doc_id": meta.get("doc_id"),
            "filename": meta.get("filename", ""),
            "section_title": meta.get("section_title", ""),
            "page_number": meta.get("page_number"),
            "effective_date": meta.get("effective_date", ""),
            "doc_type": meta.get("doc_type", ""),
            "category": meta.get("category", ""),
            "score": score,
            "source": "faiss",
        })
    return candidates


def _postgres_fts_search(query: str, top_k: int) -> List[Dict[str, Any]]:
    """Full-text search: PostgreSQL tsvector when available, LIKE fallback for SQLite."""
    if settings.is_sqlite:
        return _sqlite_fts_search(query, top_k)

    sql = text("""
        SELECT
            dc.id AS chunk_id,
            dc.document_id,
            dc.content,
            dc.section_title,
            dc.page_number,
            dc.faiss_id,
            d.filename,
            d.effective_date,
            d.doc_type,
            d.category,
            ts_rank_cd(to_tsvector('english', dc.content), plainto_tsquery('english', :query)) AS score
        FROM document_chunks dc
        JOIN documents d ON d.id = dc.document_id
        WHERE
            d.is_active = true
            AND to_tsvector('english', dc.content) @@ plainto_tsquery('english', :query)
        ORDER BY score DESC
        LIMIT :top_k
    """)
    results = []
    with get_db_session() as session:
        rows = session.execute(sql, {"query": query, "top_k": top_k}).fetchall()
        for row in rows:
            results.append({
                "chunk_id": row.chunk_id,
                "doc_id": row.document_id,
                "content": row.content,
                "section_title": row.section_title or "",
                "page_number": row.page_number,
                "faiss_id": row.faiss_id,
                "filename": row.filename,
                "effective_date": row.effective_date or "",
                "doc_type": row.doc_type or "",
                "category": row.category or "",
                "score": float(row.score),
                "source": "postgres_fts",
            })
    return results


def _sqlite_fts_search(query: str, top_k: int) -> List[Dict[str, Any]]:
    """SQLite fallback: keyword LIKE search across chunk content."""
    # Split query into individual words and build LIKE conditions
    words = [w.strip() for w in query.split() if len(w.strip()) > 2]
    if not words:
        return []

    results = []
    with get_db_session() as session:
        base_q = (
            session.query(DocumentChunk, Document)
            .join(Document, Document.id == DocumentChunk.document_id)
            .filter(Document.is_active == True)  # noqa: E712
        )
        # filter chunks containing at least one query word
        from sqlalchemy import or_
        conditions = [
            DocumentChunk.content.ilike(f"%{w}%") for w in words[:5]
        ]
        rows = base_q.filter(or_(*conditions)).limit(top_k).all()
        for chunk, doc in rows:
            # naive relevance: count how many words match
            content_lower = (chunk.content or "").lower()
            hits = sum(1 for w in words if w.lower() in content_lower)
            results.append({
                "chunk_id": chunk.id,
                "doc_id": doc.id,
                "content": chunk.content,
                "section_title": chunk.section_title or "",
                "page_number": chunk.page_number,
                "faiss_id": chunk.faiss_id,
                "filename": doc.filename,
                "effective_date": doc.effective_date or "",
                "doc_type": doc.doc_type or "",
                "category": doc.category or "",
                "score": float(hits) / len(words),
                "source": "sqlite_fts",
            })
    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def _enrich_with_content(candidates: List[Dict], faiss_ids_seen: set) -> List[Dict]:
    """Load chunk content from PostgreSQL for FAISS results (content not stored in FAISS)."""
    faiss_ids = [c["faiss_id"] for c in candidates if c.get("faiss_id") is not None]
    if not faiss_ids:
        return candidates

    with get_db_session() as session:
        chunks = (
            session.query(DocumentChunk)
            .filter(DocumentChunk.faiss_id.in_(faiss_ids))
            .all()
        )
        id_to_content = {c.faiss_id: c.content for c in chunks}
        id_to_chunk_id = {c.faiss_id: c.id for c in chunks}

    for c in candidates:
        fid = c.get("faiss_id")
        if fid is not None:
            c["content"] = id_to_content.get(fid, "")
            c["chunk_id"] = id_to_chunk_id.get(fid)
    return candidates


def hybrid_retrieve(
    query: str,
    faiss_store: FAISSStore,
    top_k: int | None = None,
) -> List[Dict[str, Any]]:
    """
    Merge FAISS semantic results with PostgreSQL FTS results.
    Deduplicates by chunk_id / faiss_id.
    """
    top_k = top_k or settings.TOP_K_FAISS

    query_emb = embed_query(query)
    faiss_candidates = _faiss_search(faiss_store, query_emb, top_k)
    faiss_candidates = _enrich_with_content(faiss_candidates, set())

    pg_candidates = _postgres_fts_search(query, top_k)

    # Merge and deduplicate by faiss_id
    seen_faiss_ids: set = set()
    merged = []

    for c in faiss_candidates:
        fid = c.get("faiss_id")
        if fid not in seen_faiss_ids:
            seen_faiss_ids.add(fid)
            merged.append(c)

    for c in pg_candidates:
        fid = c.get("faiss_id")
        if fid is None or fid not in seen_faiss_ids:
            seen_faiss_ids.add(fid)
            merged.append(c)

    logger.info(
        f"Hybrid retrieval: {len(faiss_candidates)} FAISS + {len(pg_candidates)} FTS → "
        f"{len(merged)} merged candidates."
    )
    return merged
