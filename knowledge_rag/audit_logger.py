"""
Audit logger: writes every query+response to PostgreSQL audit_log table.
"""
from database.db_engine import get_db_session
from database.models import AuditLog
from loguru import logger


def log_query(
    query: str,
    answer: str,
    citations: list,
    confidence_score: float,
    retrieved_chunk_ids: list,
    guardrail_triggered: bool,
    guardrail_reason: str,
    latency_ms: int,
    session_id: str | None = None,
) -> None:
    try:
        with get_db_session() as session:
            entry = AuditLog(
                query=query,
                answer=answer,
                citations=citations,
                confidence_score=confidence_score,
                retrieved_chunk_ids=retrieved_chunk_ids,
                guardrail_triggered=guardrail_triggered,
                guardrail_reason=guardrail_reason or None,
                latency_ms=latency_ms,
                session_id=session_id,
            )
            session.add(entry)
        logger.debug(f"Audit log written. Latency: {latency_ms}ms | Confidence: {confidence_score}")
    except Exception as e:
        logger.error(f"Failed to write audit log: {e}")
