"""
Version manager: checks if a document has already been ingested
and handles version increments for updated PDFs.
"""
from pathlib import Path
from loguru import logger
from database.db_engine import get_db_session
from database.models import Document


def get_existing_document(doc_hash: str) -> Document | None:
    with get_db_session() as session:
        return session.query(Document).filter_by(doc_hash=doc_hash).first()


def is_duplicate(doc_hash: str) -> bool:
    return get_existing_document(doc_hash) is not None


def get_latest_version(filename: str) -> int:
    """Return the highest version number for a given filename."""
    with get_db_session() as session:
        docs = (
            session.query(Document)
            .filter(Document.filename == filename)
            .order_by(Document.version.desc())
            .all()
        )
        if not docs:
            return 0
        return docs[0].version


def deactivate_previous_versions(filename: str, session) -> None:
    """Mark all previous active versions of a document as inactive."""
    session.query(Document).filter(
        Document.filename == filename,
        Document.is_active == True,  # noqa: E712
    ).update({"is_active": False})
    logger.info(f"Previous versions of '{filename}' deactivated.")
