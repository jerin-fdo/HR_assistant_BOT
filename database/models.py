"""
SQLAlchemy models for HR Assistant PostgreSQL schema.
Tables: documents, document_chunks, entities, audit_log
"""
from datetime import datetime
from sqlalchemy import (
    Column, Integer, String, Text, Float, DateTime,
    ForeignKey, JSON, Boolean, Index
)
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


class Document(Base):
    """Stores document-level metadata and version history."""
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(512), nullable=False)
    doc_hash = Column(String(64), unique=True, nullable=False)  # SHA-256
    version = Column(Integer, default=1)
    effective_date = Column(String(50), nullable=True)
    department = Column(String(255), nullable=True)
    doc_type = Column(String(100), nullable=True)
    # category: onboarding | hr | finance | it | operations | security | compliance
    category = Column(String(50), nullable=True, index=True)
    is_active = Column(Boolean, default=True)
    ingested_at = Column(DateTime, default=datetime.utcnow)
    extra_metadata = Column(JSON, nullable=True)

    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")
    entities = relationship("Entity", back_populates="document", cascade="all, delete-orphan")


class DocumentChunk(Base):
    """Stores individual semantic chunks with full-text search support."""
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    section_title = Column(String(512), nullable=True)
    page_number = Column(Integer, nullable=True)
    faiss_id = Column(Integer, nullable=True, index=True)  # maps to FAISS vector index
    token_count = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    document = relationship("Document", back_populates="chunks")

    __table_args__ = (
        Index("ix_chunk_document_id", "document_id"),
        Index("ix_chunk_faiss_id", "faiss_id"),
    )


class Entity(Base):
    """Named entities extracted from documents (policies, dates, roles)."""
    __tablename__ = "entities"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)
    entity_type = Column(String(100), nullable=False)  # e.g. "POLICY", "DATE", "ROLE"
    entity_value = Column(String(512), nullable=False)
    chunk_id = Column(Integer, ForeignKey("document_chunks.id"), nullable=True)

    document = relationship("Document", back_populates="entities")


class AuditLog(Base):
    """Audit trail for all employee queries and system responses."""
    __tablename__ = "audit_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    query = Column(Text, nullable=False)
    retrieved_chunk_ids = Column(JSON, nullable=True)
    answer = Column(Text, nullable=True)
    confidence_score = Column(Float, nullable=True)
    citations = Column(JSON, nullable=True)       # [{doc, section, page, effective_date}]
    guardrail_triggered = Column(Boolean, default=False)
    guardrail_reason = Column(String(512), nullable=True)
    latency_ms = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    session_id = Column(String(128), nullable=True)
