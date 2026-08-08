"""
Pydantic request/response schemas for the FastAPI endpoints.
"""
from pydantic import BaseModel, Field
from typing import List, Optional


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000, description="Employee HR question")
    session_id: Optional[str] = Field(None, description="Optional session identifier for audit")


class CitationModel(BaseModel):
    document_name: str
    category: Optional[str] = None
    section: str
    page: int | str
    effective_date: str
    source_index: int


class QueryResponse(BaseModel):
    answer: str
    citations: List[CitationModel]
    confidence_score: float
    guardrail_triggered: bool
    latency_ms: int


class HealthResponse(BaseModel):
    status: str
    model: str
    faiss_vectors: int
