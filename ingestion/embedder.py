"""
Embedding generation using sentence-transformers (local, no API needed).
Model: BAAI/bge-base-en-v1.5 (768 dim, optimized for retrieval).
"""
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from loguru import logger
from config.settings import settings


_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
        _model = SentenceTransformer(settings.EMBEDDING_MODEL)
        logger.info("Embedding model loaded.")
    return _model


def embed_texts(texts: List[str], batch_size: int = 64) -> np.ndarray:
    """
    Embed a list of texts.
    Returns float32 numpy array of shape (N, 768).
    """
    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 50,
        normalize_embeddings=True,  # L2-normalize for cosine similarity
        convert_to_numpy=True,
    )
    return embeddings.astype("float32")


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string."""
    # BGE models use a query prefix for better retrieval
    prefixed = f"Represent this sentence for searching relevant passages: {query}"
    return embed_texts([prefixed])[0]
