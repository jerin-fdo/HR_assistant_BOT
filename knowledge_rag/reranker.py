"""
Cross-encoder re-ranking using sentence-transformers cross-encoder model.
Re-scores (query, passage) pairs for precision ranking.
"""
from typing import List, Dict, Any

import numpy as np
from loguru import logger

from config.settings import settings

_cross_encoder = None


def get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder
        logger.info("Loading cross-encoder: cross-encoder/ms-marco-MiniLM-L-6-v2")
        _cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        logger.info("Cross-encoder loaded.")
    return _cross_encoder


def rerank(query: str, candidates: List[Dict[str, Any]], top_k: int | None = None) -> List[Dict[str, Any]]:
    """
    Re-rank candidates using cross-encoder relevance scores.
    Returns top_k candidates sorted by cross-encoder score descending.
    """
    top_k = top_k or settings.TOP_K_RERANK
    if not candidates:
        return []

    cross_encoder = get_cross_encoder()
    pairs = [(query, c["content"]) for c in candidates]
    scores = cross_encoder.predict(pairs)

    for candidate, score in zip(candidates, scores):
        candidate["rerank_score"] = float(score)

    ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
    top = ranked[:top_k]

    logger.info(
        f"Re-ranked {len(candidates)} → top {len(top)} candidates. "
        f"Top score: {top[0]['rerank_score']:.4f}" if top else "No candidates."
    )
    return top
