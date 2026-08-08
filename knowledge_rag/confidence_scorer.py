"""
Confidence scorer: estimates answer confidence based on:
- Top rerank score
- Number of supporting chunks
- Whether citations were found
"""
from typing import List, Dict, Any
import math


def compute_confidence(ranked_chunks: List[Dict[str, Any]], answer: str) -> float:
    """
    Returns a confidence score between 0.0 and 1.0.
    """
    if not ranked_chunks:
        return 0.0

    top_score = ranked_chunks[0].get("rerank_score", 0.0)
    # Cross-encoder scores are logits, typically -10 to +10
    # Sigmoid to normalize to [0, 1]
    normalized_top = 1 / (1 + math.exp(-top_score))

    # Boost if multiple chunks agree
    supporting = min(len(ranked_chunks), 5)
    support_boost = 0.05 * (supporting - 1)

    # Penalize if answer indicates no information found
    no_info_phrases = [
        "could not find", "not found", "no information",
        "not available", "not mentioned",
    ]
    answer_lower = answer.lower()
    penalty = 0.3 if any(p in answer_lower for p in no_info_phrases) else 0.0

    confidence = min(1.0, max(0.0, normalized_top + support_boost - penalty))
    return round(confidence, 4)
