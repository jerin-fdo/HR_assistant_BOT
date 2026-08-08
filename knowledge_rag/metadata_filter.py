"""
Metadata and conflict filtering.
Filters out inactive documents and resolves version conflicts,
keeping only the most recent active version per document type.
Supports optional category-scoped filtering.
"""
from typing import List, Dict, Any, Optional
from loguru import logger


def filter_candidates(
    candidates: List[Dict[str, Any]],
    category_hint: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    - Remove candidates with empty content.
    - Optionally boost candidates matching the detected query category.
    - For the same doc_type, keep candidates from the most recently ingested document.
    """
    filtered = [c for c in candidates if c.get("content", "").strip()]

    # If a category hint is provided, prefer matching-category chunks
    # (non-matching chunks are kept but sorted lower — reranker handles final order)
    if category_hint:
        matching = [c for c in filtered if c.get("category") == category_hint]
        non_matching = [c for c in filtered if c.get("category") != category_hint]
        # Put matching first so reranker sees them with higher prior position
        filtered = matching + non_matching
        logger.info(
            f"Category filter '{category_hint}': "
            f"{len(matching)} matching, {len(non_matching)} other chunks."
        )

    # Resolve version conflicts: higher doc_id = newer ingestion
    best_doc_per_type: Dict[str, int] = {}
    for c in filtered:
        dtype = c.get("doc_type", "unknown")
        doc_id = c.get("doc_id", 0) or 0
        if dtype not in best_doc_per_type or doc_id > best_doc_per_type[dtype]:
            best_doc_per_type[dtype] = doc_id

    resolved = [
        c for c in filtered
        if (c.get("doc_id", 0) or 0) >= best_doc_per_type.get(c.get("doc_type", "unknown"), 0)
    ]

    logger.info(f"Filter: {len(candidates)} → {len(resolved)} candidates after metadata filtering.")
    return resolved
