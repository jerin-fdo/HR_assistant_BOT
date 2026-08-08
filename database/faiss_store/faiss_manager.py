"""
FAISS vector store manager.
Handles saving, loading, and searching embeddings with id-to-chunk mapping.
"""
import os
import pickle
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np
from loguru import logger

from config.settings import settings


class FAISSStore:
    def __init__(self):
        self.index_path = settings.abs_faiss_index
        self.metadata_path = settings.abs_faiss_metadata
        self.index: faiss.IndexFlatIP | None = None
        # metadata: list of dicts with keys chunk_id, doc_id, section, page, filename
        self.metadata: List[dict] = []
        self._load_or_create()

    def _load_or_create(self):
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        if self.index_path.exists() and self.metadata_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            with open(self.metadata_path, "rb") as f:
                self.metadata = pickle.load(f)
            logger.info(f"FAISS index loaded: {self.index.ntotal} vectors.")
        else:
            # Inner product index (use normalized embeddings → cosine similarity)
            self.index = faiss.IndexFlatIP(768)
            self.metadata = []
            logger.info("New FAISS index created (dim=768, Inner Product).")

    def add_embeddings(self, embeddings: np.ndarray, meta_list: List[dict]):
        """Add a batch of normalized embeddings with metadata."""
        if embeddings.ndim == 1:
            embeddings = embeddings[np.newaxis, :]
        faiss.normalize_L2(embeddings)
        start_id = self.index.ntotal
        self.index.add(embeddings)
        for i, meta in enumerate(meta_list):
            meta["faiss_id"] = start_id + i
            self.metadata.append(meta)
        self.save()
        logger.info(f"Added {len(meta_list)} vectors. Total: {self.index.ntotal}")

    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[dict, float]]:
        """Search and return list of (metadata_dict, score)."""
        query = query_embedding.astype("float32").reshape(1, -1)
        faiss.normalize_L2(query)
        scores, ids = self.index.search(query, top_k)
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue
            results.append((self.metadata[idx], float(score)))
        return results

    def save(self):
        faiss.write_index(self.index, str(self.index_path))
        with open(self.metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)

    def reset(self):
        """Clear the FAISS index and metadata."""
        dim = self.index.d if self.index else 768
        self.index = faiss.IndexFlatIP(dim)
        self.metadata = []
        self.save()
        logger.warning("FAISS index reset.")
