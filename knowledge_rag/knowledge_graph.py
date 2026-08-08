"""
HR Knowledge Graph using NetworkX.

Node types  (stored as node attributes):
  - category   : the 7 policy domains
  - document   : each ingested PDF
  - entity     : unique named entities (leave types, roles, dates, …)
  - chunk      : individual text chunks (lightweight reference nodes)

Edge types  (stored as edge attribute 'rel'):
  - CONTAINS       : category → document
  - HAS_CHUNK      : document → chunk
  - HAS_ENTITY     : chunk    → entity
  - MENTIONS       : document → entity  (shortcut for fast lookup)
  - SAME_AS        : entity   ↔ entity  (identical value across docs)
  - RELATED_TO     : document ↔ document (share ≥ 1 entity)
"""
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
from loguru import logger

from config.settings import PROJECT_ROOT

_KG_PATH = PROJECT_ROOT / "database" / "knowledge_graph" / "hr_kg.gpickle"


class HRKnowledgeGraph:
    def __init__(self, path: Path = _KG_PATH):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.G: nx.DiGraph = self._load()
        self._seed_categories()

    # ── persistence ──────────────────────────────────────────────────────────

    def _load(self) -> nx.DiGraph:
        if self.path.exists():
            with open(self.path, "rb") as f:
                G = pickle.load(f)
            logger.info(
                f"KG loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges."
            )
            return G
        logger.info("New knowledge graph created.")
        return nx.DiGraph()

    def save(self) -> None:
        with open(self.path, "wb") as f:
            pickle.dump(self.G, f)

    def export_json(self, out_path: Optional[Path] = None) -> dict:
        """Export graph as JSON-serialisable dict (for inspection / API)."""
        data = nx.node_link_data(self.G)
        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, default=str)
        return data

    # ── seed fixed category nodes ─────────────────────────────────────────────

    def _seed_categories(self) -> None:
        from config.document_categories import CATEGORIES
        for key, meta in CATEGORIES.items():
            node_id = f"cat:{key}"
            if not self.G.has_node(node_id):
                self.G.add_node(
                    node_id,
                    node_type="category",
                    key=key,
                    display_name=meta["display_name"],
                )

    # ── node helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _doc_id(doc_db_id: int) -> str:
        return f"doc:{doc_db_id}"

    @staticmethod
    def _chunk_id(chunk_db_id: int) -> str:
        return f"chunk:{chunk_db_id}"

    @staticmethod
    def _entity_id(entity_type: str, entity_value: str) -> str:
        # normalise to lowercase so duplicates collapse
        return f"ent:{entity_type}:{entity_value.lower().strip()}"

    # ── ingestion API ─────────────────────────────────────────────────────────

    def add_document(
        self,
        doc_db_id: int,
        filename: str,
        category: str,
        doc_type: str,
        effective_date: str,
    ) -> str:
        nid = self._doc_id(doc_db_id)
        self.G.add_node(
            nid,
            node_type="document",
            doc_db_id=doc_db_id,
            filename=filename,
            category=category,
            doc_type=doc_type,
            effective_date=effective_date,
        )
        cat_nid = f"cat:{category}"
        if self.G.has_node(cat_nid):
            self.G.add_edge(cat_nid, nid, rel="CONTAINS")
        return nid

    def add_chunk(
        self,
        chunk_db_id: int,
        doc_db_id: int,
        section_title: Optional[str],
        page_number: Optional[int],
    ) -> str:
        nid = self._chunk_id(chunk_db_id)
        self.G.add_node(
            nid,
            node_type="chunk",
            chunk_db_id=chunk_db_id,
            doc_db_id=doc_db_id,
            section_title=section_title or "",
            page_number=page_number,
        )
        doc_nid = self._doc_id(doc_db_id)
        if self.G.has_node(doc_nid):
            self.G.add_edge(doc_nid, nid, rel="HAS_CHUNK")
        return nid

    def add_entity(
        self,
        entity_type: str,
        entity_value: str,
        chunk_db_id: int,
        doc_db_id: int,
    ) -> str:
        nid = self._entity_id(entity_type, entity_value)
        if not self.G.has_node(nid):
            self.G.add_node(
                nid,
                node_type="entity",
                entity_type=entity_type,
                entity_value=entity_value,
                source_doc_ids=[doc_db_id],
            )
        else:
            # merge: track all source documents
            existing: List[int] = self.G.nodes[nid].get("source_doc_ids", [])
            if doc_db_id not in existing:
                existing.append(doc_db_id)
                self.G.nodes[nid]["source_doc_ids"] = existing

                # link the two documents as RELATED_TO (shared entity)
                for other_doc_id in existing[:-1]:
                    d1 = self._doc_id(other_doc_id)
                    d2 = self._doc_id(doc_db_id)
                    if self.G.has_node(d1) and self.G.has_node(d2):
                        if not self.G.has_edge(d1, d2):
                            self.G.add_edge(d1, d2, rel="RELATED_TO", via=entity_value)
                        if not self.G.has_edge(d2, d1):
                            self.G.add_edge(d2, d1, rel="RELATED_TO", via=entity_value)

        chunk_nid = self._chunk_id(chunk_db_id)
        doc_nid = self._doc_id(doc_db_id)
        if self.G.has_node(chunk_nid):
            self.G.add_edge(chunk_nid, nid, rel="HAS_ENTITY")
        if self.G.has_node(doc_nid):
            if not self.G.has_edge(doc_nid, nid):
                self.G.add_edge(doc_nid, nid, rel="MENTIONS")

        return nid

    # ── query API ─────────────────────────────────────────────────────────────

    def get_related_documents(self, entity_value: str) -> List[Dict[str, Any]]:
        """Return all documents that mention a given entity value."""
        results = []
        q = entity_value.lower().strip()
        for nid, attrs in self.G.nodes(data=True):
            if attrs.get("node_type") == "entity" and q in nid:
                for doc_id in attrs.get("source_doc_ids", []):
                    doc_nid = self._doc_id(doc_id)
                    if self.G.has_node(doc_nid):
                        results.append(dict(self.G.nodes[doc_nid]))
        return results

    def get_entity_neighbors(
        self, entity_types: List[str], doc_db_ids: List[int]
    ) -> List[Dict[str, Any]]:
        """
        Given a list of doc IDs, return related entities of the given types
        that appear in those docs — useful for enriching RAG context.
        """
        found: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        for doc_id in doc_db_ids:
            doc_nid = self._doc_id(doc_id)
            if not self.G.has_node(doc_nid):
                continue
            for _, ent_nid, edata in self.G.out_edges(doc_nid, data=True):
                if edata.get("rel") != "MENTIONS":
                    continue
                ent_attrs = self.G.nodes.get(ent_nid, {})
                if ent_attrs.get("entity_type") in entity_types and ent_nid not in seen:
                    seen.add(ent_nid)
                    found.append(ent_attrs)
        return found

    def get_cross_doc_relations(self, doc_db_id: int) -> List[Dict[str, Any]]:
        """Return documents related to a given doc via shared entities."""
        doc_nid = self._doc_id(doc_db_id)
        related = []
        for _, neighbor, edata in self.G.out_edges(doc_nid, data=True):
            if edata.get("rel") == "RELATED_TO":
                related.append({
                    **dict(self.G.nodes[neighbor]),
                    "shared_entity": edata.get("via", ""),
                })
        return related

    def get_category_summary(self) -> Dict[str, Any]:
        """Return count of documents and entities per category."""
        summary: Dict[str, Any] = {}
        for nid, attrs in self.G.nodes(data=True):
            if attrs.get("node_type") == "document":
                cat = attrs.get("category", "unknown")
                summary.setdefault(cat, {"documents": 0, "entities": set()})
                summary[cat]["documents"] += 1
                # count distinct entities mentioned
                for _, ent_nid, edata in self.G.out_edges(nid, data=True):
                    if edata.get("rel") == "MENTIONS":
                        summary[cat]["entities"].add(ent_nid)
        # convert sets to counts
        return {
            cat: {"documents": v["documents"], "unique_entities": len(v["entities"])}
            for cat, v in summary.items()
        }

    def find_entity_path(
        self, entity_value_a: str, entity_value_b: str
    ) -> Optional[List[str]]:
        """Find the shortest path between two entities in the graph."""
        candidates_a = [
            n for n in self.G.nodes
            if entity_value_a.lower() in n and self.G.nodes[n].get("node_type") == "entity"
        ]
        candidates_b = [
            n for n in self.G.nodes
            if entity_value_b.lower() in n and self.G.nodes[n].get("node_type") == "entity"
        ]
        for a in candidates_a:
            for b in candidates_b:
                try:
                    path = nx.shortest_path(self.G.to_undirected(), a, b)
                    return path
                except nx.NetworkXNoPath:
                    continue
        return None

    def stats(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for _, attrs in self.G.nodes(data=True):
            t = attrs.get("node_type", "unknown")
            counts[t] = counts.get(t, 0) + 1
        counts["total_edges"] = self.G.number_of_edges()
        return counts


# Singleton
_kg: Optional[HRKnowledgeGraph] = None


def get_knowledge_graph() -> HRKnowledgeGraph:
    global _kg
    if _kg is None:
        _kg = HRKnowledgeGraph()
    return _kg
