"""
Main ingestion pipeline orchestrator.
Runs: PDF parse → chunk → embed → version check → store to PostgreSQL + FAISS
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from loguru import logger

from config.settings import settings
from database.db_engine import get_db_session, init_db
from database.models import Document, DocumentChunk, Entity
from database.faiss_store.faiss_manager import FAISSStore
from ingestion.pdf_parser import parse_pdf
from ingestion.chunker import chunk_pages
from ingestion.embedder import embed_texts
from ingestion.version_manager import is_duplicate, get_latest_version, deactivate_previous_versions
from ingestion.entity_extractor import extract_entities
from knowledge_rag.knowledge_graph import get_knowledge_graph


def ingest_pdf(pdf_path: Path, faiss_store: FAISSStore) -> None:  # noqa: C901
    """Full ingestion pipeline for a single PDF."""
    logger.info(f"--- Ingesting: {pdf_path.name} ---")

    # 1. Parse PDF
    parsed = parse_pdf(pdf_path)
    metadata = parsed["metadata"]
    pages = parsed["pages"]
    doc_hash = metadata["doc_hash"]

    # 2. Version Management: skip exact duplicates
    if is_duplicate(doc_hash):
        logger.info(f"Skipping '{pdf_path.name}' — identical version already ingested.")
        return

    # 3. Semantic Chunking
    chunks = chunk_pages(pages)
    if not chunks:
        logger.warning(f"No chunks generated for '{pdf_path.name}'. Skipping.")
        return

    # 4. Embed all chunks at once
    texts = [c["content"] for c in chunks]
    logger.info(f"Embedding {len(texts)} chunks...")
    embeddings: np.ndarray = embed_texts(texts)

    # 5. Store to PostgreSQL and FAISS
    with get_db_session() as session:
        # Deactivate old versions of same filename
        deactivate_previous_versions(pdf_path.name, session)
        new_version = get_latest_version(pdf_path.name) + 1

        # Create Document record
        doc_record = Document(
            filename=metadata["filename"],
            doc_hash=doc_hash,
            version=new_version,
            effective_date=metadata.get("effective_date"),
            department=metadata.get("department"),
            doc_type=metadata.get("doc_type"),
            category=metadata.get("category", "hr"),
            is_active=True,
            extra_metadata={"parser_used": metadata.get("parser_used")},
        )
        session.add(doc_record)
        session.flush()  # get doc_record.id

        # Store chunks + embeddings
        faiss_meta_list = []
        chunk_records = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            # Placeholder faiss_id — updated after FAISS add
            chunk_record = DocumentChunk(
                document_id=doc_record.id,
                chunk_index=chunk["chunk_index"],
                content=chunk["content"],
                section_title=chunk.get("section_title"),
                page_number=chunk.get("page_number"),
                token_count=chunk.get("token_count"),
                faiss_id=None,  # filled after FAISS add
            )
            session.add(chunk_record)
            chunk_records.append(chunk_record)

            faiss_meta_list.append({
                "doc_id": doc_record.id,
                "filename": pdf_path.name,
                "section_title": chunk.get("section_title", ""),
                "page_number": chunk.get("page_number"),
                "effective_date": metadata.get("effective_date"),
                "doc_type": metadata.get("doc_type"),
                "category": metadata.get("category", "hr"),
            })

        session.flush()  # get chunk record IDs

        # Add to FAISS
        start_faiss_id = faiss_store.index.ntotal
        faiss_store.add_embeddings(embeddings, faiss_meta_list)

        # Update faiss_id on chunk records
        for i, chunk_record in enumerate(chunk_records):
            chunk_record.faiss_id = start_faiss_id + i

        # Extract and store entities; capture plain-data tuples for KG (avoids detached-instance error)
        all_chunk_entities: list = []  # [(chunk_db_id, doc_db_id, entity_dict), ...]
        kg_chunk_rows: list = []       # [(chunk_db_id, doc_db_id, section, page), ...]
        for chunk_record, chunk in zip(chunk_records, chunks):
            entities = extract_entities(chunk["content"])
            for ent in entities:
                session.add(Entity(
                    document_id=doc_record.id,
                    chunk_id=chunk_record.id,
                    entity_type=ent["entity_type"],
                    entity_value=ent["entity_value"],
                ))
                all_chunk_entities.append((chunk_record.id, doc_record.id, ent))
            kg_chunk_rows.append((
                chunk_record.id, doc_record.id,
                chunk.get("section_title"), chunk.get("page_number"),
            ))

        # Capture scalar IDs before session closes
        doc_db_id = doc_record.id

    # ── Build Knowledge Graph ────────────────────────────────────────────────
    kg = get_knowledge_graph()
    kg.add_document(
        doc_db_id=doc_db_id,
        filename=pdf_path.name,
        category=metadata.get("category", "hr"),
        doc_type=metadata.get("doc_type", ""),
        effective_date=metadata.get("effective_date", ""),
    )
    for chunk_db_id, d_id, section, page in kg_chunk_rows:
        kg.add_chunk(
            chunk_db_id=chunk_db_id,
            doc_db_id=d_id,
            section_title=section,
            page_number=page,
        )
    for chunk_db_id, d_id, ent in all_chunk_entities:
        kg.add_entity(
            entity_type=ent["entity_type"],
            entity_value=ent["entity_value"],
            chunk_db_id=chunk_db_id,
            doc_db_id=d_id,
        )
    kg.save()
    logger.info(f"KG updated: {kg.stats()}")

    logger.info(
        f"Ingested '{pdf_path.name}' v{new_version}: "
        f"{len(chunks)} chunks stored in PostgreSQL + FAISS + KG."
    )


def run_ingestion(pdf_dir: str | None = None) -> None:
    """Scan PDF directory and ingest all PDFs."""
    init_db()
    pdf_path = Path(pdf_dir) if pdf_dir else settings.abs_pdf_dir

    if not pdf_path.exists():
        logger.error(f"PDF directory not found: {pdf_path.absolute()}")
        return

    pdfs = list(pdf_path.glob("*.pdf"))
    if not pdfs:
        logger.warning(f"No PDF files found in '{pdf_path}'.")
        return

    logger.info(f"Found {len(pdfs)} PDF(s) to ingest.")
    faiss_store = FAISSStore()

    for pdf in pdfs:
        try:
            ingest_pdf(pdf, faiss_store)
        except Exception as e:
            logger.error(f"Failed to ingest '{pdf.name}': {e}", exc_info=True)

    logger.info("Ingestion complete.")


if __name__ == "__main__":
    run_ingestion()
