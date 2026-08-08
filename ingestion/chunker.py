"""
Semantic chunking using LangChain's SemanticChunker.
Falls back to RecursiveCharacterTextSplitter for speed.
"""
import re
from typing import List, Dict, Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

from config.settings import settings


def _detect_section_title(text: str) -> str | None:
    """Detect section heading at start of chunk."""
    lines = text.strip().split("\n")
    for line in lines[:3]:
        stripped = line.strip()
        # Markdown heading or ALL CAPS or numbered section
        if re.match(r"^#{1,4}\s+.+", stripped):
            return re.sub(r"^#+\s+", "", stripped)
        if re.match(r"^\d+(\.\d+)*[\s.]+[A-Z]", stripped):
            return stripped
        if stripped.isupper() and len(stripped) > 5:
            return stripped
    return None


def chunk_pages(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Chunk pages into semantic text segments.
    Returns list of dicts: {content, page_number, section_title, chunk_index}
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
    )

    all_chunks = []
    chunk_index = 0

    for page in pages:
        page_num = page["page_number"]
        page_text = page["content"].strip()
        if not page_text:
            continue

        raw_chunks = splitter.split_text(page_text)
        for raw in raw_chunks:
            raw = raw.strip()
            if len(raw) < 30:  # skip trivially short chunks
                continue
            section_title = _detect_section_title(raw)
            all_chunks.append({
                "content": raw,
                "page_number": page_num,
                "section_title": section_title,
                "chunk_index": chunk_index,
                "token_count": len(raw.split()),
            })
            chunk_index += 1

    logger.info(f"Generated {len(all_chunks)} chunks.")
    return all_chunks
