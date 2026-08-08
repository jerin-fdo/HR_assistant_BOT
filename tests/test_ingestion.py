"""
Tests for chunker and entity extractor.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ingestion.chunker import chunk_pages
from ingestion.entity_extractor import extract_entities


def test_chunk_pages():
    pages = [
        {"page_number": 1, "content": "Annual Leave Policy\n\nEmployees are entitled to 21 days of annual leave per year. " * 10},
        {"page_number": 2, "content": "Sick Leave\n\nEmployees may take up to 10 days of sick leave with a medical certificate." * 5},
    ]
    chunks = chunk_pages(pages)
    assert len(chunks) > 0
    for c in chunks:
        assert "content" in c
        assert "page_number" in c
        assert len(c["content"]) >= 30


def test_entity_extraction():
    text = "Employees are entitled to Maternity Leave effective June 2018. Salary is KES 50,000."
    entities = extract_entities(text)
    types = [e["entity_type"] for e in entities]
    assert "LEAVE_TYPE" in types
    assert "DATE" in types or "MONETARY" in types


if __name__ == "__main__":
    test_chunk_pages()
    test_entity_extraction()
    print("All ingestion tests passed.")
