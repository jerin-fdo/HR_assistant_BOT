"""
Entity extractor: pulls policy names, dates, roles, and monetary values
from chunk text using simple regex + keyword patterns (no external NLP needed).
"""
import re
from typing import List, Dict


_PATTERNS = {
    "DATE": r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b"
            r"|\b\d{1,2}[/-]\d{4}\b",
    "POLICY_NUMBER": r"\bPolicy\s+(?:No\.?|Number)?\s*[A-Z0-9][-A-Z0-9/]+",
    "MONETARY": r"\b(?:USD|KES|EUR|GBP)?\s?\d[\d,]*(?:\.\d{2})?\s*(?:USD|KES|EUR|GBP)?\b",
    "PERCENTAGE": r"\b\d{1,3}(?:\.\d+)?\s*%",
    "ROLE": r"\b(?:Manager|Director|Officer|Coordinator|Supervisor|Staff|Employee|HR|CEO|CFO|COO)\b",
    "LEAVE_TYPE": r"\b(?:Annual Leave|Sick Leave|Maternity Leave|Paternity Leave|"
                  r"Compassionate Leave|Study Leave|Unpaid Leave|Public Holiday)\b",
}


def extract_entities(text: str) -> List[Dict[str, str]]:
    """Return list of {entity_type, entity_value} found in text."""
    entities = []
    for entity_type, pattern in _PATTERNS.items():
        for match in re.finditer(pattern, text, re.IGNORECASE):
            val = match.group(0).strip()
            if val:
                entities.append({"entity_type": entity_type, "entity_value": val})
    return entities
