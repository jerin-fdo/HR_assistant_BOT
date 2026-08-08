"""
PDF Parser using LlamaParse (cloud) with pypdf fallback (local).
Extracts structured text with page numbers and section headings.
"""
import hashlib
import re
from pathlib import Path
from typing import List, Dict, Any

from loguru import logger

from config.settings import settings
from config.document_categories import detect_category


def _hash_file(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _parse_with_pypdf(pdf_path: Path) -> List[Dict[str, Any]]:
    """Fallback local parser using pypdf."""
    from pypdf import PdfReader
    reader = PdfReader(str(pdf_path))
    pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append({"page_number": page_num, "content": text.strip()})
    return pages


def _parse_with_llamaparse(pdf_path: Path) -> List[Dict[str, Any]]:
    """Parse PDF using LlamaParse cloud API."""
    from llama_parse import LlamaParse  # type: ignore

    parser = LlamaParse(
        api_key=settings.LLAMA_CLOUD_API_KEY,
        result_type="markdown",
        verbose=False,
    )
    documents = parser.load_data(str(pdf_path))
    pages = []
    for i, doc in enumerate(documents, start=1):
        pages.append({"page_number": i, "content": doc.text.strip()})
    return pages


def parse_pdf(pdf_path: Path) -> Dict[str, Any]:
    """
    Parse a PDF and return structured data including metadata and pages.
    Tries LlamaParse first, falls back to pypdf.
    """
    logger.info(f"Parsing: {pdf_path.name}")
    doc_hash = _hash_file(pdf_path)

    try:
        if settings.LLAMA_CLOUD_API_KEY and settings.LLAMA_CLOUD_API_KEY.startswith("llx-"):
            pages = _parse_with_llamaparse(pdf_path)
            parser_used = "llamaparse"
        else:
            raise ValueError("No valid LlamaParse key — using local fallback.")
    except Exception as e:
        logger.warning(f"LlamaParse failed ({e}), using pypdf fallback.")
        pages = _parse_with_pypdf(pdf_path)
        parser_used = "pypdf"

    metadata = _extract_metadata(pdf_path, pages)
    metadata["doc_hash"] = doc_hash
    metadata["parser_used"] = parser_used
    metadata["filename"] = pdf_path.name

    logger.info(f"Parsed {len(pages)} pages from '{pdf_path.name}' via {parser_used}.")
    return {"metadata": metadata, "pages": pages}


def _extract_metadata(pdf_path: Path, pages: List[Dict]) -> Dict[str, Any]:
    """Heuristically extract metadata from document content."""
    full_text = " ".join(p["content"] for p in pages[:5])  # check first 5 pages

    # Effective date detection
    date_match = re.search(
        r"(effective\s+date|date\s+of\s+issue|issued\s+on)[:\s]+([A-Z][a-z]+\s+\d{4}|\d{1,2}[/-]\d{4})",
        full_text, re.IGNORECASE
    )
    effective_date = date_match.group(2).strip() if date_match else "Unknown"

    # Department detection
    dept_match = re.search(
        r"(department|division)[:\s]+([A-Za-z\s&]+)",
        full_text, re.IGNORECASE
    )
    department = dept_match.group(2).strip()[:100] if dept_match else "HR"

    # Doc type from filename
    name_lower = pdf_path.stem.lower()
    if "leave" in name_lower:
        doc_type = "leave_policy"
    elif "benefit" in name_lower:
        doc_type = "benefits"
    elif "conduct" in name_lower or "code" in name_lower:
        doc_type = "code_of_conduct"
    elif "compensation" in name_lower or "salary" in name_lower:
        doc_type = "compensation"
    elif "onboard" in name_lower or "induction" in name_lower or "new_hire" in name_lower:
        doc_type = "employee_onboarding"
    elif "travel" in name_lower or "reimburs" in name_lower:
        doc_type = "travel_reimbursement"
    elif "expense" in name_lower:
        doc_type = "expense_claims"
    elif "procurement" in name_lower:
        doc_type = "procurement_policy"
    elif "corporate_card" in name_lower or "card" in name_lower:
        doc_type = "corporate_card_policy"
    elif "laptop" in name_lower:
        doc_type = "laptop_policy"
    elif "password" in name_lower:
        doc_type = "password_policy"
    elif "vpn" in name_lower:
        doc_type = "vpn_policy"
    elif "asset" in name_lower:
        doc_type = "asset_management"
    elif "email" in name_lower:
        doc_type = "email_usage_policy"
    elif "incident" in name_lower:
        doc_type = "incident_management"
    elif "visitor" in name_lower:
        doc_type = "visitor_policy"
    elif "continuity" in name_lower or "bcp" in name_lower:
        doc_type = "business_continuity"
    elif "security" in name_lower:
        doc_type = "information_security"
    elif "privacy" in name_lower or "data_prot" in name_lower:
        doc_type = "data_privacy"
    elif "access_control" in name_lower:
        doc_type = "access_control"
    elif "acceptable_use" in name_lower:
        doc_type = "acceptable_use_policy"
    elif "harassment" in name_lower:
        doc_type = "anti_harassment_policy"
    elif "whistleblow" in name_lower:
        doc_type = "whistleblower_policy"
    elif "ethics" in name_lower:
        doc_type = "ethics_policy"
    elif "posh" in name_lower:
        doc_type = "posh_policy"
    else:
        doc_type = "hr_policy"

    # Category detection using taxonomy
    content_sample = full_text[:3000]
    category = detect_category(pdf_path.name, content_sample)

    return {
        "effective_date": effective_date,
        "department": department,
        "doc_type": doc_type,
        "category": category,
    }
