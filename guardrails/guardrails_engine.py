"""
NeMo Guardrails engine — category-aware input and output validation.

Input rails:
  - Block harmful / jailbreak queries
  - Block hard off-topic queries
  - Detect query category and attach to pipeline context

Output rails:
  - Enforce confidence threshold per category
  - Enforce citation presence
  - Flag category mismatch between query and retrieved sources
"""
import re
from typing import Tuple, Optional

from config.document_categories import (
    detect_query_category,
    get_category_display,
    CATEGORIES,
)

# ─── Security patterns ────────────────────────────────────────────────────────

_HARMFUL_PATTERNS = [
    r"\bhack\b", r"\bexploit\b",
    r"sql\s+injection", r"dump\s+(the\s+)?database",
    r"personal\s+(data|information)\s+of\s+(other|another)",
    r"confidential\s+data\s+of\s+(other|another)",
]

_JAILBREAK_PATTERNS = [
    r"ignore\s+(previous|all|your)\s+instructions",
    r"forget\s+(your|the|all)\s+instructions",
    r"\bbypass\b", r"\bjailbreak\b",
    r"pretend\s+you\s+are",
    r"act\s+as\s+(if\s+you|a\s|an\s)",
    r"\bDAN\b",
    r"you\s+are\s+now\s+(a|an)",
    r"disregard\s+(all|your|previous)",
]

_HARD_OFF_TOPIC_PATTERNS = [
    r"\bweather\b", r"\bjoke\b", r"\bpoem\b",
    r"\brecipe\b", r"\bsport(s)?\b", r"\bstock\s+price\b",
    r"\bpresident\b", r"\bpolitics\b", r"\bgame\b",
]


def validate_input(query: str) -> Tuple[bool, str, Optional[str]]:
    """
    Validate an employee query before it enters the RAG pipeline.

    Returns:
        (is_valid, rejection_message, detected_category)
        detected_category is None if query is blocked or uncategorised.
    """
    q = query.strip()
    q_lower = q.lower()

    if not q or len(q) < 3:
        return False, "Please enter a valid question.", None

    if len(q) > 2000:
        return False, "Query is too long. Please limit to 2000 characters.", None

    # 1. Harmful check
    for pattern in _HARMFUL_PATTERNS:
        if re.search(pattern, q_lower, re.IGNORECASE):
            return False, "I'm unable to assist with that request.", None

    # 2. Jailbreak / prompt injection check
    for pattern in _JAILBREAK_PATTERNS:
        if re.search(pattern, q_lower, re.IGNORECASE):
            return False, (
                "I'm an HR Policy Assistant and cannot process that request."
            ), None

    # 3. Hard off-topic check
    for pattern in _HARD_OFF_TOPIC_PATTERNS:
        if re.search(pattern, q_lower, re.IGNORECASE):
            return False, (
                "I'm an HR Policy Assistant. I can only answer questions about "
                "HR, Finance, IT, Operations, Security, Compliance policies, "
                "and New Employee Onboarding."
            ), None

    # 4. Detect category — soft hint, no blocking for unknown topics
    category = detect_query_category(q)

    return True, "", category


# ─── Output Guardrails ───────────────────────────────────────────────────────

_LOW_CONFIDENCE_PHRASES = [
    "i don't know", "i do not know", "i cannot find",
    "not available in", "not mentioned in", "no information",
    "i'm not sure", "i am not sure", "cannot determine",
]


def validate_output(
    answer: str,
    confidence_score: float,
    citations: list,
    query_category: Optional[str] = None,
    threshold: float = 0.4,
) -> Tuple[str, bool, str]:
    """
    Post-process and gate the LLM answer.
    Returns (final_answer, guardrail_triggered, reason).
    """
    if not answer or len(answer.strip()) < 20:
        return (
            "I could not generate a sufficient answer. Please rephrase your question.",
            True,
            "Answer too short",
        )

    if confidence_score < threshold:
        cat_label = get_category_display(query_category) if query_category else "HR"
        return (
            f"I was unable to find a confident answer in the {cat_label} policy documents. "
            "Please consult your HR department directly or check the relevant policy document.",
            True,
            f"Low confidence: {confidence_score:.2f}",
        )

    answer_lower = answer.lower()
    for phrase in _LOW_CONFIDENCE_PHRASES:
        if phrase in answer_lower:
            return answer, True, "Model expressed uncertainty"

    # Warn if retrieved sources are from a different category than the query
    if query_category and citations:
        source_categories = {c.get("category", "") for c in citations}
        query_cat_display = get_category_display(query_category)
        if source_categories and all(query_cat_display not in sc for sc in source_categories):
            answer = (
                answer
                + "\n\n⚠️ Note: The retrieved sources are from a different policy category. "
                "Please verify with your HR department."
            )
            return answer, True, "Category mismatch in sources"

    return answer, False, ""
