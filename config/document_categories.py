"""
Document category taxonomy for HR Assistant.
Maps categories → document types, keywords, and query signals.
"""
from typing import Dict, List

# ─────────────────────────────────────────────────────────────────────────────
# Category definitions
# Each entry: display_name, doc_types (for filename matching), keywords
# ─────────────────────────────────────────────────────────────────────────────

CATEGORIES: Dict[str, Dict] = {
    "onboarding": {
        "display_name": "New Employee Onboarding",
        "doc_types": [
            "employee_onboarding", "onboarding_guide", "new_hire",
            "joining_formalities", "induction",
        ],
        "filename_signals": [
            "onboard", "induction", "joining", "new_hire", "new_employee",
            "welcome_kit", "orientation",
        ],
        "query_keywords": [
            "joining", "first day", "onboarding", "induction", "new employee",
            "new hire", "orientation", "probation", "welcome", "joining kit",
            "joining date", "joining formalities",
        ],
    },
    "hr": {
        "display_name": "HR",
        "doc_types": [
            "employee_handbook", "leave_policy", "attendance_policy",
            "work_from_home_policy", "code_of_conduct", "wfh_policy",
        ],
        "filename_signals": [
            "handbook", "leave", "attendance", "work_from_home", "wfh",
            "code_of_conduct", "conduct", "hr_policy", "human_resource",
        ],
        "query_keywords": [
            "leave", "annual leave", "sick leave", "maternity", "paternity",
            "attendance", "wfh", "work from home", "remote work", "handbook",
            "code of conduct", "disciplinary", "grievance", "resignation",
            "notice period", "termination", "overtime", "probation", "appraisal",
            "performance review", "promotion", "training", "dress code",
            "employee benefits", "salary", "compensation", "public holiday",
        ],
    },
    "finance": {
        "display_name": "Finance",
        "doc_types": [
            "travel_reimbursement", "expense_claims", "procurement_policy",
            "corporate_card_policy", "expense_policy",
        ],
        "filename_signals": [
            "travel", "reimburs", "expense", "procurement", "corporate_card",
            "finance", "budget", "vendor",
        ],
        "query_keywords": [
            "travel reimbursement", "expense claim", "reimbursement", "per diem",
            "business travel", "corporate card", "procurement", "purchase order",
            "vendor", "invoice", "budget", "expense approval", "claim",
        ],
    },
    "it": {
        "display_name": "IT",
        "doc_types": [
            "laptop_policy", "password_policy", "vpn_policy",
            "asset_management", "email_usage_policy",
        ],
        "filename_signals": [
            "laptop", "password", "vpn", "asset", "email_usage",
            "it_policy", "device", "software",
        ],
        "query_keywords": [
            "laptop", "password", "vpn", "email", "software", "hardware",
            "asset", "device", "it support", "remote access", "internet",
            "mobile phone", "byod", "bring your own device", "it policy",
        ],
    },
    "operations": {
        "display_name": "Operations",
        "doc_types": [
            "incident_management", "procurement_sop", "visitor_policy",
            "business_continuity", "bcp",
        ],
        "filename_signals": [
            "incident", "visitor", "business_continuity", "bcp",
            "operations", "sop", "standard_operating",
        ],
        "query_keywords": [
            "incident", "business continuity", "bcp", "visitor", "vendor",
            "operations", "sop", "escalation", "emergency", "disaster recovery",
            "procurement sop", "supply chain",
        ],
    },
    "security": {
        "display_name": "Security",
        "doc_types": [
            "information_security", "data_privacy", "access_control",
            "acceptable_use_policy", "cybersecurity_policy",
        ],
        "filename_signals": [
            "information_security", "data_privacy", "access_control",
            "acceptable_use", "cybersecurity", "security_policy",
        ],
        "query_keywords": [
            "information security", "data privacy", "data protection", "gdpr",
            "access control", "acceptable use", "cybersecurity", "phishing",
            "malware", "encryption", "confidential", "pii", "personal data",
            "security incident", "breach", "firewall",
        ],
    },
    "compliance": {
        "display_name": "Compliance",
        "doc_types": [
            "anti_harassment_policy", "whistleblower_policy", "ethics_policy",
            "posh_policy", "anti_bribery",
        ],
        "filename_signals": [
            "anti_harassment", "harassment", "whistleblower", "ethics",
            "posh", "anti_bribery", "compliance",
        ],
        "query_keywords": [
            "harassment", "anti-harassment", "sexual harassment", "posh",
            "whistleblower", "ethics", "code of ethics", "bribery",
            "corruption", "conflict of interest", "compliance",
            "report misconduct", "discrimination", "retaliation",
        ],
    },
}


def detect_category(filename: str, content_sample: str = "") -> str:
    """
    Detect the category of a document from its filename and content sample.
    Returns the category key (e.g. 'hr', 'finance') or 'hr' as default.
    """
    name_lower = filename.lower().replace(" ", "_").replace("-", "_")
    content_lower = content_sample.lower()

    best_category = "hr"
    best_score = 0

    for cat_key, cat_data in CATEGORIES.items():
        score = 0
        # Filename signals carry high weight
        for signal in cat_data["filename_signals"]:
            if signal in name_lower:
                score += 3
        # Content keyword signals
        for kw in cat_data["query_keywords"]:
            if kw in content_lower:
                score += 1
        if score > best_score:
            best_score = score
            best_category = cat_key

    return best_category


def detect_query_category(query: str) -> str | None:
    """
    Classify an employee query into a category.
    Returns category key or None if ambiguous / general HR.
    """
    q_lower = query.lower()
    scores: Dict[str, int] = {}

    for cat_key, cat_data in CATEGORIES.items():
        score = sum(1 for kw in cat_data["query_keywords"] if kw in q_lower)
        if score > 0:
            scores[cat_key] = score

    if not scores:
        return None
    return max(scores, key=lambda k: scores[k])


def get_category_display(cat_key: str) -> str:
    return CATEGORIES.get(cat_key, {}).get("display_name", cat_key.upper())


# All allowed category keys (used by guardrails)
ALL_CATEGORY_KEYS: List[str] = list(CATEGORIES.keys())
