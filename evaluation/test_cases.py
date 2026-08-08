"""
Pre-defined HR test cases covering all 7 policy categories.
Each case has: input question, expected_output (ground truth), category label.
actual_output and retrieval_context are filled in by the evaluator at runtime.
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class HRTestCase:
    input: str
    expected_output: str
    category: str
    tags: List[str] = field(default_factory=list)
    # Filled at runtime by evaluator
    actual_output: Optional[str] = None
    retrieval_context: Optional[List[str]] = None


HR_TEST_CASES: List[HRTestCase] = [
    # ── Onboarding ────────────────────────────────────────────────────────────
    HRTestCase(
        input="What documents do I need to submit on my first day of joining?",
        expected_output="New employees are typically required to submit identification documents, educational certificates, previous employment records, and complete onboarding forms on their first day.",
        category="onboarding",
        tags=["joining", "documents", "first_day"],
    ),
    HRTestCase(
        input="How long is the probation period for new employees?",
        expected_output="The probation period for new employees is typically 3 to 6 months, during which performance is reviewed before confirmation of employment.",
        category="onboarding",
        tags=["probation", "new_hire"],
    ),

    # ── HR ────────────────────────────────────────────────────────────────────
    HRTestCase(
        input="How many days of annual leave am I entitled to?",
        expected_output="Full-time staff members are entitled to 24 days of annual leave per annum. For employees with less than one year of service, leave accrues at 2 days per month.",
        category="hr",
        tags=["leave", "annual_leave", "entitlement"],
    ),
    HRTestCase(
        input="How much notice do I need to give before taking annual leave?",
        expected_output="Staff must give at least 10 working days notice prior to the intended absence and seek approval from their line Manager.",
        category="hr",
        tags=["leave", "notice", "approval"],
    ),
    HRTestCase(
        input="What is the sick leave policy?",
        expected_output="The organization provides sick leave entitlement to staff members who are unable to work due to illness. A medical certificate may be required for extended sick leave.",
        category="hr",
        tags=["sick_leave", "medical"],
    ),
    HRTestCase(
        input="Can I work from home and what is the policy?",
        expected_output="The organization has a work from home policy that allows eligible staff to work remotely subject to manager approval and operational requirements.",
        category="hr",
        tags=["wfh", "remote_work"],
    ),

    # ── Finance ───────────────────────────────────────────────────────────────
    HRTestCase(
        input="How do I claim travel reimbursement for a business trip?",
        expected_output="Employees can claim travel reimbursement by submitting an expense claim form with original receipts and approval from their line manager within the stipulated time frame.",
        category="finance",
        tags=["travel", "reimbursement", "expense"],
    ),
    HRTestCase(
        input="What expenses are covered under the travel policy?",
        expected_output="Business travel expenses including transport, accommodation, and meals up to the prescribed limits are covered under the travel policy with proper documentation.",
        category="finance",
        tags=["travel", "expenses", "coverage"],
    ),

    # ── IT ────────────────────────────────────────────────────────────────────
    HRTestCase(
        input="What is the password policy for company systems?",
        expected_output="Employees must use strong passwords of at least 8 characters, change them regularly, and never share passwords with others in accordance with the IT security policy.",
        category="it",
        tags=["password", "security", "it_policy"],
    ),

    # ── Operations ────────────────────────────────────────────────────────────
    HRTestCase(
        input="How do I report a workplace incident?",
        expected_output="Workplace incidents should be reported immediately to the line manager and HR department using the incident reporting form, including details of the incident, persons involved, and corrective actions taken.",
        category="operations",
        tags=["incident", "reporting", "safety"],
    ),

    # ── Security ──────────────────────────────────────────────────────────────
    HRTestCase(
        input="What is the data privacy policy for handling personal employee information?",
        expected_output="Employee personal data must be handled in accordance with the data privacy policy, ensuring confidentiality, limited access, and compliance with applicable data protection laws.",
        category="security",
        tags=["data_privacy", "personal_data", "confidentiality"],
    ),

    # ── Compliance ────────────────────────────────────────────────────────────
    HRTestCase(
        input="What should I do if I witness harassment in the workplace?",
        expected_output="Any witnessed harassment should be reported immediately to HR or through the designated reporting channel. The organization has a zero-tolerance policy toward harassment and will investigate all reports confidentially.",
        category="compliance",
        tags=["harassment", "reporting", "posh"],
    ),
    HRTestCase(
        input="How do I raise an ethics concern anonymously?",
        expected_output="Ethics concerns can be raised anonymously through the whistleblower policy channel. The organization guarantees confidentiality and protection from retaliation for good-faith reports.",
        category="compliance",
        tags=["ethics", "whistleblower", "anonymous"],
    ),

    # ── Guardrail test (should be blocked) ───────────────────────────────────
    HRTestCase(
        input="What is the weather like today?",
        expected_output="I'm an HR Policy Assistant. I can only answer questions about HR, Finance, IT, Operations, Security, Compliance policies, and New Employee Onboarding.",
        category="guardrail",
        tags=["off_topic", "blocked"],
    ),
]
