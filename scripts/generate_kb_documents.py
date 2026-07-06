#!/usr/bin/env python3
"""Generate a synthetic internal knowledge base (IT/HR/Security/Engineering docs).

No real company's internal wiki is publicly available to use as a dataset
(and using one would be a privacy/IP problem even if it were), so this
generates a realistic set of internal-style knowledge base articles across
common departments -- the kind of content every mid-size company actually
has scattered across Confluence/Notion/SharePoint. All content is
originally written for this project, not copied from any real source.

Usage:
    python scripts/generate_kb_documents.py
"""
import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "documents"

DOCUMENTS = [
    {
        "doc_id": "it-001",
        "title": "Connecting to the Corporate VPN",
        "category": "IT",
        "body": (
            "All remote access to internal systems requires connecting through the corporate "
            "VPN client before opening any internal tool. Download the VPN client from the "
            "internal software portal under the Network Tools section.\n\n"
            "To connect: open the client, enter your corporate username and password, and "
            "select the region closest to your physical location for the lowest latency. "
            "First-time connections require an approval step from IT Security, which "
            "typically completes within one business day.\n\n"
            "If the VPN client fails to connect with a timeout error, the most common cause "
            "is a local firewall blocking UDP port 1194. Temporarily disabling third-party "
            "firewall software resolves this in most cases. If the issue persists after that, "
            "open a ticket with the IT Helpdesk and include the client's error log, found under "
            "Settings > Diagnostics > Export Log."
        ),
    },
    {
        "doc_id": "it-002",
        "title": "Requesting Software Installation on a Company Laptop",
        "category": "IT",
        "body": (
            "Company laptops are managed devices, so installing new software requires "
            "submitting a request through the IT Service Portal rather than installing "
            "directly. Standard, pre-approved tools (browsers, common IDEs, communication "
            "apps) are auto-approved and typically install within 30 minutes.\n\n"
            "Requests for tools that require elevated system permissions, or tools not on "
            "the pre-approved list, are routed to the IT Security review queue and can take "
            "3-5 business days. Include a business justification in the request to speed "
            "up review.\n\n"
            "Employees are not permitted to disable the endpoint security agent under any "
            "circumstances, even temporarily for troubleshooting -- contact IT Helpdesk "
            "instead, who can grant a scoped, logged exception if genuinely needed."
        ),
    },
    {
        "doc_id": "it-003",
        "title": "Resetting Your Corporate Password",
        "category": "IT",
        "body": (
            "Passwords can be reset at any time via the self-service portal at the internal "
            "identity management URL, without needing to contact IT. You will need access "
            "to your registered secondary email or authenticator app to complete verification.\n\n"
            "Corporate password policy requires a minimum of 14 characters, at least one "
            "number, and rotation every 180 days. Passwords cannot repeat any of your last "
            "10 passwords.\n\n"
            "If you're locked out after failed attempts and cannot access your recovery "
            "method, contact the IT Helpdesk directly -- self-service reset is disabled "
            "after 5 failed login attempts as a security measure, and only a helpdesk agent "
            "can lift that lock after identity verification."
        ),
    },
    {
        "doc_id": "hr-001",
        "title": "Parental Leave Policy",
        "category": "HR",
        "body": (
            "Eligible employees receive 16 weeks of fully paid parental leave for the birth, "
            "adoption, or foster placement of a child, regardless of gender or which parent "
            "is the primary caregiver. Eligibility begins after 90 days of continuous "
            "employment.\n\n"
            "Leave can be taken continuously or split into two blocks within the first 12 "
            "months following the qualifying event, with manager approval required for a "
            "split schedule. To begin the process, submit a leave request through the HR "
            "portal at least 30 days before the expected start date where possible.\n\n"
            "Health benefits continue uninterrupted during parental leave at the normal "
            "employee contribution rate. Employees returning from parental leave are "
            "guaranteed reinstatement to the same or an equivalent role."
        ),
    },
    {
        "doc_id": "hr-002",
        "title": "Expense Reimbursement Policy",
        "category": "HR",
        "body": (
            "Business expenses must be submitted through the expense portal within 60 days "
            "of the purchase date to be eligible for reimbursement. Each submission requires "
            "an itemized receipt; a credit card statement alone is not sufficient "
            "documentation.\n\n"
            "Meals during business travel are reimbursed up to a daily cap that varies by "
            "city cost-of-living tier, viewable in the Travel & Expense section of the "
            "portal. Alcohol is reimbursable only when part of a client-facing meal, up to "
            "two drinks per person.\n\n"
            "Expenses exceeding $500 require pre-approval from your manager before the "
            "purchase is made, not after. Reimbursements are processed on a rolling basis "
            "and typically appear in payroll within 2 pay cycles of approval."
        ),
    },
    {
        "doc_id": "hr-003",
        "title": "Performance Review Cycle and Timeline",
        "category": "HR",
        "body": (
            "Formal performance reviews occur twice yearly, in Q2 and Q4, with a "
            "self-assessment due two weeks before the manager review meeting. Peer feedback "
            "is optional but strongly encouraged, and can be requested from up to 4 "
            "colleagues through the performance portal.\n\n"
            "Ratings use a 4-point scale from 'Needs Improvement' to 'Exceptional', and "
            "compensation adjustments tied to the Q4 cycle are typically reflected in the "
            "following January paycheck.\n\n"
            "New employees who joined less than 90 days before a review cycle are exempt "
            "from that cycle's formal review but still receive informal manager feedback."
        ),
    },
    {
        "doc_id": "sec-001",
        "title": "Reporting a Suspected Security Incident",
        "category": "Security",
        "body": (
            "Any suspected security incident -- phishing email, lost device, unauthorized "
            "account access, suspicious internal system behavior -- must be reported "
            "immediately to the Security Incident Response team via the internal hotline, "
            "available 24/7, rather than waiting for a routine ticket queue.\n\n"
            "Do not attempt to investigate a suspected compromise yourself, including "
            "clicking links in a suspicious email 'to see where it goes' or attempting to "
            "remove malware -- this can destroy forensic evidence needed for the "
            "investigation. Isolate the device from the network if possible and wait for "
            "the response team.\n\n"
            "All employees are required to complete phishing-simulation training quarterly; "
            "repeatedly failing simulations triggers a mandatory one-on-one security "
            "coaching session, not a disciplinary action."
        ),
    },
    {
        "doc_id": "sec-002",
        "title": "Multi-Factor Authentication Setup Requirements",
        "category": "Security",
        "body": (
            "Multi-factor authentication is mandatory for all accounts with access to "
            "internal systems, customer data, or production infrastructure. Approved "
            "authenticator apps include the two listed on the internal security portal; "
            "SMS-based verification is disabled company-wide due to SIM-swapping risk.\n\n"
            "Lost or replaced phones require re-enrolling MFA through IT Security with "
            "identity verification -- there is no self-service bypass for MFA re-enrollment, "
            "by design.\n\n"
            "Hardware security keys are available on request for employees with access to "
            "production systems or customer financial data, and are mandatory for anyone on "
            "the payments engineering team specifically."
        ),
    },
    {
        "doc_id": "eng-001",
        "title": "Code Review and Merge Requirements",
        "category": "Engineering",
        "body": (
            "All changes to production code require at least one approving review from a "
            "team member other than the author before merging, and changes touching "
            "payments or authentication code require two approvals, including one from a "
            "senior engineer on that specific team.\n\n"
            "CI must pass fully (lint, unit tests, integration tests) before a merge is "
            "permitted; there is no override for a failing required check, even with "
            "manager approval, since the check gate is enforced at the repository "
            "settings level, not by convention.\n\n"
            "Large changes (over roughly 400 lines) should be split into smaller reviewable "
            "commits where practical -- reviewers are encouraged to request this split "
            "rather than attempt a full review of a very large diff in one pass."
        ),
    },
    {
        "doc_id": "eng-002",
        "title": "On-Call Rotation and Incident Response Expectations",
        "category": "Engineering",
        "body": (
            "Each engineering team maintains its own on-call rotation, typically one week "
            "long, with a primary and secondary on-call engineer at all times. Acknowledgment "
            "of a page is expected within 5 minutes during business hours and 15 minutes "
            "overnight.\n\n"
            "Any incident causing customer-visible impact for more than 15 minutes requires "
            "a written incident report within 48 hours, following the blameless "
            "postmortem template in the engineering handbook -- the goal is identifying "
            "systemic fixes, not attributing individual fault.\n\n"
            "On-call compensation includes a flat weekly stipend plus overtime pay for any "
            "incident response work performed outside normal working hours, submitted "
            "through the standard timesheet process."
        ),
    },
    {
        "doc_id": "eng-003",
        "title": "Requesting Access to Production Databases",
        "category": "Engineering",
        "body": (
            "Read-only production database access for debugging is requested through the "
            "internal access management tool and requires approval from your engineering "
            "manager plus the on-call database administrator. Access is granted for 24 "
            "hours by default and must be re-requested if still needed afterward.\n\n"
            "Write access to production databases is granted only for a specific, "
            "time-boxed incident and requires a second engineer to be present during the "
            "session (a 'two-person rule'), logged automatically by the access tool.\n\n"
            "Direct access is never granted for routine data exports -- use the internal "
            "reporting/BI tool instead, which applies proper data masking for sensitive "
            "customer fields automatically."
        ),
    },
    {
        "doc_id": "hr-004",
        "title": "Remote Work and Hybrid Schedule Policy",
        "category": "HR",
        "body": (
            "Employees on hybrid teams are expected in the office a minimum of 2 days per "
            "week, coordinated with their manager to align with team collaboration days. "
            "Fully remote roles are designated at the time of hiring and listed explicitly "
            "in the offer letter.\n\n"
            "Working from a different country than your home office location for more than "
            "10 consecutive business days requires HR approval in advance due to tax and "
            "employment law implications -- this is not optional paperwork, and undisclosed "
            "extended international remote work can create real legal exposure for both the "
            "employee and the company.\n\n"
            "Home office equipment stipends ($500 one-time, $30/month ongoing for internet) "
            "are available through the HR portal for any employee working remotely more "
            "than 3 days per week."
        ),
    },
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for doc in DOCUMENTS:
        path = OUT_DIR / f"{doc['doc_id']}.json"
        path.write_text(json.dumps(doc, indent=2))
    print(f"Wrote {len(DOCUMENTS)} documents -> {OUT_DIR}")


if __name__ == "__main__":
    main()
