"""
Insurance Claim Processing System using Google ADK.

The root agent is an LLM coordinator (``agent.py``) that decides which checks
to run, using the deterministic processors as tools and a guard-railed
``finalize_decision`` step. ``app`` wraps it in a resumable ADK ``App`` so it
can pause for claimant input and for human approval of high-value claims.

``process_claim()`` runs the deterministic graph ``Workflow``
(``workflow.py``) instead, with no LLM calls. Use it for batch/API processing
and as a baseline.

Basic Usage:
    ```python
    from insurance_agent import process_claim

    result = await process_claim({
        "policy_number": "POL-123456",
        "claim_type": "auto",
        "incident_date": "2026-10-01",
        "claim_amount": 5000,
        "incident_details": "Car accident on Main St",
        "supporting_documents": ["doc1.pdf", "photo1.jpg"]
    })
    print(result)
    ```

For the web interface, run ``adk web`` from the parent directory and
send a claim as JSON or as free text.
"""

from fastapi import FastAPI

from .agent import app, claim_workflow, process_claim, root_agent

# FastAPI application for additional API endpoints if needed. It is not named
# ``app`` because ``adk web`` loads the package's ``app`` as the ADK App.
api = FastAPI(
    title="Insurance Claim Processing API",
    description="API for processing insurance claims using Google ADK",
    version="2.0.0",
)

__all__ = ["app", "root_agent", "claim_workflow", "process_claim", "api"]
