"""
Insurance Claim Processing System using Google ADK.

The root agent is an ADK 2.x graph ``Workflow``: ingestion, then policy
validation and fraud check in parallel, then payout estimation and a
decision. See ``agent.py`` for the graph.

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

from .agent import process_claim, root_agent

# FastAPI application instance for additional API endpoints if needed
app = FastAPI(
    title="Insurance Claim Processing API",
    description="API for processing insurance claims using Google ADK",
    version="2.0.0",
)

__all__ = ["root_agent", "process_claim", "app"]
