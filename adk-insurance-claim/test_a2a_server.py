"""Tests for the insurance claim A2A server and client.

Run from the ``adk-insurance-claim`` directory::

    python -m pytest test_a2a_server.py -v

No Google credentials are needed. The real root agent calls Gemini, so the
round-trip test serves a stand-in agent that runs the claim workflow
directly (no LLM) through the same A2A server and client code.
"""

import asyncio
import json
import socket
import threading
import time
from typing import AsyncGenerator

import pytest
import uvicorn
from google.adk.a2a.utils.agent_to_a2a import to_a2a
from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.genai import types
from starlette.testclient import TestClient

from insurance_agent import insurance_processor
from insurance_agent.a2a_client import submit_claim
from insurance_agent.a2a_server import a2a_app

CLAIM = {
    "claim_id": "A2A-TEST-1",
    "policy_number": "POL-123456",
    "claim_type": "auto",
    "incident_date": "2026-10-01",
    "claim_amount": 1873.45,
    "incident_details": "Rear-ended at a red light; police report filed.",
    "supporting_documents": ["police_report.pdf", "photo1.jpg", "estimate.pdf"],
    "vehicle": {"make": "Honda", "model": "Civic", "year": 2021},
}


class DirectClaimAgent(BaseAgent):
    """Stand-in for the root agent: JSON claim in, claim decision out."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        claim = json.loads(ctx.user_content.parts[0].text)
        result = await insurance_processor._process_claim_impl(claim)
        yield Event(
            author=self.name,
            content=types.Content(
                role="model", parts=[types.Part(text=json.dumps(result))]
            ),
        )


def test_agent_card_describes_claim_agent():
    with TestClient(a2a_app) as client:
        response = client.get("/.well-known/agent-card.json")
    assert response.status_code == 200
    card = response.json()
    assert card["name"] == "insurance_claim_processor"
    assert "process_claim" in {skill["id"] for skill in card["skills"]}
    assert "claims" in card["skills"][0]["tags"]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def stand_in_server():
    port = _free_port()
    app = to_a2a(
        DirectClaimAgent(name="direct_claim_agent", description="Test agent"),
        host="127.0.0.1",
        port=port,
    )
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 30
    while not server.started and time.time() < deadline:
        time.sleep(0.1)
    assert server.started, "A2A test server did not start"
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


def test_submit_claim_round_trip(stand_in_server):
    reply = asyncio.run(submit_claim(CLAIM, stand_in_server))
    result = json.loads(reply)
    assert result["claim_id"] == "A2A-TEST-1"
    assert result["status"] == "approved"
    assert result["approved_amount"] > 0


def test_submit_claim_reports_missing_fields(stand_in_server):
    claim = {k: v for k, v in CLAIM.items() if k != "incident_date"}
    result = json.loads(asyncio.run(submit_claim(claim, stand_in_server)))
    assert result["status"] == "rejected"
    assert "incident_date" in result["error"]
