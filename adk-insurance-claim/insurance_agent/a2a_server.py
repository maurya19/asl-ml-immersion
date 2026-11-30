"""A2A (Agent2Agent) server exposing the claim processing agent.

Run with (from the ``adk-insurance-claim`` directory)::

    python -m insurance_agent.a2a_server

The agent card is served at
``http://localhost:8001/.well-known/agent-card.json`` and other A2A agents
send claims to ``http://localhost:8001``. Configure with:

- ``A2A_HOST``: host the server binds to and advertises in the agent card
  (default ``localhost``; set it to the public host when deploying).
- ``A2A_PORT``: port (default 8001).
- ``A2A_API_KEYS``: comma-separated keys; when set, every request but the
  agent card needs ``Authorization: Bearer <key>`` (see ``auth.py``).

The server supports streaming, polling and push notifications, and a claim
that needs an adjuster pauses its task (``input-required``); see
``a2a_app.py``. The agent is the same root agent ``adk web`` uses. Its ``process_claim``
tool runs the claim workflow, through the MCP server when
``INSURANCE_MCP_URL`` is set. The root agent calls Gemini, so the server
needs the Google credentials from ``.env`` (see ``.env.example``).
"""

import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    HTTPAuthSecurityScheme,
    SecurityRequirement,
    SecurityScheme,
)

# ``adk web`` loads insurance_agent/.env itself; do the same when running
# this module directly. Load it before the agent is imported.
load_dotenv(Path(__file__).with_name(".env"))

from .a2a_app import build_a2a_app  # noqa: E402  pylint: disable=wrong-import-position
from .auth import (  # noqa: E402  pylint: disable=wrong-import-position
    A2A_KEYS_ENV,
    BEARER_SCHEME_NAME,
    keys_from_env,
)
from .agent import root_agent  # noqa: E402  pylint: disable=wrong-import-position

A2A_HOST = os.environ.get("A2A_HOST", "localhost")
A2A_PORT = int(os.environ.get("A2A_PORT", 8001))



def build_agent_card(
    host: str = A2A_HOST, port: int = A2A_PORT, secured: bool = False
) -> AgentCard:
    """Agent card other agents discover this agent by.

    ADK would generate a card from the agent's tool docstring; this one
    states the skill and its tags and examples, which is what registries
    and other agents match on. ``secured`` declares that requests need a
    bearer key, so a client knows to send one before it calls.
    """
    card = AgentCard(
        name=root_agent.name,
        description=(
            "Processes insurance claims: ingests the claim, validates the "
            "policy, checks for fraud and estimates the payout, then returns "
            "a decision (approved, rejected or requires_review)."
        ),
        version="1.0.0",
        supported_interfaces=[
            AgentInterface(
                url=f"http://{host}:{port}",
                protocol_binding="JSONRPC",
                protocol_version="1.0",
            )
        ],
        capabilities=AgentCapabilities(
            streaming=True, push_notifications=True
        ),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=[
            AgentSkill(
                id="process_claim",
                name="Process insurance claim",
                description=(
                    "Send a claim as JSON (policy_number, claim_type, "
                    "claim_amount, incident_date, incident_details, "
                    "supporting_documents). Returns a decision with status, "
                    "claim_id and approved_amount. A claim the fraud check "
                    "flags pauses the task in the input-required state until "
                    "an adjuster's decision is sent as a follow-up message "
                    "on the same task. Supports streaming, polling and push "
                    "notifications."
                ),
                tags=["insurance", "claims", "fraud-check", "payout"],
                examples=[
                    '{"policy_number": "POL-123456", "claim_type": "auto", '
                    '"claim_amount": 1873.45, "incident_date": "2026-10-01", '
                    '"incident_details": "Rear-ended at a red light"}'
                ],
            )
        ],
    )
    if secured:
        card.security_schemes[BEARER_SCHEME_NAME].CopyFrom(
            SecurityScheme(
                http_auth_security_scheme=HTTPAuthSecurityScheme(
                    scheme="bearer",
                    description="API key issued by the claims team",
                )
            )
        )
        requirement = SecurityRequirement()
        requirement.schemes[BEARER_SCHEME_NAME].SetInParent()
        card.security_requirements.append(requirement)
    return card


API_KEYS = keys_from_env(A2A_KEYS_ENV)
a2a_app = build_a2a_app(
    root_agent, build_agent_card(secured=bool(API_KEYS)), api_keys=API_KEYS
)

if __name__ == "__main__":
    uvicorn.run(a2a_app, host=A2A_HOST, port=A2A_PORT)
