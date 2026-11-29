"""Client helpers for calling the insurance claim agent over A2A."""

import json
import os
from typing import Any, Dict

from google.adk.agents.remote_a2a_agent import (
    AGENT_CARD_WELL_KNOWN_PATH,
    RemoteA2aAgent,
)
from google.adk.runners import InMemoryRunner
from google.genai import types

DEFAULT_A2A_URL = "http://localhost:8001"


def a2a_url() -> str:
    """Base URL of the claim agent's A2A server (INSURANCE_A2A_URL)."""
    return os.environ.get("INSURANCE_A2A_URL") or DEFAULT_A2A_URL


def make_remote_claim_agent(base_url: str = "") -> RemoteA2aAgent:
    """Return an ADK agent that forwards work to the remote claim agent.

    Use it as a ``sub_agent`` of another ADK agent, or run it directly.
    """
    base_url = (base_url or a2a_url()).rstrip("/")
    return RemoteA2aAgent(
        name="remote_claim_processor",
        description="Processes insurance claims on a remote A2A agent",
        agent_card=f"{base_url}{AGENT_CARD_WELL_KNOWN_PATH}",
    )


async def submit_claim(claim: Dict[str, Any], base_url: str = "") -> str:
    """Send a claim to the remote claim agent and return its final reply."""
    app_name, user_id = "insurance_a2a_client", "a2a_client"
    runner = InMemoryRunner(
        agent=make_remote_claim_agent(base_url), app_name=app_name
    )
    session = await runner.session_service.create_session(
        app_name=app_name, user_id=user_id
    )
    message = types.Content(
        role="user", parts=[types.Part(text=json.dumps(claim))]
    )
    reply = ""
    async for event in runner.run_async(
        user_id=user_id, session_id=session.id, new_message=message
    ):
        if event.is_final_response() and event.content:
            reply = "".join(p.text or "" for p in event.content.parts)
    return reply
