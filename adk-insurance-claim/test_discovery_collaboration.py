"""Tests for agent discovery (registry) and A2A + MCP collaboration.

Run from the ``adk-insurance-claim`` directory::

    python -m pytest test_discovery_collaboration.py -v

No Google credentials are needed. The intake agent's LLM is replaced by a
scripted one, so the test exercises the real wiring: registry lookup, the
MCP tools on a real MCP server process, and the A2A call to a claim agent
served over HTTP.
"""

import asyncio
import json
from typing import AsyncGenerator

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types

from claim_intake_agent.agent import build_intake_agent
from insurance_agent import registry
from test_a2a_server import CLAIM, stand_in_server  # noqa: F401  (fixture)
from test_mcp_server import server_url  # noqa: F401  (fixture)


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def live_registry(tmp_path, monkeypatch, server_url, stand_in_server):  # noqa: F811
    """A registry file pointing at the live MCP server and A2A agent."""
    path = tmp_path / "registry.json"
    path.write_text(
        json.dumps(
            {
                "agents": [
                    {
                        "name": "claim_agent",
                        "url": stand_in_server,
                        "capabilities": ["claim_processing"],
                    }
                ],
                "mcp_servers": [
                    {
                        "name": "claim_steps",
                        "url": server_url,
                        "capabilities": ["claim_ingestion"],
                    }
                ],
            }
        )
    )
    monkeypatch.setenv(registry.REGISTRY_ENV, str(path))
    monkeypatch.delenv("INSURANCE_MCP_URL", raising=False)
    monkeypatch.delenv("INSURANCE_A2A_URL", raising=False)
    return path


# --- registry -------------------------------------------------------------


def test_default_registry_lists_claim_agent_and_mcp_tools():
    agents = registry.find(registry.AGENTS, "claim_processing")
    assert [a["name"] for a in agents] == ["insurance_claim_processor"]
    servers = registry.find(registry.MCP_SERVERS, "fraud_check")
    assert "check_fraud" in servers[0]["tools"]


def test_unknown_capability_is_not_found():
    assert registry.find(registry.AGENTS, "underwater_basket_weaving") == []
    with pytest.raises(LookupError):
        registry.resolve_url(registry.AGENTS, "underwater_basket_weaving")


def test_url_env_overrides_registry_url(monkeypatch):
    monkeypatch.setenv("INSURANCE_A2A_URL", "http://claims.example.com:9000/")
    url = registry.resolve_url(registry.AGENTS, "claim_processing")
    assert url == "http://claims.example.com:9000"


def test_discover_agent_card_fetches_live_card(live_registry):
    card = run(registry.discover_agent_card("claim_processing"))
    assert card["name"] == "direct_claim_agent"


def test_discover_agent_card_fails_when_agent_is_down(
    tmp_path, monkeypatch
):
    path = tmp_path / "registry.json"
    path.write_text(
        json.dumps(
            {
                "agents": [
                    {
                        "name": "down",
                        "url": "http://127.0.0.1:1",
                        "capabilities": ["claim_processing"],
                    }
                ]
            }
        )
    )
    monkeypatch.setenv(registry.REGISTRY_ENV, str(path))
    monkeypatch.delenv("INSURANCE_A2A_URL", raising=False)
    with pytest.raises(Exception):
        run(registry.discover_agent_card("claim_processing"))


# --- collaboration --------------------------------------------------------


class ScriptedLlm(BaseLlm):
    """Plays the intake agent's LLM: ingest, hand off over A2A, then report."""

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        last = llm_request.contents[-1].parts[0]
        reply = last.function_response
        if reply is None:
            part = types.Part.from_function_call(
                name="ingest_claim", args={"claim_data": CLAIM}
            )
        elif reply.name == "ingest_claim":
            part = types.Part.from_function_call(
                name="remote_claim_processor",
                args={"request": json.dumps(CLAIM)},
            )
        else:
            decision = json.dumps(reply.response)
            part = types.Part(text=f"Decision: {decision}")
        yield LlmResponse(content=types.Content(role="model", parts=[part]))


def test_intake_agent_uses_mcp_tools_and_a2a_agent(live_registry):
    agent = build_intake_agent(model=ScriptedLlm(model="scripted"))

    async def go():
        runner = InMemoryRunner(agent=agent, app_name="intake_test")
        session = await runner.session_service.create_session(
            app_name="intake_test", user_id="customer"
        )
        message = types.Content(
            role="user", parts=[types.Part(text="I need to file a claim")]
        )
        calls, reply = [], ""
        async for event in runner.run_async(
            user_id="customer", session_id=session.id, new_message=message
        ):
            calls += [c.name for c in event.get_function_calls()]
            if event.is_final_response() and event.content:
                reply = event.content.parts[0].text
        return calls, reply

    calls, reply = run(go())
    assert calls == ["ingest_claim", "remote_claim_processor"]
    # The decision came back through A2A from the claim agent.
    assert "A2A-TEST-1" in reply and "approved" in reply


def test_intake_agent_cannot_be_built_without_a_claim_agent(
    tmp_path, monkeypatch
):
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"agents": [], "mcp_servers": []}))
    monkeypatch.setenv(registry.REGISTRY_ENV, str(path))
    with pytest.raises(LookupError):
        build_intake_agent(model=ScriptedLlm(model="scripted"))
