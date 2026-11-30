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
from typing import AsyncGenerator, List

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
                        "stdio": {
                            "command": "python",
                            "args": [
                                "-m",
                                "insurance_agent.mcp_server",
                                "--transport",
                                "stdio",
                            ],
                        },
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


# Every request the scripted LLM received, so tests can inspect what the
# agent sent it (instruction, loaded MCP resources).
REQUESTS: List[LlmRequest] = []


class ScriptedLlm(BaseLlm):
    """Plays the intake agent's LLM: ingest, load the coverage rules, hand the
    claim to the A2A agent, then report."""

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        REQUESTS.append(llm_request)
        # The newest tool response anywhere in the history: after
        # load_mcp_resource, ADK appends the resource text after it.
        replies = [
            part.function_response
            for content in llm_request.contents
            for part in content.parts or []
            if part.function_response
        ]
        reply = replies[-1] if replies else None
        if reply is None:
            part = types.Part.from_function_call(
                name="ingest_claim", args={"claim_data": CLAIM}
            )
        elif reply.name == "ingest_claim":
            part = types.Part.from_function_call(
                name="load_mcp_resource",
                args={"resource_names": ["coverage_rules"]},
            )
        elif reply.name == "load_mcp_resource":
            part = types.Part.from_function_call(
                name="submit_claim_for_processing", args={"claim": CLAIM}
            )
        else:
            decision = json.dumps(reply.response)
            part = types.Part(text=f"Decision: {decision}")
        yield LlmResponse(content=types.Content(role="model", parts=[part]))


def test_intake_agent_uses_mcp_tools_and_a2a_agent(live_registry):
    REQUESTS.clear()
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
    assert calls == [
        "ingest_claim",
        "load_mcp_resource",
        "submit_claim_for_processing",
    ]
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


def test_intake_agent_gets_instructions_and_rules_from_mcp(live_registry):
    """The MCP prompt is the agent's instruction; the MCP resource is loaded."""
    REQUESTS.clear()
    test_intake_agent_uses_mcp_tools_and_a2a_agent(live_registry)
    first = REQUESTS[0]
    # Instruction came from the server's `claim_intake` prompt.
    assert "intake agent for an insurance company" in str(
        first.config.system_instruction
    )
    # ADK puts a loaded resource in the next LLM request only: the request
    # right after load_mcp_resource carries the coverage rules.
    with_rules = [r for r in REQUESTS if "Resource coverage_rules is:" in str(r.contents)]
    assert len(with_rules) == 1
    assert "A policy number must start with" in str(with_rules[0].contents)


def test_new_claim_id_is_unique_and_well_formed():
    import re

    from claim_intake_agent.agent import new_claim_id

    ids = {new_claim_id() for _ in range(50)}
    assert len(ids) == 50
    assert all(re.fullmatch(r"CLAIM-[0-9A-F]{8}", i) for i in ids)


def test_intake_agent_over_stdio_mcp(live_registry, monkeypatch):
    """Same collaboration, but the agent launches the MCP server itself."""
    monkeypatch.setenv(registry.MCP_TRANSPORT_ENV, "stdio")
    params = registry.mcp_connection_params("claim_ingestion")
    assert params.server_params.args[-2:] == ["--transport", "stdio"]
    test_intake_agent_uses_mcp_tools_and_a2a_agent(live_registry)


def test_stdio_needs_a_stdio_block(tmp_path, monkeypatch):
    path = tmp_path / "registry.json"
    path.write_text(
        json.dumps(
            {
                "mcp_servers": [
                    {
                        "name": "http_only",
                        "url": "http://localhost:1/mcp",
                        "capabilities": ["claim_ingestion"],
                    }
                ]
            }
        )
    )
    monkeypatch.setenv(registry.REGISTRY_ENV, str(path))
    monkeypatch.setenv(registry.MCP_TRANSPORT_ENV, "stdio")
    with pytest.raises(LookupError):
        registry.mcp_connection_params("claim_ingestion")
