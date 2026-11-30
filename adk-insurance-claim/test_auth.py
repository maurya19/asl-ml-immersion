"""Tests for bearer-token authentication on the A2A and MCP servers.

Run from the ``adk-insurance-claim`` directory::

    python -m pytest test_auth.py -v

No Google credentials are needed: the A2A server serves the stand-in agent
from ``test_long_running.py`` and the intake agent's LLM is scripted.
"""

import asyncio
import json

import httpx
import pytest
from google.adk.tools.mcp_tool import McpToolset

from insurance_agent import registry
from insurance_agent.a2a_app import build_a2a_app
from insurance_agent.a2a_client import get_claim_status, stream_claim, submit_claim
from insurance_agent.a2a_server import build_agent_card
from insurance_agent.auth import (
    A2A_TOKEN_ENV,
    MCP_TOKEN_ENV,
    BearerAuthMiddleware,
)
from insurance_agent.mcp_client import call_tool
from test_a2a_server import CLAIM
from test_long_running import ReviewingClaimAgent, _free_port, _serve
from test_mcp_server import run_mcp_server

KEY, OLD_KEY = "test-key-1", "test-key-0"


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def secured_a2a_url(monkeypatch):
    """A2A server that accepts KEY and OLD_KEY (a rotation in progress)."""
    monkeypatch.delenv(A2A_TOKEN_ENV, raising=False)
    port = _free_port()
    app = build_a2a_app(
        ReviewingClaimAgent(name="reviewing_agent", description="Test agent"),
        build_agent_card("127.0.0.1", port, secured=True),
        api_keys=[KEY, OLD_KEY],
    )
    server, thread = _serve(app, port)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture
def secured_mcp_url(monkeypatch):
    monkeypatch.delenv(MCP_TOKEN_ENV, raising=False)
    with run_mcp_server(MCP_API_KEYS=KEY) as url:
        yield url


# --- A2A ----------------------------------------------------------------------


def test_agent_card_is_public_and_declares_bearer(secured_a2a_url):
    response = httpx.get(f"{secured_a2a_url}/.well-known/agent-card.json")
    assert response.status_code == 200
    card = response.json()
    assert card["securitySchemes"]["bearer"]["httpAuthSecurityScheme"]["scheme"] == "bearer"
    assert card["securityRequirements"] == [{"schemes": {"bearer": {}}}]


def test_open_card_declares_no_security():
    card = build_agent_card()
    assert not card.security_schemes and not card.security_requirements


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong"}, {"Authorization": f"Basic {KEY}"}],
    ids=["no_token", "wrong_token", "wrong_scheme"],
)
def test_a2a_rpc_rejects_missing_or_bad_token(secured_a2a_url, headers):
    body = {"jsonrpc": "2.0", "id": 1, "method": "GetTask", "params": {"id": "x"}}
    response = httpx.post(f"{secured_a2a_url}/", json=body, headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"].startswith("Bearer")


def test_a2a_client_without_token_is_refused(secured_a2a_url):
    async def go():
        return [u async for u in stream_claim(CLAIM, secured_a2a_url)]

    with pytest.raises(Exception):
        run(go())


@pytest.mark.parametrize("key", [KEY, OLD_KEY], ids=["new_key", "old_key"])
def test_a2a_client_with_token_works(secured_a2a_url, monkeypatch, key):
    monkeypatch.setenv(A2A_TOKEN_ENV, key)

    async def go():
        updates = [u async for u in stream_claim(CLAIM, secured_a2a_url)]
        polled = await get_claim_status(updates[-1].task_id, secured_a2a_url)
        return updates, polled

    updates, polled = run(go())
    assert updates[-1].state == "COMPLETED"
    assert any('"approved"' in u.text for u in updates)
    assert polled.state == "COMPLETED" and '"approved"' in polled.text


def test_remote_a2a_agent_sends_token(secured_a2a_url, monkeypatch):
    """The RemoteA2aAgent path (submit_claim) also authenticates."""
    monkeypatch.setenv(A2A_TOKEN_ENV, KEY)
    result = json.loads(run(submit_claim(CLAIM, secured_a2a_url)))
    assert result["status"] == "approved"


# --- MCP ----------------------------------------------------------------------


def test_mcp_endpoint_rejects_missing_token(secured_mcp_url):
    response = httpx.post(
        secured_mcp_url,
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        headers={"Accept": "application/json, text/event-stream"},
    )
    assert response.status_code == 401


def test_workflow_mcp_client_needs_token(secured_mcp_url, monkeypatch):
    monkeypatch.setenv("INSURANCE_MCP_URL", secured_mcp_url)
    with pytest.raises(Exception):
        run(call_tool("ingest_claim", {"claim_data": CLAIM}))
    monkeypatch.setenv(MCP_TOKEN_ENV, KEY)
    result = run(call_tool("ingest_claim", {"claim_data": CLAIM}))
    assert result["success"] is True


def test_adk_mcp_toolset_sends_token(secured_mcp_url, tmp_path, monkeypatch):
    """Connection params from the registry carry the token to McpToolset."""
    path = tmp_path / "registry.json"
    path.write_text(
        json.dumps(
            {
                "mcp_servers": [
                    {
                        "name": "steps",
                        "url": secured_mcp_url,
                        "capabilities": ["claim_ingestion"],
                    }
                ]
            }
        )
    )
    monkeypatch.setenv(registry.REGISTRY_ENV, str(path))
    monkeypatch.delenv("INSURANCE_MCP_URL", raising=False)
    monkeypatch.setenv(MCP_TOKEN_ENV, KEY)

    async def go():
        toolset = McpToolset(
            connection_params=registry.mcp_connection_params("claim_ingestion")
        )
        try:
            return sorted(t.name for t in await toolset.get_tools())
        finally:
            await toolset.close()

    assert run(go()) == [
        "check_fraud", "estimate_payout", "ingest_claim", "validate_policy"
    ]


# --- Both, end to end ---------------------------------------------------------


def test_intake_agent_against_secured_servers(
    secured_a2a_url, secured_mcp_url, tmp_path, monkeypatch
):
    """The whole collaboration still works with both servers locked down."""
    from test_discovery_collaboration import (
        test_intake_agent_uses_mcp_tools_and_a2a_agent,
    )

    path = tmp_path / "registry.json"
    path.write_text(
        json.dumps(
            {
                "agents": [
                    {
                        "name": "claim_agent",
                        "url": secured_a2a_url,
                        "capabilities": ["claim_processing"],
                    }
                ],
                "mcp_servers": [
                    {
                        "name": "claim_steps",
                        "url": secured_mcp_url,
                        "capabilities": ["claim_ingestion"],
                    }
                ],
            }
        )
    )
    monkeypatch.setenv(registry.REGISTRY_ENV, str(path))
    for var in ("INSURANCE_MCP_URL", "INSURANCE_A2A_URL", "INSURANCE_MCP_TRANSPORT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(A2A_TOKEN_ENV, KEY)
    monkeypatch.setenv(MCP_TOKEN_ENV, KEY)
    test_intake_agent_uses_mcp_tools_and_a2a_agent(path)


# --- Middleware unit ----------------------------------------------------------


def test_middleware_without_keys_lets_everything_through():
    calls = []

    async def app(scope, receive, send):
        calls.append(scope["path"])

    middleware = BearerAuthMiddleware(app, keys=[])
    run(middleware({"type": "http", "path": "/", "headers": []}, None, None))
    assert calls == ["/"]
