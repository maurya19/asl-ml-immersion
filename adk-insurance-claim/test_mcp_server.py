"""Tests for the insurance claim MCP server.

Run from the ``adk-insurance-claim`` directory::

    python -m pytest test_mcp_server.py -v

The tool tests call the server's tools in-process. The end-to-end test
starts the real server on a free port and checks that the claim workflow
gives the same result through MCP as it does in-process.
"""

import asyncio
import contextlib
import os
import socket
import subprocess
import sys
import time

import pytest

from insurance_agent.mcp_server import (
    check_fraud,
    estimate_payout,
    ingest_claim,
    mcp,
    validate_policy,
)

TOOL_NAMES = {"ingest_claim", "validate_policy", "check_fraud", "estimate_payout"}

CLAIM = {
    "claim_id": "TEST-1",
    "policy_number": "POL-123456",
    "claim_type": "Auto",
    "incident_date": "2026-10-01",
    "claim_amount": 1873.45,
    "incident_details": "Rear-ended at a red light; police report filed.",
    "supporting_documents": ["police_report.pdf", "photo1.jpg", "estimate.pdf"],
    "vehicle": {"make": "Honda", "model": "Civic", "year": 2021},
}


def run(coro):
    return asyncio.run(coro)


def test_server_lists_four_tools():
    tools = run(mcp.list_tools())
    assert {t.name for t in tools} == TOOL_NAMES


def test_ingest_claim_structures_data():
    result = run(ingest_claim(CLAIM))
    assert result["success"] is True
    ingested = result["data"]["ingested_claim"]
    assert ingested["claim_id"] == "TEST-1"
    assert ingested["claim_type"] == "auto"  # lower-cased
    assert ingested["additional_data"]["claim_amount"] == 1873.45


def test_ingest_claim_reports_missing_fields():
    result = run(ingest_claim({"claim_id": "X", "policy_number": "POL-1"}))
    assert result["success"] is False
    assert "claim_type" in result["error"]
    assert "incident_date" in result["error"]


def test_steps_chain_together():
    ingested = run(ingest_claim(CLAIM))["data"]["ingested_claim"]
    policy = run(validate_policy(ingested))
    fraud = run(check_fraud(ingested, CLAIM))
    assert policy["success"] is True
    assert fraud["success"] is True
    fraud_analysis = fraud["data"]["fraud_analysis"]
    assert 0 <= fraud_analysis["risk_score"] <= 1

    payout = run(
        estimate_payout(
            CLAIM,
            ingested,
            policy["data"]["policy_validation"],
            fraud_analysis,
        )
    )
    assert payout["success"] is True
    assert payout["data"]["payout_estimation"]["approved_amount"] > 0


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def run_mcp_server(**extra_env):
    """Start the MCP server on a free port; yield its URL; stop it after.

    The server never inherits MCP_API_KEYS from the caller's shell: pass it
    in ``extra_env`` to start a secured server.
    """
    port = _free_port()
    env = {k: v for k, v in os.environ.items() if k != "MCP_API_KEYS"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "insurance_agent.mcp_server"],
        env={**env, "PORT": str(port), **extra_env},
        cwd=os.path.dirname(os.path.abspath(__file__)),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.time() + 60
        while time.time() < deadline:
            if proc.poll() is not None:
                pytest.fail("MCP server exited during startup")
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                break
            except OSError:
                time.sleep(0.3)
        else:
            pytest.fail("MCP server did not start in time")
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.fixture
def server_url():
    with run_mcp_server() as url:
        yield url


@pytest.mark.parametrize(
    "claim",
    [
        CLAIM,
        {**CLAIM, "claim_amount": 900000, "supporting_documents": []},
        {k: v for k, v in CLAIM.items() if k != "incident_date"},
    ],
    ids=["normal", "high_fraud", "missing_field"],
)
def test_workflow_same_via_mcp_and_in_process(claim, server_url, monkeypatch):
    from insurance_agent import insurance_processor

    monkeypatch.delenv("INSURANCE_MCP_URL", raising=False)
    local = run(insurance_processor._process_claim_impl(dict(claim)))

    monkeypatch.setenv("INSURANCE_MCP_URL", server_url)
    via_mcp = run(insurance_processor._process_claim_impl(dict(claim)))

    assert via_mcp["status"] == local["status"]
    assert via_mcp["steps"] == local["steps"]
    assert via_mcp.get("approved_amount") == local.get("approved_amount")


def test_server_offers_coverage_rules_resource():
    resources = run(mcp.list_resources())
    assert [r.name for r in resources] == ["coverage_rules"]
    contents = list(run(mcp.read_resource("claims://coverage-rules")))
    text = contents[0].content
    assert "POL-" in text and "$500" in text and "adjuster" in text


def test_server_offers_claim_intake_prompt():
    prompts = run(mcp.list_prompts())
    assert [p.name for p in prompts] == ["claim_intake"]
    result = run(mcp.get_prompt("claim_intake"))
    text = result.messages[0].content.text
    assert "submit_claim_for_processing" in text and "coverage_rules" in text


def test_server_speaks_mcp_over_stdio():
    """Launched with --transport stdio, the server serves the same MCP API."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "insurance_agent.mcp_server", "--transport", "stdio"],
        cwd=os.path.dirname(os.path.abspath(__file__)),
    )

    async def go():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                resources = await session.list_resources()
                prompts = await session.list_prompts()
                ingested = await session.call_tool(
                    "ingest_claim", {"claim_data": CLAIM}
                )
        return tools, resources, prompts, ingested

    tools, resources, prompts, ingested = run(go())
    assert {t.name for t in tools.tools} == {
        "ingest_claim", "validate_policy", "check_fraud", "estimate_payout"
    }
    assert [str(r.uri) for r in resources.resources] == ["claims://coverage-rules"]
    assert [p.name for p in prompts.prompts] == ["claim_intake"]
    assert not ingested.isError
    assert CLAIM["claim_id"] in str(ingested.structuredContent or ingested.content)
