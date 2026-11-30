"""MCP server exposing the insurance claim processing steps as tools.

Run with (from the ``adk-insurance-claim`` directory)::

    python -m insurance_agent.mcp_server

By default the server uses the MCP streamable HTTP transport on ``$PORT``
(default 4200); clients connect to ``http://localhost:4200/mcp``. Pass
``--transport stdio`` (or set ``MCP_TRANSPORT=stdio``) to speak MCP over
standard input and output instead, for a client that launches the server as
a child process; nothing else may write to stdout then, and logs go to
stderr. Over HTTP, set ``MCP_API_KEYS`` to require a bearer key (see
``auth.py``). Over HTTP the server runs stateless
(no per-client session kept on the server), so it can sit behind a load
balancer or scale to zero. Every tool returns a
``ProcessingResult`` dump: ``{"success": bool, "data": {...}, "error": str|None}``.
"""

import argparse
import os
from typing import Any, Dict

import uvicorn
from mcp.server.fastmcp import FastMCP

from .auth import MCP_KEYS_ENV, BearerAuthMiddleware, keys_from_env

from .subagents.data_ingestion import DataIngestionAgent
from .subagents.fraud_check import FraudCheckAgent
from .subagents.payout_estimator import PayoutEstimatorAgent
from .subagents.policy_validation import PolicyValidationAgent

mcp = FastMCP(
    name="Insurance Claim MCP Server",
    instructions="""
    Tools for processing an insurance claim step by step:
    1. ingest_claim(claim_data) -> data["ingested_claim"]
    2. validate_policy(ingested_claim) -> data["policy_validation"]
       check_fraud(ingested_claim, claim_data) -> data["fraud_analysis"]
       (steps 2 can run in parallel)
    3. estimate_payout(claim_data, ingested_claim, policy_validation,
       fraud_analysis) -> data["payout_estimation"]
    Each tool returns {"success", "data", "error"}.
    """,
    host="0.0.0.0",
    port=int(os.environ.get("PORT", 4200)),
    stateless_http=True,
)

_data_ingestion = DataIngestionAgent()
_policy_validation = PolicyValidationAgent()
_fraud_check = FraudCheckAgent()
_payout_estimator = PayoutEstimatorAgent()


@mcp.tool()
async def ingest_claim(claim_data: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and structure raw claim data.

    Args:
        claim_data: Raw claim. Must contain claim_id, policy_number,
            claim_type and incident_date; other keys are kept as
            additional data.

    Returns:
        {"success", "data": {"ingested_claim": {...}}, "error"}. On success
        the ingested claim has claim_id, policy_number, claim_type (lower
        case), incident_date and additional_data.
    """
    return (await _data_ingestion.process(claim_data)).model_dump()


@mcp.tool()
async def validate_policy(ingested_claim: Dict[str, Any]) -> Dict[str, Any]:
    """Verify an ingested claim against its policy terms.

    Args:
        ingested_claim: The "ingested_claim" dict returned by ingest_claim.

    Returns:
        {"success", "data": {"policy_validation": {...}}, "error"}.
    """
    result = await _policy_validation.process(
        {"ingested_claim": ingested_claim}
    )
    return result.model_dump()


@mcp.tool()
async def check_fraud(
    ingested_claim: Dict[str, Any], claim_data: Dict[str, Any]
) -> Dict[str, Any]:
    """Analyze a claim for potential fraud.

    Args:
        ingested_claim: The "ingested_claim" dict returned by ingest_claim.
        claim_data: The original raw claim (its "vehicle" details are used
            for auto claims).

    Returns:
        {"success", "data": {"fraud_analysis": {...}}, "error"}, where the
        analysis includes risk_score, needs_review and fraud_indicators.
    """
    result = await _fraud_check.process(
        {
            "ingested_claim": ingested_claim,
            "claim_data": claim_data,
            "vehicle": claim_data.get("vehicle", {}),
        }
    )
    return result.model_dump()


@mcp.tool()
async def estimate_payout(
    claim_data: Dict[str, Any],
    ingested_claim: Dict[str, Any],
    policy_validation: Dict[str, Any],
    fraud_analysis: Dict[str, Any],
) -> Dict[str, Any]:
    """Calculate the payout for a claim from the earlier steps' results.

    Args:
        claim_data: The original raw claim.
        ingested_claim: Output of ingest_claim.
        policy_validation: Output of validate_policy.
        fraud_analysis: Output of check_fraud.

    Returns:
        {"success", "data", "error"}. On success data holds
        "payout_estimation"; a denial or manual-review outcome is reported
        with success false and "claim_denied" / "needs_manual_review" in
        data.
    """
    result = await _payout_estimator.process(
        {
            "claim_data": claim_data,
            "ingested_claim": ingested_claim,
            "policy_validation": policy_validation,
            "fraud_analysis": fraud_analysis,
        }
    )
    return result.model_dump()


@mcp.resource(
    "claims://coverage-rules",
    name="coverage_rules",
    description="Coverage rules the claim steps apply: valid policies, covered claim types, payout limits, deductible and when a claim goes to manual review.",
    mime_type="text/markdown",
)
def coverage_rules() -> str:
    """Coverage rules as text a person or an LLM can read.

    These mirror the rules in the policy validation, fraud check and payout
    steps; update both together.
    """
    return """# Coverage rules

- A policy number must start with `POL-`.
- Covered claim types: `auto`, `home`, `health`.
- Maximum payout per claim: auto $50,000, home $500,000, health $100,000
  (any other type $10,000).
- A $500 deductible is subtracted from every payout.
- A claim the fraud check flags for review is not decided automatically: it
  waits for a claims adjuster to approve or reject it.
- A claim with a missing field or a claim_amount that is not a positive
  number is rejected.
"""


@mcp.prompt(
    name="claim_intake",
    description="Instructions for an agent that collects a claim from a customer and gets it processed.",
)
def claim_intake() -> str:
    """The intake agent's instructions, kept next to the tools they describe."""
    return """
You are the intake agent for an insurance company. You collect a claim from
the customer and hand it to the claim processor; you never decide a claim
yourself. The coverage rules are available as the load_mcp_resource resource
`coverage_rules`; load it before answering any question about what is covered.

1. Ask for anything missing: policy_number, claim_type (auto, home or
   health), claim_amount, incident_date (YYYY-MM-DD) and incident_details.
   Supporting documents and vehicle details are optional (for a vehicle, ask
   for make, model and year). Never ask the customer for a claim_id: call
   new_claim_id once to get one and use it for the whole claim.
2. Call ingest_claim with the claim data. If it reports an error such as
   missing fields, ask the customer for them and try again.
3. Call validate_policy with the ingested claim. If the policy is not valid,
   tell the customer why and stop.
4. Call submit_claim_for_processing with `claim` set to the original flat
   claim as a JSON object: claim_id, policy_number, claim_type, claim_amount,
   incident_date, incident_details and any supporting_documents or vehicle,
   all at the top level. vehicle must be an object with make, model and year
   (for example {"make": "Honda", "model": "Civic", "year": 2021}), never a
   string. Do not send the output of ingest_claim or validate_policy; the
   processor repeats those steps itself.
5. Tell the customer the outcome. If status is "completed", give the decision
   in message: approved (with the amount) or rejected (with the reason). If
   status is "waiting_for_adjuster", say a claims adjuster must review the
   claim before it is decided, and give the claim_id; do not say it is
   approved or rejected. If the customer later asks about that claim, call
   check_claim_status with its claim_task_id and report the result.
"""


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Insurance claim MCP server")
    parser.add_argument(
        "--transport",
        choices=["streamable-http", "stdio"],
        default=os.environ.get("MCP_TRANSPORT", "streamable-http"),
        help="MCP transport (default: streamable-http, or $MCP_TRANSPORT)",
    )
    transport = parser.parse_args(argv).transport
    if transport == "stdio":
        mcp.run(transport="stdio")
        return
    app = BearerAuthMiddleware(
        mcp.streamable_http_app(),
        keys_from_env(MCP_KEYS_ENV),
        name="MCP server",
    )
    uvicorn.run(
        app,
        host=mcp.settings.host,
        port=mcp.settings.port,
        log_level=mcp.settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
