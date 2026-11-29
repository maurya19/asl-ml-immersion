"""MCP server exposing the insurance claim processing steps as tools.

Run with (from the ``adk-insurance-claim`` directory)::

    python -m insurance_agent.mcp_server

The server uses the MCP streamable HTTP transport on ``$PORT`` (default
4200); clients connect to ``http://localhost:4200/mcp``. It runs stateless
(no per-client session kept on the server), so it can sit behind a load
balancer or scale to zero. Every tool returns a
``ProcessingResult`` dump: ``{"success": bool, "data": {...}, "error": str|None}``.
"""

import os
from typing import Any, Dict

from mcp.server.fastmcp import FastMCP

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


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
