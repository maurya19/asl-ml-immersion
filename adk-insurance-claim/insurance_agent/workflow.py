"""
Deterministic insurance claim pipeline using the ADK 2.x graph Workflow API.

This is the static, straight-through baseline. The interactive root agent in
``agent.py`` is an LLM coordinator that reasons about which steps to run; this
graph runs every step in a fixed order and is used by ``process_claim()`` for
batch/API processing, debugging and as the reference in evaluations.

Each processing step is a node, and edges define the flow.

Graph::

    START
      -> parse_claim
           --"structured"-->   validate_claim
           --"unstructured"--> claim_extractor (Gemini) -> validate_claim
    validate_claim --"valid"--> ingest_claim
    ingest_claim   --"ingested"--> (policy_validation || fraud_check)   fan-out
    (policy_validation, fraud_check) -> validation_results (JoinNode)     fan-in
    validation_results -> calculate_payout -> decide_claim -> report_decision

    validate_claim / ingest_claim / calculate_payout --"rejected"--> report_decision

- Conditional routes (``Event(route=...)``) replace exceptions for
  rejections.
- Fan-out plus a ``JoinNode`` replace ``ParallelAgent``.
- Plain edges replace ``SequentialAgent``.
- Gemini is called only when the claim arrives as free text. A JSON claim is
  processed deterministically.

Dependencies:
- google-adk >= 2.0 (``google.adk.workflow``)
- pydantic
"""

import json
import logging
import os
import uuid
from typing import Any, Dict, List, Optional

from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.events.event import Event
from google.adk.runners import InMemoryRunner
from google.adk.workflow import JoinNode, Workflow
from google.genai import types
from pydantic import BaseModel, Field

from .subagents.data_ingestion import DataIngestionAgent
from .subagents.fraud_check import FraudCheckAgent
from .subagents.payout_estimator import PayoutEstimatorAgent
from .subagents.policy_validation import PolicyValidationAgent

logger = logging.getLogger(__name__)

MODEL = os.getenv("INSURANCE_AGENT_MODEL", "gemini-2.5-flash")

# Domain processors (deterministic business logic), one per step.
data_ingestion_agent = DataIngestionAgent()
policy_validation_agent = PolicyValidationAgent()
fraud_check_agent = FraudCheckAgent()
payout_estimator_agent = PayoutEstimatorAgent()


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------


class Vehicle(BaseModel):
    make: Optional[str] = None
    model: Optional[str] = None
    year: Optional[int] = None
    value: Optional[float] = None


class ClaimInput(BaseModel):
    """Structured claim extracted from a free-text message."""

    policy_number: Optional[str] = Field(
        default=None, description='Policy number, e.g. "POL-123456"'
    )
    claim_type: Optional[str] = Field(
        default=None, description='"auto", "home" or "health"'
    )
    claim_amount: Optional[float] = Field(
        default=None, description="Amount being claimed"
    )
    incident_date: Optional[str] = Field(
        default=None, description="Date of the incident (YYYY-MM-DD)"
    )
    incident_details: Optional[str] = Field(
        default=None, description="Description of the incident"
    )
    supporting_documents: List[str] = Field(default_factory=list)
    vehicle: Optional[Vehicle] = None


def _new_claim_id() -> str:
    return f"CLAIM-{str(uuid.uuid4())[:8].upper()}"


def _decision(claim_id: str, status: str, **extra: Any) -> Dict[str, Any]:
    """Build a claim decision.

    ``status`` is "approved", "rejected" or "requires_review".
    """
    return {"status": status, "claim_id": claim_id, "steps": {}, **extra}


# --------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------


def parse_claim(node_input: types.Content) -> Event:
    """Route JSON claims straight to validation and free text to Gemini."""
    text = "".join(p.text or "" for p in (node_input.parts or [])).strip()
    try:
        claim = json.loads(text)
    except json.JSONDecodeError:
        claim = None
    if isinstance(claim, dict):
        return Event(output=claim, route="structured")
    return Event(output=text, route="unstructured")


claim_extractor = LlmAgent(
    name="claim_extractor",
    model=MODEL,
    description="Extracts structured claim fields from a free-text message",
    instruction=(
        "You extract insurance claim data from the user's message. "
        "Fill in only the fields that the message states. Leave any field "
        "the message does not mention empty, and never invent values. "
        "Normalize dates to YYYY-MM-DD, and claim_type to auto, home or "
        "health."
    ),
    output_schema=ClaimInput,
)


def validate_claim(node_input: Dict[str, Any]) -> Event:
    """Assign a claim id and reject a missing or non-positive claim_amount."""
    claim = {k: v for k, v in dict(node_input or {}).items() if v is not None}
    claim.setdefault("claim_id", _new_claim_id())
    try:
        claim["claim_amount"] = float(claim.get("claim_amount"))
        if claim["claim_amount"] <= 0:
            raise ValueError
    except (TypeError, ValueError):
        return Event(
            output=_decision(
                claim["claim_id"],
                "rejected",
                error=(
                    f"Invalid claim_amount: {claim.get('claim_amount')!r} "
                    "(must be a positive number)"
                ),
            ),
            route="rejected",
        )
    return Event(output=claim, route="valid", state={"claim_data": claim})


async def ingest_claim(node_input: Dict[str, Any]) -> Event:
    """Extract and validate the claim's required fields."""
    result = await data_ingestion_agent.process(node_input)
    if not result.success:
        return Event(
            output=_decision(
                node_input["claim_id"],
                "rejected",
                error=f"Data ingestion failed: {result.error}",
            ),
            route="rejected",
        )
    ingested = result.data.get("ingested_claim", {})
    return Event(
        output=ingested, route="ingested", state={"ingested_claim": ingested}
    )


async def policy_validation(node_input: Dict[str, Any]) -> Dict[str, Any]:
    """Check the claim against the policy terms."""
    result = await policy_validation_agent.process(
        {"ingested_claim": node_input}
    )
    return result.data.get("policy_validation", {})


async def fraud_check(
    node_input: Dict[str, Any], claim_data: Dict[str, Any]
) -> Dict[str, Any]:
    """Score the claim for fraud. ``claim_data`` is read from session state."""
    result = await fraud_check_agent.process(
        {
            "ingested_claim": node_input,
            "claim_data": claim_data,
            "vehicle": claim_data.get("vehicle", {}),
        }
    )
    return result.data.get("fraud_analysis", {})


validation_results = JoinNode(
    name="validation_results",
    description="Waits for policy validation and fraud check to finish",
)


async def calculate_payout(
    node_input: Dict[str, Any],
    claim_data: Dict[str, Any],
    ingested_claim: Dict[str, Any],
) -> Event:
    """Estimate the payout from the merged validation results."""
    steps = {
        "data_ingestion": ingested_claim,
        "policy_validation": node_input.get("policy_validation", {}),
        "fraud_check": node_input.get("fraud_check", {}),
    }
    result = await payout_estimator_agent.process(
        {
            "claim_data": claim_data,
            "ingested_claim": ingested_claim,
            "policy_validation": steps["policy_validation"],
            "fraud_analysis": steps["fraud_check"],
        }
    )
    if result.success:
        payout = result.data.get("payout_estimation", {})
    elif "claim_denied" in result.data or result.data.get(
        "needs_manual_review"
    ):
        # A denial or a manual-review flag is an outcome, not a failure.
        payout = {"outcome": result.error, **result.data}
    else:
        return Event(
            output=_decision(
                claim_data["claim_id"],
                "rejected",
                steps=steps,
                error=f"Payout calculation failed: {result.error}",
            ),
            route="rejected",
        )
    return Event(
        output={**steps, "payout_estimation": payout},
        route="calculated",
        state={"payout_estimation": payout},
    )


def decide_claim(
    node_input: Dict[str, Any], claim_data: Dict[str, Any]
) -> Dict[str, Any]:
    """Combine the fraud and payout results into a final decision."""
    steps = node_input
    fraud = steps.get("fraud_check") or {}
    payout = steps.get("payout_estimation") or {}
    result = _decision(claim_data["claim_id"], "requires_review", steps=steps)

    risk_score = fraud.get("risk_score", 0)
    needs_review = fraud.get("needs_review", False)
    indicators = fraud.get("fraud_indicators") or []
    indicator_text = ", ".join(indicators)
    logger.info(
        "[FRAUD ANALYSIS] Risk Score: %s, Needs Review: %s",
        risk_score,
        needs_review,
    )

    if "claim_denied" in payout:
        result["status"] = "rejected"
        result["error"] = f"{payout.get('outcome')}: {payout['claim_denied']}"
    elif payout.get("needs_manual_review"):
        result["error"] = payout.get("outcome") or "Requires manual review"
    elif indicators and risk_score >= 0.7:
        result["status"] = "rejected"
        result["error"] = (
            f"Claim rejected due to high fraud risk (score: {risk_score}). "
            f"Indicators: {indicator_text}"
        )
    elif indicators and (needs_review or risk_score >= 0.4):
        result["error"] = (
            "Claim requires manual review due to potential "
            f"fraud indicators (score: {risk_score}). "
            f"Indicators: {indicator_text}"
        )
    elif payout.get("approved_amount", 0) > 0:
        result["status"] = "approved"
        result["approved_amount"] = payout["approved_amount"]
        result["currency"] = payout.get("currency", "USD")
        if indicators:
            result["warning"] = (
                "Claim approved but with fraud indicators "
                f"(score: {risk_score}). Indicators: {indicator_text}"
            )
    else:
        result["error"] = "Payout estimation failed or resulted in zero amount"
    return result


def _summary(decision: Dict[str, Any]) -> str:
    lines = [
        f"**Claim {decision['claim_id']}: {decision['status'].upper()}**"
    ]
    if decision["status"] == "approved":
        lines.append(
            f"Approved amount: {decision['approved_amount']:,.2f} "
            f"{decision.get('currency', 'USD')}"
        )
    for key in ("error", "warning"):
        if decision.get(key):
            lines.append(f"{key.capitalize()}: {decision[key]}")
    return "\n\n".join(lines)


def report_decision(node_input: Dict[str, Any]):
    """Show the decision in the chat and emit it as the workflow output."""
    yield Event(
        content=types.Content(
            role="model", parts=[types.Part(text=_summary(node_input))]
        ),
        state={"claim_decision": node_input},
    )
    yield Event(output=node_input)


# --------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------

claim_workflow = Workflow(
    name="insurance_claim_processor",
    description=(
        "Processes an insurance claim: ingestion, then policy validation and "
        "fraud check in parallel, then payout estimation and a decision"
    ),
    # Routed edges use the form (source, {route: target}).
    edges=[
        ("START", parse_claim),
        (
            parse_claim,
            {"structured": validate_claim, "unstructured": claim_extractor},
        ),
        (claim_extractor, validate_claim),
        (validate_claim, {"valid": ingest_claim, "rejected": report_decision}),
        # Fan-out: both checks run concurrently once ingestion succeeds.
        (
            ingest_claim,
            {
                "ingested": (policy_validation, fraud_check),
                "rejected": report_decision,
            },
        ),
        # Fan-in: the JoinNode waits for both checks.
        ((policy_validation, fraud_check), validation_results),
        (validation_results, calculate_payout),
        (
            calculate_payout,
            {"calculated": decide_claim, "rejected": report_decision},
        ),
        (decide_claim, report_decision),
    ],
)


# --------------------------------------------------------------------------
# Programmatic entry point (scripts, tests, debugging)
# --------------------------------------------------------------------------


async def process_claim(claim_data: Dict[str, Any]) -> Dict[str, Any]:
    """Run one claim through the workflow and return its decision.

    The claim is sent as JSON, so this path never calls Gemini.
    """
    app_name, user_id = "insurance_claims", "claims_processor"
    runner = InMemoryRunner(agent=claim_workflow, app_name=app_name)
    session = await runner.session_service.create_session(
        app_name=app_name, user_id=user_id
    )
    message = types.Content(
        role="user",
        parts=[types.Part(text=json.dumps(claim_data, default=str))],
    )
    decision: Dict[str, Any] = {}
    async for event in runner.run_async(
        user_id=user_id, session_id=session.id, new_message=message
    ):
        # The last output is the workflow's own (from report_decision).
        if isinstance(event.output, dict):
            decision = event.output
    return decision
