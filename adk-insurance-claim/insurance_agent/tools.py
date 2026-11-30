"""
Tools for the LLM claims coordinator.

The coordinator (``agent.py``) decides which step to run next. The tools do the
work and enforce the business rules:

- Each tool wraps one of the existing deterministic processors in
  ``subagents/`` without changing it.
- Tools read their inputs from session state and write their results back.
  The model passes claim facts once, to ``ingest_claim``. After that it never
  supplies numbers, so it cannot change an amount or a score between steps.
- Tools check their prerequisites and return an ``error`` the model can act on
  ("run check_policy first") instead of raising.
- ``finalize_decision`` is the guardrail. The model proposes a status and a
  rationale. The code checks the proposal against the evidence in state,
  takes the approved amount from the payout estimate, and asks a human to
  confirm high-value approvals.
"""

import logging
import os
from typing import Any, Dict, List, Literal, Optional

from google.adk.tools import FunctionTool, ToolContext

from .workflow import (
    Vehicle,
    _decision,
    _new_claim_id,
    _summary,
    data_ingestion_agent,
    fraud_check_agent,
    payout_estimator_agent,
    policy_validation_agent,
)

logger = logging.getLogger(__name__)

# Approvals above this amount need a human to confirm them.
APPROVAL_CONFIRMATION_THRESHOLD = float(
    os.getenv("CLAIM_APPROVAL_CONFIRMATION_THRESHOLD", "10000")
)
# Fraud score at or above which a claim cannot be approved.
HIGH_FRAUD_RISK = 0.7
# Fraud score at or above which a claim with indicators needs review.
ELEVATED_FRAUD_RISK = 0.4

# Session state keys. Every claim starts by clearing the per-claim keys.
CLAIM_DATA = "claim_data"
INGESTED_CLAIM = "ingested_claim"
INGESTION_ERROR = "ingestion_error"
POLICY_VALIDATION = "policy_validation"
FRAUD_CHECK = "fraud_check"
FRAUD_INVESTIGATION = "fraud_investigation"
PAYOUT_ESTIMATION = "payout_estimation"
CLAIM_DECISION = "claim_decision"
_PER_CLAIM_KEYS = (
    CLAIM_DATA,
    INGESTED_CLAIM,
    INGESTION_ERROR,
    POLICY_VALIDATION,
    FRAUD_CHECK,
    FRAUD_INVESTIGATION,
    PAYOUT_ESTIMATION,
    CLAIM_DECISION,
)


def _get(tool_context: ToolContext, key: str) -> Any:
    return tool_context.state.get(key)


def _require_ingested(tool_context: ToolContext) -> Optional[Dict[str, Any]]:
    if not _get(tool_context, INGESTED_CLAIM):
        return {"error": "No claim has been ingested yet. Call ingest_claim first."}
    return None


# --------------------------------------------------------------------------
# Fact-gathering tools
# --------------------------------------------------------------------------


async def ingest_claim(
    tool_context: ToolContext,
    policy_number: Optional[str] = None,
    claim_type: Optional[str] = None,
    claim_amount: Optional[float] = None,
    incident_date: Optional[str] = None,
    incident_details: Optional[str] = None,
    supporting_documents: Optional[List[str]] = None,
    vehicle: Optional[Vehicle] = None,
    policy_start_date: Optional[str] = None,
    previous_claims: Optional[int] = None,
) -> Dict[str, Any]:
    """Register a new claim and validate its required fields.

    Call this first for every new claim, with only the facts the claimant
    stated. Never guess a value. Calling it again starts the claim over, so
    call it again with all the fields once the claimant supplies missing ones.

    Args:
        policy_number: Policy number, e.g. "POL-123456".
        claim_type: The type of claim as the claimant states it, e.g.
            "auto", "home", "health" or "travel". Pass any type as stated;
            check_policy decides whether it is covered.
        claim_amount: Amount being claimed, as a positive number.
        incident_date: Date of the incident, YYYY-MM-DD.
        incident_details: The claimant's description of the incident.
        supporting_documents: File names of the supporting documents.
        vehicle: Make, model, year and value of the vehicle (auto claims).
        policy_start_date: Date the policy started, YYYY-MM-DD, if stated.
        previous_claims: Number of earlier claims on the policy, if stated.

    Returns:
        status "ingested" with the claim id, "incomplete" with the missing
        fields to ask the claimant for, or "invalid" with the reason.
    """
    for key in _PER_CLAIM_KEYS:
        tool_context.state[key] = None

    claim: Dict[str, Any] = {
        "claim_id": _new_claim_id(),
        "policy_number": policy_number,
        "claim_type": claim_type.lower() if claim_type else None,
        "claim_amount": claim_amount,
        "incident_date": incident_date,
        "incident_details": incident_details,
        "supporting_documents": supporting_documents or [],
        "vehicle": vehicle.model_dump(exclude_none=True) if vehicle else None,
        "policy_start_date": policy_start_date,
        "previous_claims": previous_claims,
    }
    claim = {k: v for k, v in claim.items() if v is not None}

    required = ("policy_number", "claim_type", "claim_amount", "incident_date")
    missing = [field for field in required if field not in claim]
    if missing:
        error = f"Missing required fields: {', '.join(missing)}"
        tool_context.state[INGESTION_ERROR] = error
        return {
            "status": "incomplete",
            "missing_fields": missing,
            "next_step": "Ask the claimant for the missing fields.",
        }

    if claim["claim_amount"] <= 0:
        error = f"Invalid claim_amount: {claim['claim_amount']!r} (must be positive)"
        tool_context.state[INGESTION_ERROR] = error
        return {"status": "invalid", "error": error}

    result = await data_ingestion_agent.process(claim)
    if not result.success:
        error = f"Data ingestion failed: {result.error}"
        tool_context.state[INGESTION_ERROR] = error
        return {"status": "invalid", "error": error}

    ingested = result.data.get("ingested_claim", {})
    tool_context.state[CLAIM_DATA] = claim
    tool_context.state[INGESTED_CLAIM] = ingested
    return {"status": "ingested", "claim_id": claim["claim_id"], "claim": ingested}


async def check_policy(tool_context: ToolContext) -> Dict[str, Any]:
    """Check the ingested claim against the policy terms.

    Returns:
        is_valid (the policy exists and is active) and claim_type_covered.
    """
    if error := _require_ingested(tool_context):
        return error
    result = await policy_validation_agent.process(
        {"ingested_claim": _get(tool_context, INGESTED_CLAIM)}
    )
    # An invalid policy comes back as success=False *with* a validation
    # result; that is an outcome. Only a missing result is a failure.
    validation = result.data.get("policy_validation")
    if not validation:
        return {"error": f"Policy validation failed: {result.error}"}
    tool_context.state[POLICY_VALIDATION] = validation
    return validation


async def run_fraud_check(tool_context: ToolContext) -> Dict[str, Any]:
    """Score the ingested claim for fraud with the rules-based fraud model.

    Returns:
        risk_score (0 to 1), risk_level, fraud_indicators, needs_review and
        the model's recommendation.
    """
    if error := _require_ingested(tool_context):
        return error
    claim_data = _get(tool_context, CLAIM_DATA) or {}
    result = await fraud_check_agent.process(
        {
            "ingested_claim": _get(tool_context, INGESTED_CLAIM),
            "claim_data": claim_data,
            "vehicle": claim_data.get("vehicle", {}),
        }
    )
    # On a processing error the processor returns a flat, maximum-risk result.
    analysis = result.data.get("fraud_analysis") or result.data
    tool_context.state[FRAUD_CHECK] = analysis
    risk = result.data.get("risk_assessment") or {}
    return {
        "risk_score": analysis.get("risk_score"),
        "risk_level": risk.get("risk_level"),
        "fraud_indicators": analysis.get("fraud_indicators", []),
        "needs_review": analysis.get("needs_review", False),
        "recommendation": analysis.get("recommendation"),
        "key_findings": risk.get("key_findings", []),
    }


async def estimate_payout(tool_context: ToolContext) -> Dict[str, Any]:
    """Estimate the payout after policy limits and the deductible.

    Requires check_policy and run_fraud_check to have run.

    Returns:
        approved_amount and currency, or claim_denied / needs_manual_review
        when the policy or fraud results rule out an automatic payout.
    """
    if error := _require_ingested(tool_context):
        return error
    policy = _get(tool_context, POLICY_VALIDATION)
    fraud = _get(tool_context, FRAUD_CHECK)
    if not policy or not fraud:
        return {"error": "Run check_policy and run_fraud_check before estimate_payout."}

    result = await payout_estimator_agent.process(
        {
            "claim_data": _get(tool_context, CLAIM_DATA),
            "ingested_claim": _get(tool_context, INGESTED_CLAIM),
            "policy_validation": policy,
            "fraud_analysis": fraud,
        }
    )
    if result.success:
        payout = result.data.get("payout_estimation", {})
    elif "claim_denied" in result.data or result.data.get("needs_manual_review"):
        # A denial or a manual-review flag is an outcome, not a failure.
        payout = {"outcome": result.error, **result.data}
    else:
        return {"error": f"Payout calculation failed: {result.error}"}
    tool_context.state[PAYOUT_ESTIMATION] = payout
    return payout


# --------------------------------------------------------------------------
# Decision guardrail
# --------------------------------------------------------------------------


def _check_proposal(
    status: str, state: Dict[str, Any]
) -> tuple[Optional[str], Dict[str, Any]]:
    """Check a proposed status against the evidence in state.

    Returns (error, extra). ``error`` is None when the proposal is allowed;
    ``extra`` holds the fields the code adds to the decision.
    """
    ingestion_error = state.get(INGESTION_ERROR)
    policy = state.get(POLICY_VALIDATION) or {}
    fraud = state.get(FRAUD_CHECK) or {}
    payout = state.get(PAYOUT_ESTIMATION) or {}
    investigation = state.get(FRAUD_INVESTIGATION) or {}

    risk_score = float(fraud.get("risk_score") or 0)
    indicators = fraud.get("fraud_indicators") or []
    policy_failed = bool(policy) and not (
        policy.get("is_valid") and policy.get("claim_type_covered")
    )

    if status == "requires_review":
        # Escalating to a human is always allowed.
        return None, {}

    if status == "rejected":
        if ingestion_error and "Missing required fields" not in ingestion_error:
            return None, {}
        if policy_failed or "claim_denied" in payout:
            return None, {}
        if indicators and risk_score >= ELEVATED_FRAUD_RISK:
            return None, {}
        if investigation.get("recommended_action") == "reject":
            return None, {}
        if ingestion_error:
            return (
                "A claim with missing fields cannot be rejected. Ask the "
                "claimant for the missing fields, or use requires_review.",
                {},
            )
        return (
            "The evidence does not support a rejection: the policy is valid "
            "and the fraud risk is low. Approve the claim or use "
            "requires_review.",
            {},
        )

    # status == "approved"
    if ingestion_error or not state.get(INGESTED_CLAIM):
        return "A claim that has not been ingested cannot be approved.", {}
    if not policy or not fraud or not payout:
        return (
            "Run check_policy, run_fraud_check and estimate_payout before "
            "approving.",
            {},
        )
    if policy_failed or "claim_denied" in payout:
        return "The policy does not cover this claim, so it cannot be approved.", {}
    if risk_score >= HIGH_FRAUD_RISK:
        return (
            f"Fraud risk {risk_score} is at or above {HIGH_FRAUD_RISK}; the "
            "claim cannot be approved. Reject it or use requires_review.",
            {},
        )
    if payout.get("needs_manual_review") or (
        indicators and (fraud.get("needs_review") or risk_score >= ELEVATED_FRAUD_RISK)
    ):
        return (
            "Fraud indicators require a human review before any payout. Use "
            "requires_review, or rejected if the evidence supports it.",
            {},
        )
    amount = float(payout.get("approved_amount") or 0)
    if amount <= 0:
        return "The payout estimate is zero, so there is nothing to approve.", {}

    extra: Dict[str, Any] = {
        "approved_amount": amount,
        "currency": payout.get("currency", "USD"),
    }
    if indicators:
        extra["warning"] = (
            f"Claim approved but with fraud indicators (score: {risk_score}). "
            f"Indicators: {', '.join(indicators)}"
        )
    return None, extra


def finalize_decision(
    status: Literal["approved", "rejected", "requires_review"],
    rationale: str,
    tool_context: ToolContext,
) -> Dict[str, Any]:
    """Record the final decision for the current claim.

    Call this once, as the last step. Do not pass an amount: the approved
    amount always comes from estimate_payout. If the proposal conflicts with
    the evidence, the call returns an error explaining why. Revise the
    status and call it again.

    Args:
        status: "approved", "rejected" or "requires_review" (escalate to a
            human adjuster).
        rationale: A short explanation of the decision that cites the tool
            results it is based on.

    Returns:
        The recorded decision, or an error.
    """
    state = tool_context.state.to_dict()
    error, extra = _check_proposal(status, state)
    if error:
        logger.info("[GUARDRAIL] Blocked %s: %s", status, error)
        return {"error": error}

    claim_data = state.get(CLAIM_DATA) or {}
    claim_id = claim_data.get("claim_id") or _new_claim_id()
    steps = {
        "data_ingestion": state.get(INGESTED_CLAIM),
        "policy_validation": state.get(POLICY_VALIDATION),
        "fraud_check": state.get(FRAUD_CHECK),
        "fraud_investigation": state.get(FRAUD_INVESTIGATION),
        "payout_estimation": state.get(PAYOUT_ESTIMATION),
    }
    decision = _decision(
        claim_id,
        status,
        steps={k: v for k, v in steps.items() if v},
        rationale=rationale,
        decided_by="llm_coordinator",
        **extra,
    )
    if status != "approved":
        decision["error"] = state.get(INGESTION_ERROR) or rationale
    tool_context.state[CLAIM_DECISION] = decision
    return {"decision": decision, "summary": _summary(decision)}


def _needs_human_approval(
    status: str, tool_context: ToolContext, **_: Any
) -> bool:
    """Ask a human to confirm approvals above the threshold.

    ADK runs this before finalize_decision itself, so it applies the
    guardrail first: an approval the guardrail would block goes straight to
    finalize_decision (which returns the error to the model) instead of
    asking a human to confirm it. ADK passes every argument of
    finalize_decision; only status matters.
    """
    if status != "approved":
        return False
    error, _ = _check_proposal(status, tool_context.state.to_dict())
    if error:
        return False
    payout = tool_context.state.get(PAYOUT_ESTIMATION) or {}
    return float(payout.get("approved_amount") or 0) > APPROVAL_CONFIRMATION_THRESHOLD


finalize_decision_tool = FunctionTool(
    finalize_decision, require_confirmation=_needs_human_approval
)
