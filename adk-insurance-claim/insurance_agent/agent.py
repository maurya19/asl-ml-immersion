"""
Insurance claim processing with LLM-based orchestration.

The root agent is an LLM coordinator ("claims_adjuster"). It does not follow a
fixed graph. It reads the claim, decides which checks to run and in what
order, asks the claimant for missing facts, investigates ambiguous fraud
signals, and explains its decision.

Hybrid design, so the LLM reasons but the code enforces:

- Actions are the existing deterministic processors, wrapped as tools in
  ``tools.py``. Results go to session state, so the model never supplies an
  amount or a score.
- ``finalize_decision`` checks the proposed decision against the evidence
  and blocks decisions that break business rules (for example, approving a
  claim with high fraud risk). It takes the approved amount from the payout
  estimate.
- Approvals above ``CLAIM_APPROVAL_CONFIRMATION_THRESHOLD`` pause for human
  confirmation, and ``request_input`` lets the model ask the claimant a
  question. Both need the resumable ``App`` below.
- ``fraud_investigator`` is a specialist LLM the coordinator calls as a tool,
  only for ambiguous fraud scores.
- Every tool call is logged for the audit trail.

The deterministic graph is kept in ``workflow.py``. ``process_claim()`` runs
it for batch/API use, debugging and as the evaluation baseline.
"""

import logging
import os
from typing import Any, Dict, Literal, Optional

from google.adk.agents import LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps import App, ResumabilityConfig
from google.adk.events.event import Event
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import AgentTool, BaseTool, ToolContext, request_input
from google.genai import types
from pydantic import BaseModel, Field

from .tools import (
    APPROVAL_CONFIRMATION_THRESHOLD,
    CLAIM_DATA,
    ELEVATED_FRAUD_RISK,
    FRAUD_INVESTIGATION,
    HIGH_FRAUD_RISK,
    PAYOUT_ESTIMATION,
    check_policy,
    estimate_payout,
    finalize_decision_tool,
    ingest_claim,
    run_fraud_check,
)
from .workflow import claim_workflow, process_claim

logger = logging.getLogger(__name__)

COORDINATOR_MODEL = os.getenv(
    "INSURANCE_COORDINATOR_MODEL",
    os.getenv("INSURANCE_AGENT_MODEL", "gemini-2.5-flash"),
)
SPECIALIST_MODEL = os.getenv("INSURANCE_AGENT_MODEL", "gemini-2.5-flash")

_DETERMINISTIC = types.GenerateContentConfig(temperature=0)

# Name of the function call ADK emits when a tool asks for confirmation.
CONFIRMATION_CALL = "adk_request_confirmation"


# --------------------------------------------------------------------------
# Specialist: fraud investigator (called as a tool)
# --------------------------------------------------------------------------


class FraudAssessment(BaseModel):
    assessment: str = Field(
        description="Whether the indicators look like genuine fraud or a "
        "plausible innocent explanation, and why"
    )
    recommended_action: Literal["approve", "review", "reject"] = Field(
        description="approve only if the indicators are clearly explained"
    )
    rationale: str = Field(description="The specific facts that drive the call")


fraud_investigator = LlmAgent(
    name="fraud_investigator",
    model=SPECIALIST_MODEL,
    description=(
        "Investigates ambiguous fraud signals on the current claim and "
        "recommends approve, review or reject. Use only when the fraud check "
        "shows indicators with a moderate risk score."
    ),
    instruction=(
        "You are a senior insurance fraud investigator. Assess whether the "
        "fraud indicators on this claim point to real fraud or have a "
        "plausible innocent explanation. Base your assessment only on the "
        "data below and the coordinator's request; do not invent facts. "
        "Recommend 'reject' only for strong, specific evidence of fraud, and "
        "'approve' only when every indicator is clearly explained. Otherwise "
        "recommend 'review'.\n\n"
        "Claim: {claim_data?}\n\n"
        "Fraud check: {fraud_check?}"
    ),
    generate_content_config=_DETERMINISTIC,
    output_schema=FraudAssessment,
    output_key=FRAUD_INVESTIGATION,
)


# --------------------------------------------------------------------------
# Audit trail
# --------------------------------------------------------------------------


def _audit_tool_call(
    tool: BaseTool, args: Dict[str, Any], tool_context: ToolContext
) -> Optional[Dict[str, Any]]:
    logger.info(
        "[AUDIT] invocation=%s tool=%s args=%s",
        tool_context.invocation_id,
        tool.name,
        args,
    )
    return None


def _audit_tool_result(
    tool: BaseTool,
    args: Dict[str, Any],
    tool_context: ToolContext,
    tool_response: Any,
) -> Optional[Dict[str, Any]]:
    logger.info(
        "[AUDIT] invocation=%s tool=%s result=%s",
        tool_context.invocation_id,
        tool.name,
        tool_response,
    )
    return None


# --------------------------------------------------------------------------
# Coordinator
# --------------------------------------------------------------------------

COORDINATOR_INSTRUCTION = f"""
You are a claims adjuster who processes insurance claims (auto, home or
health). The claimant sends a claim as free text or as JSON.

Your goal is a correct, well-justified decision for every claim:
approved, rejected or requires_review (escalated to a human adjuster).

How to work:
- Start every claim with ingest_claim, passing only the facts the claimant
  stated. Never guess or invent a value. Do not refuse or judge a claim
  yourself before the tools have run: coverage is decided by check_policy,
  not by you, even for an unusual claim type.
- If ingest_claim reports missing or invalid fields, ask the claimant for
  them in one question (reply in chat, or use request_input), then call
  ingest_claim again with all the facts.
- Gather the evidence you need before deciding: check_policy and
  run_fraud_check are independent. estimate_payout needs both.
- If the policy check fails, you can decide without the remaining steps.
- If the fraud check shows indicators with a risk score from
  {ELEVATED_FRAUD_RISK} up to {HIGH_FRAUD_RISK}, call fraud_investigator
  before deciding, with a short note on what looks suspicious.
- If the fraud risk score is {HIGH_FRAUD_RISK} or higher with indicators,
  reject the claim and cite the indicators. That is company policy, not a
  doubtful case.
- Finish with exactly one successful finalize_decision call. If it returns
  an error, it is a business rule: read it, revise your decision and call it
  again. Do not argue with it.
- A high payout is not a reason to escalate. If the evidence supports
  approval, call finalize_decision with status approved whatever the
  amount: the system itself pauses approvals above
  {APPROVAL_CONFIRMATION_THRESHOLD:,.0f} USD for adjuster sign-off and tells
  the claimant.

Rules:
- Never state an amount, score or policy fact that did not come from a tool.
- When in doubt, prefer requires_review over approving or rejecting.

After finalize_decision succeeds, reply to the claimant with the claim id,
the decision, the approved amount (if any) and a two- or three-sentence
explanation that cites the evidence.
""".strip()


root_agent = LlmAgent(
    name="claims_adjuster",
    model=COORDINATOR_MODEL,
    description=(
        "Processes insurance claims by reasoning about which checks to run, "
        "gathering evidence with deterministic tools and recording a "
        "guard-railed decision"
    ),
    instruction=COORDINATOR_INSTRUCTION,
    generate_content_config=_DETERMINISTIC,
    tools=[
        ingest_claim,
        check_policy,
        run_fraud_check,
        estimate_payout,
        AgentTool(fraud_investigator),
        finalize_decision_tool,
        request_input,
    ],
    before_tool_callback=_audit_tool_call,
    after_tool_callback=_audit_tool_result,
)


class PendingApprovalNotice(BasePlugin):
    """Tell the claimant when an approval is waiting for adjuster sign-off.

    The run pauses as soon as finalize_decision asks for confirmation, before
    the model can reply, so the claimant would otherwise see nothing. This
    adds a status message, built from session state, to the confirmation
    request event.
    """

    def __init__(self) -> None:
        super().__init__(name="pending_approval_notice")

    async def on_event_callback(
        self, *, invocation_context: InvocationContext, event: Event
    ) -> Optional[Event]:
        parts = (event.content and event.content.parts) or []
        if not any(
            p.function_call and p.function_call.name == CONFIRMATION_CALL
            for p in parts
        ):
            return None
        state = invocation_context.session.state
        payout = state.get(PAYOUT_ESTIMATION) or {}
        claim = state.get(CLAIM_DATA) or {}
        amount = payout.get("approved_amount")
        if amount is None:
            return None
        notice = (
            f"Claim {claim.get('claim_id', '')} qualifies for an estimated "
            f"payout of {amount:,.2f} {payout.get('currency', 'USD')}. "
            "Approvals of this size need sign-off from a claims adjuster; "
            "the approval is waiting for that confirmation."
        )
        updated = event.model_copy(deep=True)
        updated.content.parts = [types.Part(text=notice), *updated.content.parts]
        return updated


# Resumable so request_input and approval confirmations can pause and resume.
app = App(
    name="insurance_agent",
    root_agent=root_agent,
    plugins=[PendingApprovalNotice()],
    resumability_config=ResumabilityConfig(is_resumable=True),
)

__all__ = ["app", "root_agent", "claim_workflow", "process_claim"]
