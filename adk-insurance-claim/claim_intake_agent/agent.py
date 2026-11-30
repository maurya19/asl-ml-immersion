"""Claim intake agent: collaborates with the claim processor over A2A and MCP.

Run it with ``adk web`` from the ``adk-insurance-claim`` directory and pick
``claim_intake_agent``. It does not hard-code any URL. It finds its
collaborators in the registry (``insurance_agent/registry.json``):

- the MCP server that offers ``claim_ingestion`` and ``policy_validation``.
  It supplies three things: the tools ``ingest_claim`` and
  ``validate_policy`` (structure the claim, pre-check the policy), the
  ``claim_intake`` prompt (this agent's instructions) and the
  ``coverage_rules`` resource (loaded to answer coverage questions);
- the A2A agent that offers ``claim_processing``: the agent sends the
  finished claim to it and reports back its decision. A claim the processor
  cannot decide pauses the A2A task (``input-required``) until an adjuster
  decides; the agent tells the customer and can check the task later.

Start the MCP server (``python -m insurance_agent.mcp_server``) and the A2A
server (``python -m insurance_agent.a2a_server``) first. Or set
``INSURANCE_MCP_TRANSPORT=stdio`` and the agent launches the MCP server
itself as a child process, so only the A2A server needs starting.
"""

import uuid
from pathlib import Path
from typing import Union

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.agents.mcp_instruction_provider import McpInstructionProvider
from google.adk.models.base_llm import BaseLlm
from google.adk.tools.mcp_tool import McpToolset

# Share the Vertex AI / Gemini settings of the claim processor.
load_dotenv(Path(__file__).parent.parent / "insurance_agent" / ".env")

from insurance_agent.a2a_client import (  # noqa: E402  pylint: disable=wrong-import-position
    ClaimUpdate,
    get_claim_status,
    stream_claim,
)
from insurance_agent.registry import (  # noqa: E402  pylint: disable=wrong-import-position
    AGENTS,
    mcp_connection_params,
    resolve_url,
)


def new_claim_id() -> str:
    """Return a new unique claim_id for the claim being filed."""
    return f"CLAIM-{uuid.uuid4().hex[:8].upper()}"


# How the A2A task states are reported to the LLM.
_STATUS = {
    "COMPLETED": "completed",
    "INPUT_REQUIRED": "waiting_for_adjuster",
    "FAILED": "failed",
    "REJECTED": "failed",
    "CANCELED": "failed",
}


def _summary(update: ClaimUpdate, message: str) -> dict:
    return {
        "status": _STATUS.get(update.state, "processing"),
        "claim_task_id": update.task_id,
        "message": message or update.text,
    }


def _claim_tools(a2a_url: str):
    """Tools that talk to the claim agent at ``a2a_url`` over A2A."""

    async def submit_claim_for_processing(claim: dict) -> dict:
        """Send a claim to the claim processor and wait for its answer.

        Args:
            claim: The original flat claim: claim_id, policy_number,
                claim_type, claim_amount, incident_date, incident_details and
                any supporting_documents or vehicle, all at the top level.

        Returns:
            A dictionary with:
            - status: "completed" (the decision is in message),
              "waiting_for_adjuster" (a claims adjuster must decide; the claim
              is paused) or "failed"
            - claim_task_id: id for check_claim_status
            - message: the processor's reply
        """
        update, message = None, ""
        async for update in stream_claim(claim, a2a_url):
            message = update.text or message
        if update is None:
            raise RuntimeError("The claim processor returned nothing")
        return _summary(update, message)

    async def check_claim_status(claim_task_id: str) -> dict:
        """Check on a claim sent earlier with submit_claim_for_processing.

        Args:
            claim_task_id: The claim_task_id that submit_claim_for_processing
                returned.

        Returns:
            The same dictionary as submit_claim_for_processing, with the
            current status.
        """
        return _summary(await get_claim_status(claim_task_id, a2a_url), "")

    return [submit_claim_for_processing, check_claim_status]


def build_intake_agent(model: Union[str, BaseLlm] = "gemini-2.5-flash") -> Agent:
    """Build the intake agent, finding its collaborators in the registry.

    Nothing connects here: the MCP session and the A2A agent card are used
    when the agent first calls them.

    Raises:
        LookupError: If the registry has no MCP server or A2A agent with the
            needed capability.
    """
    mcp_connection = mcp_connection_params("claim_ingestion")
    a2a_url = resolve_url(AGENTS, "claim_processing")
    return Agent(
        name="claim_intake_agent",
        model=model,
        description="Collects a claim from a customer and gets it processed",
        instruction=McpInstructionProvider(mcp_connection, "claim_intake"),
        tools=[
            McpToolset(
                connection_params=mcp_connection,
                tool_filter=["ingest_claim", "validate_policy"],
                use_mcp_resources=True,
            ),
            new_claim_id,
            *_claim_tools(a2a_url),
        ],
    )


root_agent = build_intake_agent()
