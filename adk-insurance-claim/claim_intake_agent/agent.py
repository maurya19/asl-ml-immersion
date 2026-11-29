"""Claim intake agent: collaborates with the claim processor over A2A and MCP.

Run it with ``adk web`` from the ``adk-insurance-claim`` directory and pick
``claim_intake_agent``. It does not hard-code any URL. It finds its
collaborators in the registry (``insurance_agent/registry.json``):

- the MCP server that offers ``claim_ingestion`` and ``policy_validation``:
  the agent calls ``ingest_claim`` and ``validate_policy`` as tools to
  structure the customer's claim and pre-check the policy;
- the A2A agent that offers ``claim_processing``: the agent sends the
  finished claim to it and reports back its decision.

Start the MCP server (``python -m insurance_agent.mcp_server``) and the A2A
server (``python -m insurance_agent.a2a_server``) first.
"""

from pathlib import Path
from typing import Union

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.models.base_llm import BaseLlm
from google.adk.tools import AgentTool
from google.adk.tools.mcp_tool import McpToolset, StreamableHTTPConnectionParams

# Share the Vertex AI / Gemini settings of the claim processor.
load_dotenv(Path(__file__).parent.parent / "insurance_agent" / ".env")

from insurance_agent.a2a_client import (  # noqa: E402  pylint: disable=wrong-import-position
    make_remote_claim_agent,
)
from insurance_agent.registry import (  # noqa: E402  pylint: disable=wrong-import-position
    AGENTS,
    MCP_SERVERS,
    resolve_url,
)

INTAKE_INSTRUCTION = """
You are the intake agent for an insurance company. You collect a claim from
the customer and hand it to the claim processor; you never decide a claim
yourself.

1. Ask for anything missing: policy_number, claim_type (auto, home or
   health), claim_amount, incident_date (YYYY-MM-DD) and incident_details.
   Supporting documents and vehicle details are optional (for a vehicle, ask
   for make, model and year). Never ask the
   customer for a claim_id: you assign it yourself, as CLAIM- followed by 8
   random uppercase letters or digits (for example CLAIM-7K2M9QXA).
2. Call ingest_claim with the claim data. If it reports an error such as
   missing fields, ask the customer for them and try again.
3. Call validate_policy with the ingested claim. If the policy is not valid,
   tell the customer why and stop.
4. Call remote_claim_processor with `request` set to the original flat
   claim as a JSON object: claim_id, policy_number, claim_type, claim_amount,
   incident_date, incident_details and any supporting_documents or vehicle,
   all at the top level. vehicle must be an object with make, model and year
   (for example {"make": "Honda", "model": "Civic", "year": 2021}),
   never a string. Do not send the output of ingest_claim or
   validate_policy; the processor repeats those steps itself.
5. Tell the customer the decision: status, claim_id and, if approved, the
   approved amount. If it needs review or is rejected, give the reason.
"""


def build_intake_agent(model: Union[str, BaseLlm] = "gemini-2.5-flash") -> Agent:
    """Build the intake agent, finding its collaborators in the registry.

    Nothing connects here: the MCP session and the A2A agent card are used
    when the agent first calls them.

    Raises:
        LookupError: If the registry has no MCP server or A2A agent with the
            needed capability.
    """
    mcp_url = resolve_url(MCP_SERVERS, "claim_ingestion")
    a2a_url = resolve_url(AGENTS, "claim_processing")
    return Agent(
        name="claim_intake_agent",
        model=model,
        description="Collects a claim from a customer and gets it processed",
        instruction=INTAKE_INSTRUCTION,
        tools=[
            McpToolset(
                connection_params=StreamableHTTPConnectionParams(url=mcp_url),
                tool_filter=["ingest_claim", "validate_policy"],
            ),
            AgentTool(make_remote_claim_agent(a2a_url)),
        ],
    )


root_agent = build_intake_agent()
