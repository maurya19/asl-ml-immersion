"""Registry for discovering the insurance agents and MCP servers.

Agents and tool servers are looked up by *capability* (for example
``claim_processing`` or ``claim_ingestion``) instead of by hard-coded URL.
The registry is a JSON file (``registry.json`` next to this module, or the
file named by ``INSURANCE_REGISTRY``) with an ``agents`` list (A2A agents)
and an ``mcp_servers`` list. Each entry has a ``url``, a list of
``capabilities`` and an optional ``url_env``: an environment variable that
overrides the ``url`` (so a deployment can point at the real hosts without
editing the file).

An MCP server entry may also have a ``stdio`` block (``command`` and ``args``)
for clients that launch the server as a child process instead of calling a
URL. ``mcp_connection_params`` picks between the two: HTTP by default, STDIO
when ``INSURANCE_MCP_TRANSPORT=stdio``.

``discover_agent_card`` goes one step further than the lookup: it fetches
the live A2A agent card from the registered URL, so the caller sees what
the agent says about itself, and fails if the agent is not reachable.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import httpx
from google.adk.agents.remote_a2a_agent import AGENT_CARD_WELL_KNOWN_PATH
from google.adk.tools.mcp_tool import (
    StdioConnectionParams,
    StreamableHTTPConnectionParams,
)
from mcp import StdioServerParameters

from .auth import MCP_TOKEN_ENV, bearer_headers

REGISTRY_ENV = "INSURANCE_REGISTRY"
MCP_TRANSPORT_ENV = "INSURANCE_MCP_TRANSPORT"
# STDIO servers are launched from the project directory so that
# ``python -m insurance_agent...`` finds the package.
PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_REGISTRY = Path(__file__).with_name("registry.json")

AGENTS = "agents"
MCP_SERVERS = "mcp_servers"


def load_registry() -> Dict[str, List[Dict[str, Any]]]:
    """Read the registry file (INSURANCE_REGISTRY or the bundled default)."""
    path = Path(os.environ.get(REGISTRY_ENV) or DEFAULT_REGISTRY)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def find(kind: str, capability: str) -> List[Dict[str, Any]]:
    """Return the entries of ``kind`` (AGENTS or MCP_SERVERS) with a capability.

    Each entry is a copy whose ``url`` already honours its ``url_env``
    override.
    """
    found = []
    for entry in load_registry().get(kind, []):
        if capability in entry.get("capabilities", []):
            entry = dict(entry)
            override = os.environ.get(entry.get("url_env", ""))
            if override:
                entry["url"] = override
            found.append(entry)
    return found


def resolve_url(kind: str, capability: str) -> str:
    """URL of the first registered entry with ``capability``.

    Raises:
        LookupError: If nothing in the registry has the capability.
    """
    entries = find(kind, capability)
    if not entries:
        raise LookupError(f"No {kind} entry offers capability {capability!r}")
    return entries[0]["url"].rstrip("/") if kind == AGENTS else entries[0]["url"]


def mcp_connection_params(capability: str):
    """How to connect to the MCP server that offers ``capability``.

    Returns ADK connection params: ``StreamableHTTPConnectionParams`` for the
    entry's URL, or, when ``INSURANCE_MCP_TRANSPORT=stdio``,
    ``StdioConnectionParams`` that launch the entry's ``stdio`` command. A
    command of ``python`` runs with the current interpreter, so the child
    uses the same virtual environment.

    Raises:
        LookupError: If no server offers the capability, or STDIO is asked for
            and the entry has no ``stdio`` block.
    """
    entries = find(MCP_SERVERS, capability)
    if not entries:
        raise LookupError(f"No {MCP_SERVERS} entry offers capability {capability!r}")
    entry = entries[0]
    if os.environ.get(MCP_TRANSPORT_ENV, "http").lower() != "stdio":
        return StreamableHTTPConnectionParams(
            url=entry["url"], headers=bearer_headers(MCP_TOKEN_ENV)
        )
    stdio = entry.get("stdio")
    if not stdio:
        raise LookupError(f"MCP server {entry['name']!r} has no stdio command")
    command = sys.executable if stdio["command"] == "python" else stdio["command"]
    return StdioConnectionParams(
        server_params=StdioServerParameters(
            command=command, args=stdio.get("args", []), cwd=PROJECT_DIR
        ),
        timeout=60,
    )


async def discover_agent_card(capability: str) -> Dict[str, Any]:
    """Find an A2A agent by capability and fetch its live agent card.

    Raises:
        LookupError: If no registered agent has the capability.
        httpx.HTTPError: If the registered agent is not reachable.
    """
    base_url = resolve_url(AGENTS, capability)
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.get(f"{base_url}{AGENT_CARD_WELL_KNOWN_PATH}")
        response.raise_for_status()
        return response.json()
