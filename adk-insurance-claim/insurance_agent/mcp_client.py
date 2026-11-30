"""Minimal client for calling the insurance MCP server's tools.

Connects over the MCP streamable HTTP transport; INSURANCE_MCP_URL should
point at the server's endpoint, e.g. ``http://localhost:4200/mcp``.
"""

import json
import os
from typing import Any, Dict, Optional

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

from .auth import MCP_TOKEN_ENV, bearer_headers

MCP_URL_ENV = "INSURANCE_MCP_URL"


def mcp_url() -> Optional[str]:
    """Return the configured MCP server URL, or None when MCP is disabled."""
    return os.environ.get(MCP_URL_ENV) or None


async def call_tool(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Call an MCP tool and return its result as a dict.

    Raises:
        RuntimeError: If INSURANCE_MCP_URL is unset or the tool call errors.
    """
    url = mcp_url()
    if not url:
        raise RuntimeError(f"{MCP_URL_ENV} is not set")

    http_client = create_mcp_http_client(headers=bearer_headers(MCP_TOKEN_ENV))
    async with http_client, streamable_http_client(
        url, http_client=http_client
    ) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(name, arguments)

    if result.isError:
        text = " ".join(getattr(c, "text", "") for c in result.content)
        raise RuntimeError(f"MCP tool '{name}' failed: {text}")
    payload = (
        result.structuredContent
        if result.structuredContent is not None
        else json.loads(result.content[0].text)
    )
    # FastMCP wraps the returned dict as {"result": {...}}; unwrap it.
    if isinstance(payload, dict) and set(payload) == {"result"}:
        payload = payload["result"]
    return payload
