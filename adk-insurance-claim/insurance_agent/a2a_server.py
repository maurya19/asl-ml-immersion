"""A2A (Agent2Agent) server exposing the claim processing agent.

Run with (from the ``adk-insurance-claim`` directory)::

    python -m insurance_agent.a2a_server

The agent card is served at
``http://localhost:8001/.well-known/agent-card.json`` and other A2A agents
send claims to ``http://localhost:8001``. Configure with:

- ``A2A_HOST``: host the server binds to and advertises in the agent card
  (default ``localhost``; set it to the public host when deploying).
- ``A2A_PORT``: port (default 8001).

The agent is the same root agent ``adk web`` uses. Its ``process_claim``
tool runs the claim workflow, through the MCP server when
``INSURANCE_MCP_URL`` is set. The root agent calls Gemini, so the server
needs the Google credentials from ``.env`` (see ``.env.example``).
"""

import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from google.adk.a2a.utils.agent_to_a2a import to_a2a

# ``adk web`` loads insurance_agent/.env itself; do the same when running
# this module directly. Load it before the agent is imported.
load_dotenv(Path(__file__).with_name(".env"))

from .agent import root_agent  # noqa: E402  pylint: disable=wrong-import-position

A2A_HOST = os.environ.get("A2A_HOST", "localhost")
A2A_PORT = int(os.environ.get("A2A_PORT", 8001))

a2a_app = to_a2a(root_agent, host=A2A_HOST, port=A2A_PORT)

if __name__ == "__main__":
    uvicorn.run(a2a_app, host=A2A_HOST, port=A2A_PORT)
