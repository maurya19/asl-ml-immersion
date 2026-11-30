"""Build an A2A server app around an ADK agent, with the parts spelled out.

ADK's ``to_a2a`` is a one-liner, but it stores push-notification configs and
never sends a notification (it passes no push sender). This builder wires the
same pieces by hand so every part is visible and push works:

- ``A2aAgentExecutor``: runs the ADK agent for each A2A request and turns its
  events into A2A task events (``working`` updates while it runs, a final
  ``completed`` result, or ``input-required`` when a long-running tool is
  waiting for a person).
- ``InMemoryTaskStore``: keeps task state so a client can poll a task or send a
  follow-up to a paused one. It is lost on restart; use a database-backed
  store in production.
- ``BasePushNotificationSender``: POSTs task updates to the webhook a client
  registered, so a client need not keep a stream open for long-running work.
- ``BearerAuthMiddleware``: when ``api_keys`` is given, every request except
  the agent card needs ``Authorization: Bearer <key>``.
"""

from typing import Iterable


import httpx
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import (
    BasePushNotificationSender,
    InMemoryPushNotificationConfigStore,
    InMemoryTaskStore,
)
from a2a.types import AgentCard
from google.adk.a2a.executor.a2a_agent_executor import A2aAgentExecutor
from google.adk.agents import BaseAgent
from google.adk.artifacts import InMemoryArtifactService
from google.adk.auth.credential_service.in_memory_credential_service import (
    InMemoryCredentialService,
)
from google.adk.memory import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from starlette.applications import Starlette
from starlette.middleware import Middleware

from .auth import BearerAuthMiddleware

AGENT_CARD_PATH = "/.well-known/agent-card.json"


def build_a2a_app(
    agent: BaseAgent, agent_card: AgentCard, api_keys: Iterable[str] = ()
) -> Starlette:
    """Serve ``agent`` over A2A with ``agent_card`` as its public card.

    With ``api_keys``, only requests carrying one of them as a bearer token
    are served; the agent card stays public for discovery.
    """

    def create_runner() -> Runner:
        return Runner(
            app_name=agent.name or "adk_agent",
            agent=agent,
            artifact_service=InMemoryArtifactService(),
            session_service=InMemorySessionService(),
            memory_service=InMemoryMemoryService(),
            credential_service=InMemoryCredentialService(),
        )

    task_store = InMemoryTaskStore()
    push_config_store = InMemoryPushNotificationConfigStore()
    push_sender = BasePushNotificationSender(
        httpx_client=httpx.AsyncClient(timeout=10),
        config_store=push_config_store,
    )
    handler = DefaultRequestHandler(
        agent_executor=A2aAgentExecutor(runner=create_runner),
        task_store=task_store,
        agent_card=agent_card,
        push_config_store=push_config_store,
        push_sender=push_sender,
    )
    return Starlette(
        routes=[
            *create_agent_card_routes(agent_card, card_url=AGENT_CARD_PATH),
            *create_jsonrpc_routes(handler, "/", enable_v0_3_compat=True),
        ],
        middleware=[
            Middleware(
                BearerAuthMiddleware,
                keys=list(api_keys),
                public_paths=[AGENT_CARD_PATH],
                name="A2A server",
            )
        ],
    )
