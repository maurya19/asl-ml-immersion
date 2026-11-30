"""Client helpers for calling the insurance claim agent over A2A."""

import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, Optional

import httpx
from a2a.client import ClientConfig, create_client
from a2a.types import (
    GetTaskRequest,
    Message,
    Part,
    Role,
    SendMessageConfiguration,
    SendMessageRequest,
    StreamResponse,
    TaskPushNotificationConfig,
    TaskState,
)

from google.adk.agents.remote_a2a_agent import (
    AGENT_CARD_WELL_KNOWN_PATH,
    RemoteA2aAgent,
)
from google.adk.runners import InMemoryRunner
from google.genai import types

from .auth import A2A_TOKEN_ENV, bearer_headers

# Claims can take a while; streams stay open until the agent finishes.
HTTP_TIMEOUT = httpx.Timeout(120.0)


def _http_client() -> httpx.AsyncClient:
    """HTTP client that sends the A2A bearer token (INSURANCE_A2A_TOKEN)."""
    return httpx.AsyncClient(
        headers=bearer_headers(A2A_TOKEN_ENV), timeout=HTTP_TIMEOUT
    )

DEFAULT_A2A_URL = "http://localhost:8001"


def a2a_url() -> str:
    """Base URL of the claim agent's A2A server (INSURANCE_A2A_URL)."""
    return os.environ.get("INSURANCE_A2A_URL") or DEFAULT_A2A_URL


def make_remote_claim_agent(base_url: str = "") -> RemoteA2aAgent:
    """Return an ADK agent that forwards work to the remote claim agent.

    Use it as a ``sub_agent`` of another ADK agent, or run it directly.
    """
    base_url = (base_url or a2a_url()).rstrip("/")
    return RemoteA2aAgent(
        name="remote_claim_processor",
        description="Processes insurance claims on a remote A2A agent",
        agent_card=f"{base_url}{AGENT_CARD_WELL_KNOWN_PATH}",
        httpx_client=_http_client(),
    )


async def submit_claim(claim: Dict[str, Any], base_url: str = "") -> str:
    """Send a claim to the remote claim agent and return its final reply."""
    app_name, user_id = "insurance_a2a_client", "a2a_client"
    runner = InMemoryRunner(
        agent=make_remote_claim_agent(base_url), app_name=app_name
    )
    session = await runner.session_service.create_session(
        app_name=app_name, user_id=user_id
    )
    message = types.Content(
        role="user", parts=[types.Part(text=json.dumps(claim))]
    )
    reply = ""
    async for event in runner.run_async(
        user_id=user_id, session_id=session.id, new_message=message
    ):
        if event.is_final_response() and event.content:
            reply = "".join(p.text or "" for p in event.content.parts)
    return reply


# --- Long-running claims: streaming, polling, follow-ups and push -----------

# A task in one of these states will not change without a new message.
TERMINAL_STATES = {"COMPLETED", "FAILED", "CANCELED", "REJECTED"}
PAUSED_STATES = {"INPUT_REQUIRED", "AUTH_REQUIRED"}


@dataclass
class ClaimUpdate:
    """One observation of a claim task: its state and any text so far."""

    task_id: str
    context_id: str
    state: str  # "WORKING", "INPUT_REQUIRED", "COMPLETED", ...
    text: str = ""

    @property
    def done(self) -> bool:
        """True when the task finished (or failed); a paused task is not done."""
        return self.state in TERMINAL_STATES

    @property
    def needs_input(self) -> bool:
        """True when the task waits for a follow-up message."""
        return self.state in PAUSED_STATES


def _state_name(state: int) -> str:
    return TaskState.Name(state).removeprefix("TASK_STATE_")


def _parts_text(parts) -> str:
    return "".join(p.text for p in parts if p.WhichOneof("content") == "text")


def _update_from(response: StreamResponse) -> Optional[ClaimUpdate]:
    """Turn one A2A stream item into a ClaimUpdate (None if it carries none)."""
    kind = response.WhichOneof("payload")
    item = getattr(response, kind) if kind else None
    if kind == "task":
        message = item.status.message if item.status.HasField("message") else None
        text = _parts_text(message.parts) if message else ""
        for artifact in item.artifacts:
            text += _parts_text(artifact.parts)
        return ClaimUpdate(item.id, item.context_id, _state_name(item.status.state), text)
    if kind == "status_update":
        message = item.status.message if item.status.HasField("message") else None
        text = _parts_text(message.parts) if message else ""
        return ClaimUpdate(item.task_id, item.context_id, _state_name(item.status.state), text)
    if kind == "artifact_update":
        return ClaimUpdate(item.task_id, item.context_id, "WORKING", _parts_text(item.artifact.parts))
    if kind == "message":
        return ClaimUpdate(item.task_id, item.context_id, "COMPLETED", _parts_text(item.parts))
    return None


@asynccontextmanager
async def _open_client(base_url: str, streaming: bool = True):
    """A2A client for the agent at ``base_url``, closed on exit."""
    base_url = (base_url or a2a_url()).rstrip("/")
    async with _http_client() as http:
        yield await create_client(
            base_url,
            client_config=ClientConfig(streaming=streaming, httpx_client=http),
        )


def _user_message(text: str, task_id: str = "", context_id: str = "") -> Message:
    return Message(
        message_id=uuid.uuid4().hex,
        role=Role.ROLE_USER,
        task_id=task_id,
        context_id=context_id,
        parts=[Part(text=text)],
    )


async def stream_claim(
    claim: Dict[str, Any],
    base_url: str = "",
    task_id: str = "",
    context_id: str = "",
) -> AsyncIterator[ClaimUpdate]:
    """Send a claim and yield each update as the agent works (SSE streaming).

    Pass ``task_id`` and ``context_id`` of a paused task to continue it; use
    ``reply_to_claim`` for the usual follow-up.
    """
    request = SendMessageRequest(
        message=_user_message(json.dumps(claim), task_id, context_id)
    )
    async with _open_client(base_url, streaming=True) as client:
        async for response in client.send_message(request):
            update = _update_from(response)
            if update:
                yield update


async def reply_to_claim(
    task_id: str, context_id: str, text: str, base_url: str = ""
) -> ClaimUpdate:
    """Send a follow-up (for example an adjuster's decision) to a paused task.

    Returns the last update, which is the final state once the agent is done.
    """
    last = ClaimUpdate(task_id, context_id, "WORKING")
    request = SendMessageRequest(message=_user_message(text, task_id, context_id))
    async with _open_client(base_url, streaming=True) as client:
        async for response in client.send_message(request):
            update = _update_from(response)
            if update and (update.text or update.state != last.state):
                last = ClaimUpdate(
                    update.task_id,
                    update.context_id,
                    update.state,
                    update.text or last.text,
                )
    return last


async def start_claim(
    claim: Dict[str, Any],
    base_url: str = "",
    webhook_url: str = "",
    webhook_token: str = "",
) -> ClaimUpdate:
    """Send a claim and return at once with the task, without waiting.

    The claim keeps processing on the server. Follow it with
    ``get_claim_status`` / ``wait_for_claim`` (polling), or pass
    ``webhook_url`` to have the server POST each update there (push). The
    optional ``webhook_token`` is sent back to the webhook in the
    ``X-A2A-Notification-Token`` header so it can check the sender.
    """
    configuration = SendMessageConfiguration(return_immediately=True)
    if webhook_url:
        configuration.task_push_notification_config.CopyFrom(
            TaskPushNotificationConfig(url=webhook_url, token=webhook_token)
        )
    request = SendMessageRequest(
        message=_user_message(json.dumps(claim)), configuration=configuration
    )
    update = None
    async with _open_client(base_url, streaming=False) as client:
        async for response in client.send_message(request):
            update = _update_from(response) or update
    if update is None:
        raise RuntimeError("The A2A agent returned no task")
    return update


async def get_claim_status(task_id: str, base_url: str = "") -> ClaimUpdate:
    """Poll a claim task once and return its current state."""
    async with _open_client(base_url, streaming=False) as client:
        task = await client.get_task(GetTaskRequest(id=task_id))
    return _update_from(StreamResponse(task=task))


async def wait_for_claim(
    task_id: str,
    base_url: str = "",
    interval: float = 1.0,
    timeout: float = 120.0,
) -> ClaimUpdate:
    """Poll until the task finishes or pauses for input; return that state.

    Raises:
        TimeoutError: If the task is still working after ``timeout`` seconds.
    """
    deadline = time.monotonic() + timeout
    while True:
        update = await get_claim_status(task_id, base_url)
        if update.done or update.needs_input:
            return update
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Claim task {task_id} still {update.state} after {timeout}s"
            )
        await asyncio.sleep(interval)
