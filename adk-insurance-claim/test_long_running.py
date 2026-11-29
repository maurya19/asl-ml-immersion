"""Tests for long-running claims over A2A: streaming, polling, push, review.

Run from the ``adk-insurance-claim`` directory::

    python -m pytest test_long_running.py -v

No Google credentials are needed. A stand-in agent (no LLM) runs the real
claim workflow and, for a claim that needs manual review, raises a
long-running tool call exactly as the real root agent does. It is served
through ``build_a2a_app``, the same server code the real agent uses, so the
task states, streaming and push all come from the real A2A stack.
"""

import asyncio
import json
import socket
import threading
import time
from typing import AsyncGenerator, List

import pytest
import uvicorn
from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.genai import types
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from insurance_agent import insurance_processor
from insurance_agent.a2a_app import build_a2a_app
from insurance_agent.a2a_client import (
    get_claim_status,
    reply_to_claim,
    start_claim,
    stream_claim,
    wait_for_claim,
)
from insurance_agent.a2a_server import build_agent_card
from test_a2a_server import CLAIM

# A claim the fraud check scores in the review band (0.5): not approved and
# not rejected, so it waits for an adjuster.
REVIEW_CLAIM = {
    "claim_id": "REVIEW-1",
    "policy_number": "POL-123456",
    "claim_type": "home",
    "incident_date": "2026-10-01",
    "claim_amount": 30000,
    "incident_details": "Burst pipe flooded the kitchen",
    "supporting_documents": ["plumber_report.pdf", "photo1.jpg", "estimate.pdf"],
}


def run(coro):
    return asyncio.run(coro)


def _text_event(author: str, text: str) -> Event:
    return Event(
        author=author,
        content=types.Content(role="model", parts=[types.Part(text=text)]),
    )


class ReviewingClaimAgent(BaseAgent):
    """Stand-in for the root agent: workflow, then pause if review is needed."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        text = ctx.user_content.parts[0].text
        try:
            claim = json.loads(text)
        except json.JSONDecodeError:
            # A follow-up on a paused task: the adjuster's decision.
            yield _text_event(self.name, f"Final decision recorded: {text}")
            return

        yield _text_event(self.name, "Running the claim workflow")
        await asyncio.sleep(0.5)  # long enough to see the task mid-flight
        result = await insurance_processor._process_claim_impl(claim)
        if result["status"] != "requires_review":
            yield _text_event(self.name, json.dumps(result))
            return
        yield Event(
            author=self.name,
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(
                            name="request_adjuster_review",
                            args={"claim_id": result["claim_id"]},
                            id="review-call-1",
                        )
                    )
                ],
            ),
            long_running_tool_ids={"review-call-1"},
        )


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(app, port):
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 30
    while not server.started and time.time() < deadline:
        time.sleep(0.1)
    assert server.started, "test server did not start"
    return server, thread


@pytest.fixture
def a2a_url():
    port = _free_port()
    card = build_agent_card("127.0.0.1", port)
    app = build_a2a_app(
        ReviewingClaimAgent(name="reviewing_agent", description="Test agent"),
        card,
    )
    server, thread = _serve(app, port)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture
def webhook():
    """A webhook receiver; ``received`` collects (headers, json body)."""
    received: List[tuple] = []

    async def receive(request: Request) -> Response:
        received.append((dict(request.headers), await request.json()))
        return Response(status_code=200)

    port = _free_port()
    server, thread = _serve(Starlette(routes=[Route("/", receive, methods=["POST"])]), port)
    yield f"http://127.0.0.1:{port}/", received
    server.should_exit = True
    thread.join(timeout=10)


async def _collect(stream):
    return [update async for update in stream]


def test_card_advertises_streaming_and_push():
    capabilities = build_agent_card().capabilities
    assert capabilities.streaming and capabilities.push_notifications


def test_streaming_shows_progress_then_completes(a2a_url):
    updates = run(_collect(stream_claim(CLAIM, a2a_url)))
    states = [u.state for u in updates]
    assert "WORKING" in states and states[-1] == "COMPLETED"
    assert len(updates) >= 3  # progress arrived as separate updates
    assert any("Running the claim workflow" in u.text for u in updates)
    assert any('"approved"' in u.text for u in updates)


def test_flagged_claim_pauses_in_input_required(a2a_url):
    updates = run(_collect(stream_claim(REVIEW_CLAIM, a2a_url)))
    last = updates[-1]
    assert last.state == "INPUT_REQUIRED"
    assert last.needs_input and not last.done


def test_polling_a_task_that_is_still_running(a2a_url):
    async def go():
        started = await start_claim(CLAIM, a2a_url)
        # Returned at once: the stand-in is still working.
        assert not started.done
        final = await wait_for_claim(started.task_id, a2a_url, interval=0.2)
        return started, final

    started, final = run(go())
    assert final.state == "COMPLETED" and final.task_id == started.task_id
    assert "approved" in final.text


def test_adjuster_decision_resumes_the_paused_task(a2a_url):
    async def go():
        updates = await _collect(stream_claim(REVIEW_CLAIM, a2a_url))
        paused = updates[-1]
        assert paused.state == "INPUT_REQUIRED"
        # Poll sees the same paused state, then the follow-up resumes it.
        assert (await get_claim_status(paused.task_id, a2a_url)).needs_input
        final = await reply_to_claim(
            paused.task_id, paused.context_id, "approve", a2a_url
        )
        return paused, final, await get_claim_status(paused.task_id, a2a_url)

    paused, final, polled = run(go())
    assert final.task_id == paused.task_id  # same task, not a new one
    assert final.state == "COMPLETED"
    assert "Final decision recorded: approve" in final.text
    assert polled.state == "COMPLETED"


def test_push_notifications_reach_the_webhook(a2a_url, webhook):
    url, received = webhook

    async def go():
        started = await start_claim(
            CLAIM, a2a_url, webhook_url=url, webhook_token="s3cret"
        )
        deadline = time.time() + 30
        while time.time() < deadline:
            if any(_pushed_state(body) == "COMPLETED" for _, body in received):
                break
            await asyncio.sleep(0.2)
        return started

    started = run(go())
    states = [_pushed_state(body) for _, body in received]
    assert "COMPLETED" in states, f"no completed push; got {states}"
    assert all(h.get("x-a2a-notification-token") == "s3cret" for h, _ in received)
    assert not started.done  # the caller was not left waiting for the result


def _pushed_state(body: dict) -> str:
    """Task state named in a pushed notification, whatever its envelope."""
    for key in ("task", "statusUpdate", "status_update"):
        if key in body:
            status = body[key].get("status", {})
            return str(status.get("state", "")).removeprefix("TASK_STATE_")
    return ""


def test_intake_tools_report_a_paused_claim(a2a_url):
    """The intake agent must see 'waiting_for_adjuster', not an empty reply."""
    from claim_intake_agent.agent import _claim_tools

    submit, check = _claim_tools(a2a_url)

    async def go():
        paused = await submit(REVIEW_CLAIM)
        again = await check(paused["claim_task_id"])
        done = await submit(CLAIM)
        return paused, again, done

    paused, again, done = run(go())
    assert paused["status"] == "waiting_for_adjuster"
    assert again["status"] == "waiting_for_adjuster"
    assert again["claim_task_id"] == paused["claim_task_id"]
    assert done["status"] == "completed" and "approved" in done["message"]
