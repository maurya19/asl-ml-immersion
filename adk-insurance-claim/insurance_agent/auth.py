"""Bearer-token authentication for the A2A and MCP servers and their clients.

Servers: set ``A2A_API_KEYS`` (A2A server) or ``MCP_API_KEYS`` (MCP server)
to a comma-separated list of accepted keys; more than one lets you rotate a
key without downtime. Every request must then carry
``Authorization: Bearer <key>``. The A2A agent card stays public so other
agents can still discover the server; the card declares the bearer scheme.
With no keys set the server is open, and logs a warning at startup.

Clients: set ``INSURANCE_A2A_TOKEN`` / ``INSURANCE_MCP_TOKEN`` to the key to
send. The helpers here turn those into request headers.

STDIO MCP has no authentication: the client launched the server process
itself, so the operating system already limits who can talk to it.
"""

import hmac
import json
import logging
import os
from typing import Dict, Iterable, List

logger = logging.getLogger(__name__)

A2A_KEYS_ENV = "A2A_API_KEYS"
MCP_KEYS_ENV = "MCP_API_KEYS"
A2A_TOKEN_ENV = "INSURANCE_A2A_TOKEN"
MCP_TOKEN_ENV = "INSURANCE_MCP_TOKEN"

BEARER_SCHEME_NAME = "bearer"


def keys_from_env(env_var: str) -> List[str]:
    """Accepted keys from a comma-separated environment variable."""
    return [k.strip() for k in os.environ.get(env_var, "").split(",") if k.strip()]


def bearer_headers(token_env: str) -> Dict[str, str]:
    """``Authorization`` header for the token in ``token_env`` (empty if unset)."""
    token = os.environ.get(token_env, "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


class BearerAuthMiddleware:
    """ASGI middleware that rejects HTTP requests without a valid bearer key.

    Args:
        app: The ASGI app to protect.
        keys: Accepted keys. Empty means no authentication.
        public_paths: Paths served without a key (for example the agent card).
        name: Server name for log messages.
    """

    def __init__(
        self,
        app,
        keys: Iterable[str],
        public_paths: Iterable[str] = (),
        name: str = "server",
    ):
        self.app = app
        self.keys = [k.encode() for k in keys]
        self.public_paths = set(public_paths)
        if not self.keys:
            logger.warning(
                "%s has no API keys configured: anyone who can reach it can use it",
                name,
            )

    def _authorized(self, scope) -> bool:
        for header, value in scope.get("headers", []):
            if header == b"authorization":
                scheme, _, token = value.partition(b" ")
                if scheme.lower() != b"bearer" or not token:
                    return False
                # Compare against every key in constant time.
                return any(hmac.compare_digest(token.strip(), k) for k in self.keys)
        return False

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or not self.keys
            or scope.get("path") in self.public_paths
            or self._authorized(scope)
        ):
            await self.app(scope, receive, send)
            return
        body = json.dumps({"error": "unauthorized"}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"www-authenticate", b'Bearer realm="insurance-claims"'),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
