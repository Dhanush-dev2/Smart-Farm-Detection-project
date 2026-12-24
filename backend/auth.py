"""Optional API key authentication for the SFIDS backend.

Authentication is disabled by default so local offline setups work out of the
box. Set the ``SFIDS_API_KEY`` environment variable to protect endpoints when
exposing the backend on a LAN or a free cloud host.
"""
from __future__ import annotations

import hmac
from starlette.requests import Request
from starlette.websockets import WebSocket


def _extract_token(headers, query_params) -> str:
    api_key = headers.get("x-api-key", "").strip()
    if api_key:
        return api_key
    auth = headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    query_key = query_params.get("api_key", "").strip()
    return query_key


def verify_api_key(expected_key: str, provided_key: str) -> bool:
    """Constant-time check for an API key. Always True when auth is disabled."""
    if not expected_key:
        return True
    if not provided_key:
        return False
    return hmac.compare_digest(expected_key.encode("utf-8"), provided_key.encode("utf-8"))


def is_request_authorized(request: Request, expected_key: str) -> bool:
    if not expected_key:
        return True
    token = _extract_token(request.headers, request.query_params)
    return verify_api_key(expected_key, token)


def is_websocket_authorized(websocket: WebSocket, expected_key: str) -> bool:
    if not expected_key:
        return True
    token = _extract_token(websocket.headers, websocket.query_params)
    return verify_api_key(expected_key, token)
