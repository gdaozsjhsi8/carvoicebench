"""Shared exceptions and error classification for realtime Providers."""

from __future__ import annotations

import asyncio
from typing import Any

try:
    from websockets.exceptions import WebSocketException
except ImportError:  # pragma: no cover - voice extras are optional
    WebSocketException = ()


class RetryableProviderError(RuntimeError):
    """Provider failure eligible for retry inside the realtime transport layer."""


class NonRetryableProviderError(RuntimeError):
    """Provider failure excluded from inner transport retry.

    The outer task runner deliberately retries every ordinary exception, so
    this distinction controls only Provider/WebSocket-level retry behavior.
    """


def _websocket_status_code(error: BaseException) -> int | None:
    """Extract an HTTP status from old and new websockets exceptions."""
    raw_status = getattr(error, "status_code", None)
    if raw_status is None:
        response = getattr(error, "response", None)
        raw_status = getattr(response, "status_code", None)
    try:
        return int(raw_status) if raw_status is not None else None
    except (TypeError, ValueError):
        return None


def is_retryable_provider_transport_error(error: BaseException) -> bool:
    """Return whether the broad WebSocket retry policy accepts an error.

    This intentionally matches the original tau2 voice policy: all OS-level
    and WebSocket exceptions are retried, except explicit authentication or
    authorization failures from the WebSocket handshake.
    """

    if isinstance(error, NonRetryableProviderError):
        return False
    if isinstance(error, RetryableProviderError):
        return True
    if isinstance(error, (ConnectionError, TimeoutError, asyncio.TimeoutError)):
        return True
    if isinstance(error, OSError):
        return True

    if not isinstance(error, WebSocketException):
        return False

    status_code = _websocket_status_code(error)
    return status_code not in {401, 403}


_TRANSIENT_ERROR_MARKERS = (
    "server error",
    "server_error",
    "internal server",
    "temporar",
    "timeout",
    "timed out",
    "overload",
    "rate limit",
    "too many requests",
    "connection",
    "websocket",
    "recv_failed",
    "reconnect",
    "service unavailable",
    "gateway",
    "session closed",
    "session expired",
    "no session active",
    "no active response",
    "try again",
)

_PERMANENT_ERROR_MARKERS = (
    "authentication",
    "unauthorized",
    "forbidden",
    "api key",
    "invalid_api_key",
    "permission denied",
    "model not found",
    "model_not_found",
    "model does not exist",
    "unsupported model",
    "invalid request",
    "invalid_request",
    "bad request",
    "invalid argument",
    "invalid_argument",
    "schema",
    "malformed",
    "billing",
    "insufficient quota",
    "insufficient_quota",
    "quota exceeded",
    "quota_exceeded",
)


def provider_application_error(
    provider: str,
    *,
    code: Any = None,
    message: Any = None,
    details: Any = None,
) -> RuntimeError:
    """Classify one Provider application error by retry safety.

    Transport/session failures and explicit server-side transient failures are
    eligible for an inner Provider retry. Authentication, model, schema, and
    other deterministic 4xx-style failures bypass that inner retry and are
    propagated with their original classification. The outer task runner may
    still retry the complete task under its intentionally broad policy.
    """

    code_text = "" if code is None else str(code).strip()
    message_text = "" if message is None else str(message).strip()
    details_text = "" if details is None else str(details).strip()
    searchable = " ".join(
        value.lower() for value in (code_text, message_text, details_text) if value
    )

    retryable = any(marker in searchable for marker in _TRANSIENT_ERROR_MARKERS)
    permanent = any(marker in searchable for marker in _PERMANENT_ERROR_MARKERS)
    if not retryable and not permanent and code_text:
        normalized_code = code_text.lower().replace("-", "_")
        retryable = normalized_code in {
            "408",
            "409",
            "425",
            "429",
            "request_timeout",
            "rate_limit_exceeded",
            "server_error",
            "internal_server_error",
            "service_unavailable",
        } or normalized_code.startswith("5")

    if retryable:
        error_class = RetryableProviderError
    else:
        # Permanent markers and unclassified application-level errors bypass
        # the inner transport retry. The broad outer task retry remains a
        # separate policy layer.
        error_class = NonRetryableProviderError

    parts = [f"{provider} realtime session error"]
    if code_text:
        parts.append(f"code={code_text}")
    if message_text:
        parts.append(f"message={message_text}")
    elif details_text:
        parts.append(f"details={details_text}")
    detail = ", ".join(parts[1:])
    return error_class(f"{parts[0]}: {detail}" if detail else parts[0])
