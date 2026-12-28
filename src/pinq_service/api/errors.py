"""The error envelope and the one mapping from exceptions to it.

Every error body is `{"error": {"code": ..., "message": ..., "run_id"?: ..., ...}}`:

  ValidationError (pydantic)       422 validation          errors without input values
  RequestValidationError (FastAPI) 422 validation          (headers carry credentials)
  LimitsError                      422 limits
  FormatError                      422 format
  NoUsableSources                  422 no_usable_sources   + warnings
  IdempotencyConflict              409 idempotency_conflict
  UpstreamUnavailable              503 upstream_unavailable + stage (never upstream text)
  ApiError                         its own status/code     401/403/404/413/429/503 ...
  anything else                    500 internal            no exception text at all

`run_id` is included whenever a run id was assigned, `retry_after_s` whenever the response has a
Retry-After. The stream's `error` event and the MCP tool's error result carry the same inner
object, and no header.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from starlette.responses import JSONResponse

from pinq_service.driver import NoUsableSources, UpstreamUnavailable
from pinq_service.models import FormatError, LimitsError
from pinq_service.redaction import format_exception
from pinq_service.runstore import IdempotencyConflict

logger = logging.getLogger(__name__)


class ApiError(Exception):
    """An error the edge raises itself, with its status, code and a safe message."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        headers: Mapping[str, str] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.headers = dict(headers or {})
        self.extra = dict(extra or {})


def unauthorized(message: str = "a valid bearer API key is required") -> ApiError:
    return ApiError(401, "unauthorized", message, headers={"WWW-Authenticate": "Bearer"})


def _validation_details(errors: list[Any]) -> list[dict[str, Any]]:
    # Only location, message and type: never "input" (a header value is a credential) and
    # never "ctx" (it can hold the offending value, or objects that are not JSON).
    return [
        {
            "loc": [str(p) for p in e.get("loc", ())],
            "msg": str(e.get("msg", "")),
            "type": e.get("type"),
        }
        for e in errors
    ]


def classify(exc: BaseException) -> tuple[int, dict[str, Any], dict[str, str]]:
    """(status, the inner error object, response headers) for `exc`."""
    if isinstance(exc, ApiError):
        return exc.status, {"code": exc.code, "message": exc.message, **exc.extra}, exc.headers
    if isinstance(exc, ValidationError):
        details = exc.errors(include_input=False, include_url=False, include_context=False)
        return (
            422,
            {
                "code": "validation",
                "message": "the request is invalid",
                "errors": _validation_details(list(details)),
            },
            {},
        )
    if isinstance(exc, RequestValidationError):
        return (
            422,
            {
                "code": "validation",
                "message": "the request is invalid",
                "errors": _validation_details(list(exc.errors())),
            },
            {},
        )
    if isinstance(exc, LimitsError):
        return 422, {"code": "limits", "message": str(exc)}, {}
    if isinstance(exc, FormatError):
        return 422, {"code": "format", "message": str(exc)}, {}
    if isinstance(exc, NoUsableSources):
        return (
            422,
            {"code": "no_usable_sources", "message": str(exc), "warnings": list(exc.warnings)},
            {},
        )
    if isinstance(exc, IdempotencyConflict):
        return 409, {"code": "idempotency_conflict", "message": str(exc)}, {}
    if isinstance(exc, UpstreamUnavailable):
        return (
            503,
            {
                "code": "upstream_unavailable",
                "stage": exc.stage,
                "message": f"the {exc.stage} is unavailable",
            },
            {},
        )
    logger.error("internal error: %s", type(exc).__name__)
    logger.debug("internal error traceback:\n%s", format_exception(exc))
    return 500, {"code": "internal", "message": "internal error"}, {}


def error_object(
    exc: BaseException, run_id: str | None = None
) -> tuple[int, dict[str, Any], dict[str, str]]:
    status, inner, headers = classify(exc)
    if "Retry-After" in headers:
        inner["retry_after_s"] = int(headers["Retry-After"])
    if run_id:
        inner["run_id"] = run_id
    return status, inner, headers


def error_response(exc: BaseException, run_id: str | None = None) -> JSONResponse:
    status, inner, headers = error_object(exc, run_id)
    return JSONResponse({"error": inner}, status_code=status, headers=headers)
