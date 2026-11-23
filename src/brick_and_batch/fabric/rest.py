"""Minimal Fabric REST client.

Uses sempy's ``FabricRestClient`` when available, otherwise urllib with a token from
``notebookutils.credentials.getToken("pbi")``. Handles long-running operations (202 +
Location / Retry-After, ``/operations/{id}/result``) and retries 429/5xx responses.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from brick_and_batch._version import __version__

API = "https://api.fabric.microsoft.com/v1"
USER_AGENT = f"brick-and-batch/{__version__} (+https://github.com/basland/ms-fabric-live-dummy-data)"
RETRY_STATUS = {429, 500, 502, 503, 504}


class FabricApiError(RuntimeError):
    def __init__(self, status: int, message: str, body: Any = None) -> None:
        super().__init__(f"Fabric API error {status}: {message}")
        self.status = status
        self.body = body


@dataclass
class Response:
    status: int
    headers: dict[str, str]
    body: Any

    def header(self, name: str) -> str | None:
        for k, v in self.headers.items():
            if k.lower() == name.lower():
                return v
        return None


Transport = Callable[[str, str, dict[str, str], bytes | None], Response]


def urllib_transport(method: str, url: str, headers: dict[str, str], data: bytes | None) -> Response:
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
            return Response(resp.status, dict(resp.headers), _parse(raw))
    except urllib.error.HTTPError as err:
        return Response(err.code, dict(err.headers or {}), _parse(err.read()))


def _parse(raw: bytes) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return raw.decode("utf-8", "replace")


CONNECTION_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError)


def error_message(body: Any, default: str = "request failed") -> str:
    """The error text of a Fabric response or failed operation body."""
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            parts = [str(err[k]) for k in ("errorCode", "message") if err.get(k)]
            if parts:
                return ": ".join(parts)
        parts = [str(body[k]) for k in ("errorCode", "message") if body.get(k)]
        if parts:
            return ": ".join(parts)
        return default
    if body:
        return str(body)[:500]
    return default


class FabricClient:
    def __init__(
        self,
        token_provider: Callable[[], str] | None = None,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 6,
        lro_timeout: float = 1800,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if token_provider is None:
            from brick_and_batch.fabric.runtime import get_token

            def token_provider() -> str:
                return get_token("pbi")

        self.token_provider = token_provider
        self.transport = transport or urllib_transport
        self.sleep = sleep
        self.max_retries = max_retries
        self.lro_timeout = lro_timeout
        self.clock = clock

    def _url(self, path: str) -> str:
        return path if path.startswith("http") else f"{API}/{path.lstrip('/')}"

    def _send(self, method: str, url: str, data: bytes | None) -> Response:
        headers = {
            "Authorization": f"Bearer {self.token_provider()}",
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        return self.transport(method, url, headers, data)

    def request(self, method: str, path: str, body: Any = None, *, wait: bool = True) -> Any:
        url = self._url(path)
        data = None if body is None else json.dumps(body).encode("utf-8")
        attempt = 0
        while True:
            try:
                resp = self._send(method, url, data)
            except CONNECTION_ERRORS as exc:
                if attempt >= self.max_retries:
                    raise FabricApiError(0, f"connection failed: {exc}") from exc
                self.sleep(min(2.0**attempt, 60.0))
                attempt += 1
                continue
            if resp.status in RETRY_STATUS and attempt < self.max_retries:
                self.sleep(_retry_after(resp, attempt))
                attempt += 1
                continue
            if resp.status == 202 and wait:
                return self._wait(resp)
            if resp.status >= 400:
                raise FabricApiError(resp.status, error_message(resp.body), resp.body)
            if resp.status == 202:
                return {
                    "_location": resp.header("Location"),
                    "_operation_id": resp.header("x-ms-operation-id"),
                }
            return resp.body

    def _wait(self, resp: Response) -> Any:
        """Poll a long-running operation until it succeeds, fails or ``lro_timeout`` passes.

        The deadline is checked before every poll, so throttling or server errors while polling
        cannot keep it waiting forever."""
        location = resp.header("Location")
        op_id = resp.header("x-ms-operation-id")
        if not location:
            return resp.body
        deadline = self.clock() + self.lro_timeout
        body: Any = None
        last_error = ""
        errors = 0
        delay = _retry_after(resp, 0, default=2.0)
        while True:
            if self.clock() >= deadline:
                detail = f" (last error: {last_error})" if last_error else ""
                raise FabricApiError(
                    504, f"long-running operation timed out after {self.lro_timeout:.0f} s{detail}", body
                )
            self.sleep(delay)
            try:
                resp = self._send("GET", location, None)
            except CONNECTION_ERRORS as exc:
                errors += 1
                last_error = f"connection failed: {exc}"
                if errors > self.max_retries:
                    raise FabricApiError(0, last_error) from exc
                delay = min(2.0**errors, 60.0)
                continue
            if resp.status in RETRY_STATUS:
                last_error = f"{resp.status} {error_message(resp.body, 'while polling')}"
                delay = _retry_after(resp, min(errors, 6), default=None)
                errors += 1
                continue
            if resp.status >= 400:
                raise FabricApiError(
                    resp.status,
                    f"long-running operation failed: {error_message(resp.body)}",
                    resp.body,
                )
            errors = 0
            body = resp.body if isinstance(resp.body, dict) else {}
            state = str(body.get("status", "")).lower()
            if state in ("succeeded", "completed"):
                if op_id or "/operations/" in location:
                    result_url = (
                        f"{API}/operations/{op_id}/result" if op_id else location.rstrip("/") + "/result"
                    )
                    res = self._send("GET", result_url, None)
                    if res.status < 400:
                        return res.body
                return body
            if state in ("failed", "cancelled", "canceled"):
                raise FabricApiError(
                    500, f"long-running operation {state}: {error_message(body, 'no details')}", body
                )
            if resp.status == 200 and not state:
                return resp.body
            delay = _retry_after(resp, 0, default=2.0)

    # convenience ------------------------------------------------------------------------------
    def get(self, path: str) -> Any:
        return self.request("GET", path)

    def post(self, path: str, body: Any = None, *, wait: bool = True) -> Any:
        return self.request("POST", path, body, wait=wait)

    def patch(self, path: str, body: Any) -> Any:
        return self.request("PATCH", path, body)

    def delete(self, path: str) -> Any:
        return self.request("DELETE", path)

    def list(self, path: str, key: str = "value") -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        url: str | None = path
        while url:
            body = self.get(url) or {}
            out.extend(body.get(key, []))
            url = body.get("continuationUri")
        return out


def _retry_after(resp: Response, attempt: int, default: float | None = None) -> float:
    value = resp.header("Retry-After")
    if value:
        try:
            return min(float(value), 60.0)
        except ValueError:
            pass
    return default if default is not None else min(2.0**attempt, 60.0)
