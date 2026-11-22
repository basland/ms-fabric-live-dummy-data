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


class FabricClient:
    def __init__(
        self,
        token_provider: Callable[[], str] | None = None,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 6,
        lro_timeout: float = 1800,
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

    def _url(self, path: str) -> str:
        return path if path.startswith("http") else f"{API}/{path.lstrip('/')}"

    def request(self, method: str, path: str, body: Any = None, *, wait: bool = True) -> Any:
        url = self._url(path)
        data = None if body is None else json.dumps(body).encode("utf-8")
        for attempt in range(self.max_retries + 1):
            headers = {
                "Authorization": f"Bearer {self.token_provider()}",
                "User-Agent": USER_AGENT,
                "Accept": "application/json",
            }
            if data is not None:
                headers["Content-Type"] = "application/json"
            resp = self.transport(method, url, headers, data)
            if resp.status in RETRY_STATUS and attempt < self.max_retries:
                self.sleep(_retry_after(resp, attempt))
                continue
            if resp.status == 202 and wait:
                return self._wait(resp)
            if resp.status >= 400:
                msg = resp.body.get("message") if isinstance(resp.body, dict) else str(resp.body)
                raise FabricApiError(resp.status, msg or "request failed", resp.body)
            if resp.status == 202:
                return {
                    "_location": resp.header("Location"),
                    "_operation_id": resp.header("x-ms-operation-id"),
                }
            return resp.body
        raise FabricApiError(429, "too many retries")  # pragma: no cover

    def _wait(self, resp: Response) -> Any:
        location = resp.header("Location")
        op_id = resp.header("x-ms-operation-id")
        if not location:
            return resp.body
        deadline = time.monotonic() + self.lro_timeout
        while True:
            self.sleep(_retry_after(resp, 0, default=2.0))
            resp = self.transport(
                "GET",
                location,
                {"Authorization": f"Bearer {self.token_provider()}", "User-Agent": USER_AGENT},
                None,
            )
            if resp.status in RETRY_STATUS:
                continue
            if resp.status >= 400:
                raise FabricApiError(resp.status, "long-running operation failed", resp.body)
            body = resp.body if isinstance(resp.body, dict) else {}
            state = str(body.get("status", "")).lower()
            if state in ("succeeded", "completed"):
                if op_id or "/operations/" in location:
                    result_url = (
                        f"{API}/operations/{op_id}/result" if op_id else location.rstrip("/") + "/result"
                    )
                    res = self.transport(
                        "GET",
                        result_url,
                        {"Authorization": f"Bearer {self.token_provider()}", "User-Agent": USER_AGENT},
                        None,
                    )
                    if res.status < 400:
                        return res.body
                return body
            if state in ("failed", "cancelled", "canceled"):
                raise FabricApiError(500, f"long-running operation {state}", body)
            if resp.status == 200 and not state:
                return resp.body
            if time.monotonic() > deadline:
                raise FabricApiError(504, "long-running operation timed out", body)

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
