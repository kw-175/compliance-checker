"""Bounded task submission/polling; 429 is admission backpressure, not a verdict."""
from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import time
from typing import Any

import httpx


def child_task_key(kind: str, parent_id: str, content: bytes, options: dict[str, Any]) -> str:
    digest = hashlib.sha256(content).hexdigest()
    identity = json.dumps([kind, parent_id, digest, options], sort_keys=True, ensure_ascii=False, default=str)
    return kind + ":" + hashlib.sha256(identity.encode()).hexdigest()


def _retry_delay(response: httpx.Response | None, attempt: int) -> float:
    return retry_delay(response.headers.get("Retry-After", "") if response is not None else "", attempt)


def retry_delay(value: str, attempt: int) -> float:
    """Shared numeric/HTTP-date Retry-After policy for HTTPX and urllib callers."""
    try:
        seconds = float(value)
    except ValueError:
        try:
            stamp = parsedate_to_datetime(value)
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            seconds = (stamp - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            seconds = min(5.0, .5 * 2 ** attempt)
    if not 0 <= seconds < float("inf"):
        seconds = min(5.0, .5 * 2 ** attempt)
    return max(.1, seconds)


def _request(client: httpx.Client, method: str, url: str, *, deadline: float,
             timeout: float, payload: dict[str, Any] | None = None) -> httpx.Response:
    for attempt in range(6):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Remote task deadline exceeded")
        response = None
        try:
            options: dict[str, Any] = {"timeout": min(timeout, remaining)}
            if payload is not None:
                options["json"] = payload
            response = getattr(client, method.lower())(url, **options)
        except httpx.TransportError:
            # A failed POST response is ambiguous: the job may already exist.
            # Do not blindly resubmit against older/non-durable servers.
            if method == "POST" or attempt == 5:
                raise
        else:
            transient = response.status_code == 429 or (method == "GET" and response.status_code in {502, 503, 504})
            if not transient or attempt == 5:
                response.raise_for_status()
                return response
        delay = _retry_delay(response, attempt)
        if response is not None:
            response.close()
        if delay >= deadline - time.monotonic():
            raise TimeoutError("Insufficient time to retry remote task admission/poll")
        time.sleep(delay)
    raise AssertionError("Unreachable")


def run_remote_task(client: httpx.Client, *, submit_url: str, status_url: str, result_url: str,
                    payload: dict[str, Any], timeout_seconds: float,
                    submit_timeout: float = 30, poll_timeout: float = 30,
                    poll_interval: float = .5) -> dict[str, Any]:
    """One overall budget includes submission backoff, polling and result fetch.

    URL templates contain {task_id}. Server task failures are never retried;
    timeout does not imply that remote execution was canceled.
    """
    if not payload.get("idempotency_key"):
        raise ValueError("Remote task submission requires an idempotency key")
    if min(timeout_seconds, submit_timeout, poll_timeout) <= 0 or poll_interval < 0:
        raise ValueError("Invalid remote task timeout settings")
    deadline = time.monotonic() + timeout_seconds
    response = _request(client, "POST", submit_url, deadline=deadline, timeout=submit_timeout, payload=payload)
    task_id = str(response.json().get("task_id") or "").strip()
    if not task_id:
        raise RuntimeError("Remote task service did not return task_id")
    while True:
        response = _request(client, "GET", status_url.format(task_id=task_id), deadline=deadline, timeout=poll_timeout)
        status = response.json()
        state = str(status.get("status") or "").lower()
        if state == "completed":
            result = _request(client, "GET", result_url.format(task_id=task_id), deadline=deadline, timeout=poll_timeout).json()
            result["remote_task_id"] = task_id
            return result
        if state in {"failed", "canceled", "cancelled", "interrupted"}:
            raise RuntimeError(status.get("error") or f"Remote task {task_id} {state}")
        if state not in {"pending", "queued", "running", "processing", "waiting"}:
            raise RuntimeError(f"Unknown remote task status: {state!r}")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Remote task {task_id} did not complete in time")
        time.sleep(min(max(.01, poll_interval), remaining))
