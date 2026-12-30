"""Client for delegating video frames to the picture compliance API."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from common.task_client import child_task_key, retry_delay
from picture.domain.models import PictureJob
from picture.domain.visual_safety import BY_LABEL
from video.domain.operators import CSA_LABELS


@dataclass(frozen=True)
class PictureApiConfig:
    base_url: str = "http://127.0.0.1:19012"
    submit_path: str = "/v1/picture/jobs"
    status_path: str = "/v1/picture/jobs/{job_id}"
    report_path: str = "/v1/picture/jobs/{job_id}/report"
    health_path: str = "/api/v1/health"
    timeout_seconds: int = 30
    task_timeout_seconds: int = 1800
    poll_interval_seconds: float = 1.0


class PictureApiObservation:
    """Thread-safe, privacy-safe counters for Picture API orchestration."""

    _OPERATIONS = ("health", "submit", "status_poll", "report")

    def __init__(self) -> None:
        self._lock = Lock()
        self._instrumented = False
        self._reason = "observer has not been attached to a Picture API client"
        self._requests = {
            operation: {"attempts": 0, "successes": 0, "failures": 0}
            for operation in self._OPERATIONS
        }
        self._logical_jobs = {"attempted": 0, "completed": 0, "failed": 0}

    def attach(self) -> None:
        """Mark this observer active after a client explicitly attaches it."""
        with self._lock:
            self._instrumented = True
            self._reason = ""

    def mark_uninstrumented(self, reason: str) -> None:
        """Record why an optional observer could not be bound to a client."""
        with self._lock:
            self._instrumented = False
            self._reason = str(reason or "observer was not attached")

    def record_request_attempt(self, operation: str) -> None:
        with self._lock:
            counters = self._requests.get(operation)
            if counters is not None:
                counters["attempts"] += 1

    def record_request_success(self, operation: str) -> None:
        with self._lock:
            counters = self._requests.get(operation)
            if counters is not None:
                counters["successes"] += 1

    def record_request_failure(self, operation: str) -> None:
        with self._lock:
            counters = self._requests.get(operation)
            if counters is not None:
                counters["failures"] += 1

    def record_logical_job_attempt(self) -> None:
        with self._lock:
            self._logical_jobs["attempted"] += 1

    def record_logical_job_completed(self) -> None:
        with self._lock:
            self._logical_jobs["completed"] += 1

    def record_logical_job_failed(self) -> None:
        with self._lock:
            self._logical_jobs["failed"] += 1

    def snapshot(self) -> dict[str, Any]:
        """Return JSON-safe counters without request or payload details."""
        with self._lock:
            requests = {
                operation: dict(self._requests[operation])
                for operation in self._OPERATIONS
            }
            total = {
                field: sum(item[field] for item in requests.values())
                for field in ("attempts", "successes", "failures")
            }
            return {
                "schema": "video.picture_api_observation",
                "version": "1.0",
                "instrumented": self._instrumented,
                "status": "observed" if self._instrumented else "unknown",
                "reason": self._reason,
                "requests": {"total": total, **requests},
                "logical_jobs": dict(self._logical_jobs),
            }


class PictureComplianceApiClient:
    """Submit sampled frames to the picture service and return PictureJob models."""

    def __init__(self, config: PictureApiConfig | None = None):
        self.config = config or PictureApiConfig()
        self._observer: Any | None = None

    def attach_observer(self, observer: Any) -> None:
        """Attach an optional counter without changing the client constructor contract."""
        self._observer = observer
        attach = getattr(observer, "attach", None)
        if callable(attach):
            attach()

    # Keep a short attach alias for compatible client capability probing.
    attach = attach_observer

    def check_health(self) -> None:
        payload = self._request("GET", self._url(self.config.health_path), operation="health")
        status = str(payload.get("status") or "").lower()
        service = str(payload.get("service") or "")
        if status not in {"healthy", "ok", "ready"}:
            raise RuntimeError(f"Picture compliance API is not healthy: {payload}")
        if service and service != "picture-compliance-checker":
            raise RuntimeError(f"Unexpected picture compliance API service: {service}")

    def run_frame(
        self,
        *,
        image_uri: str,
        tenant_id: str,
        profile: str,
        options: dict[str, Any],
    ) -> PictureJob:
        self._record_logical_job_attempt()
        try:
            deadline = time.monotonic() + max(1, self.config.task_timeout_seconds)
            parent_id = str(options.get("_runtime_parent_task_id") or Path(image_uri).parent)
            root_id = str(options.get("_runtime_root_task_id") or parent_id)
            task_options = {
                key: value for key, value in options.items()
                if not key.startswith("_runtime_") and key not in {"idempotency_key", "platform_task_id"}
            }
            # The video catalog exposes CSA IDs. The picture visual contract uses VSA,
            # while OCR text checks still take the original CSA IDs.
            visual_ids = task_options.get("visual_safety_operator_ids")
            if visual_ids:
                task_options["visual_safety_operator_ids"] = [_picture_visual_id(item) for item in visual_ids]
            task_options.update(root_task_id=root_id, parent_task_id=parent_id)
            task_options["idempotency_key"] = child_task_key("video-frame", parent_id, Path(image_uri).read_bytes(),
                {"tenant_id": tenant_id, "profile": profile, "image_uri": image_uri, "options": task_options})
            submit_payload = {
                "tenant_id": tenant_id,
                "source": {
                    "type": "file",
                    "uri": image_uri,
                    "mime_type": "image/png",
                },
                "mode": "compliance_only",
                "profile": profile,
                "options": task_options,
            }
            created = self._request(
                "POST",
                self._url(self.config.submit_path),
                submit_payload,
                operation="submit",
                deadline=deadline,
            )
            job_id = str(created.get("job_id") or "")
            if not job_id:
                raise RuntimeError(f"Picture compliance API did not return job_id: {created}")
            self._wait_for_completion(job_id, deadline=deadline)
            report = self._request(
                "GET",
                self._url(self.config.report_path, job_id=job_id),
                operation="report",
                deadline=deadline,
            )
            result = picture_job_from_api_report(report)
        except Exception:
            self._record_logical_job_failed()
            raise
        self._record_logical_job_completed()
        return result

    def _wait_for_completion(self, job_id: str, *, deadline: float) -> None:
        while time.monotonic() < deadline:
            payload = self._request(
                "GET",
                self._url(self.config.status_path, job_id=job_id),
                operation="status_poll",
                deadline=deadline,
            )
            status = str(payload.get("status") or "").upper()
            if status in {"DONE", "DROPPED"}:
                return
            if status == "FAILED":
                raise RuntimeError(payload.get("error") or f"Picture compliance job failed: {job_id}")
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(max(0.1, self.config.poll_interval_seconds), remaining))
        raise TimeoutError(f"Picture compliance job timed out: {job_id}")

    def _url(self, path: str, **values: str) -> str:
        resolved_path = path.format(**values)
        return self.config.base_url.rstrip("/") + "/" + resolved_path.lstrip("/")

    def _request(
        self,
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        *,
        operation: str | None = None,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        deadline = deadline if deadline is not None else time.monotonic() + max(1, self.config.timeout_seconds)
        for attempt in range(6):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Picture compliance task deadline exceeded")
            try:
                result = self._request_once(method, url, payload, operation=operation,
                    timeout=min(max(1, self.config.timeout_seconds), remaining))
                if time.monotonic() >= deadline:
                    raise TimeoutError("Picture compliance task deadline exceeded")
                return result
            except RuntimeError as exc:
                cause = exc.__cause__
                transient = isinstance(cause, HTTPError) and (
                    cause.code == 429 or (method == "GET" and cause.code in {502, 503, 504}))
                transient = transient or (method == "GET" and isinstance(cause, (URLError, OSError)) and not isinstance(cause, HTTPError))
                # A POST transport failure can mean acceptance with a lost response. Never replay it.
                if not transient or attempt == 5:
                    raise
                value = cause.headers.get("Retry-After", "") if isinstance(cause, HTTPError) and cause.headers else ""
                delay = retry_delay(value, attempt)
                if delay >= deadline - time.monotonic():
                    raise TimeoutError("Insufficient time to retry picture admission/poll") from exc
                time.sleep(delay)
        raise AssertionError("Unreachable")

    def _request_once(self, method: str, url: str, payload: dict[str, Any] | None, *,
                      operation: str | None, timeout: float) -> dict[str, Any]:
        request_operation = operation or self._infer_operation(url)
        self._record_request_attempt(request_operation)
        try:
            body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
            request = Request(url, data=body, method=method)
            request.add_header("Accept", "application/json")
            if body is not None:
                request.add_header("Content-Type", "application/json; charset=utf-8")
            try:
                with urlopen(request, timeout=timeout) as response:
                    raw = response.read().decode("utf-8")
            except HTTPError as exc:
                try:
                    detail = exc.read().decode("utf-8", errors="replace")
                finally:
                    exc.close()
                raise RuntimeError(f"Picture compliance API HTTP {exc.code}: {detail}") from exc
            except (URLError, OSError) as exc:
                reason = exc.reason if isinstance(exc, URLError) else str(exc)
                raise RuntimeError(f"Picture compliance API request failed: {reason}") from exc
            if not raw:
                data: dict[str, Any] = {}
            else:
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Picture compliance API returned non-JSON response: {raw[:200]!r}") from exc
                if not isinstance(parsed, dict):
                    raise RuntimeError(f"Picture compliance API returned unexpected response: {parsed!r}")
                data = parsed
        except Exception:
            self._record_request_failure(request_operation)
            raise
        self._record_request_success(request_operation)
        return data

    def _infer_operation(self, url: str) -> str | None:
        path = str(url).split("?", 1)[0].rstrip("/")
        if path.endswith(self.config.health_path.rstrip("/")):
            return "health"
        if path.endswith("/report"):
            return "report"
        if path.endswith(self.config.submit_path.rstrip("/")):
            return "submit"
        if self.config.status_path.rstrip("/").split("{job_id}", 1)[0].rstrip("/") in path:
            return "status_poll"
        return None

    def _record_request_attempt(self, operation: str | None) -> None:
        record = getattr(self._observer, "record_request_attempt", None)
        if callable(record) and operation:
            record(operation)

    def _record_request_success(self, operation: str | None) -> None:
        record = getattr(self._observer, "record_request_success", None)
        if callable(record) and operation:
            record(operation)

    def _record_request_failure(self, operation: str | None) -> None:
        record = getattr(self._observer, "record_request_failure", None)
        if callable(record) and operation:
            record(operation)

    def _record_logical_job_attempt(self) -> None:
        record = getattr(self._observer, "record_logical_job_attempt", None)
        if callable(record):
            record()

    def _record_logical_job_completed(self) -> None:
        record = getattr(self._observer, "record_logical_job_completed", None)
        if callable(record):
            record()

    def _record_logical_job_failed(self) -> None:
        record = getattr(self._observer, "record_logical_job_failed", None)
        if callable(record):
            record()


def _picture_visual_id(operator_id: str) -> str:
    label = CSA_LABELS.get(operator_id, "").replace("content.", "visual.", 1)
    check = BY_LABEL.get(label)
    return check.id if check else operator_id


def picture_job_from_api_report(report: dict[str, Any]) -> PictureJob:
    """Rehydrate the picture API full report into the domain model used by video."""
    if not isinstance(report, dict):
        raise TypeError("picture API report must be a dict")
    artifacts = report.get("artifacts") if isinstance(report.get("artifacts"), dict) else {}
    payload = {
        "job_id": report.get("job_id"),
        "tenant_id": report.get("tenant_id", ""),
        "status": report.get("status", "DONE"),
        "route": report.get("route"),
        "source": report.get("source") or {"uri": ""},
        "profile": report.get("profile", "default_cn_enterprise"),
        "options": report.get("options") if isinstance(report.get("options"), dict) else {},
        "precheck": report.get("precheck") if isinstance(report.get("precheck"), dict) else {},
        "step_audits": report.get("step_audits") if isinstance(report.get("step_audits"), list) else [],
        "findings": report.get("findings") if isinstance(report.get("findings"), list) else [],
        "moderation_result": report.get("moderation"),
        "redaction_operations": report.get("redaction_operations") if isinstance(report.get("redaction_operations"), list) else [],
        "policy_result": report.get("policy_snapshot") if isinstance(report.get("policy_snapshot"), dict) else None,
        "compliant_image_uri": artifacts.get("compliant_uri"),
        "overlay_image_uri": artifacts.get("overlay_uri"),
        "report_uri": artifacts.get("report_uri"),
        "annotation_package_uri": artifacts.get("annotation_package_uri"),
        "audit_package_uri": artifacts.get("audit_package_uri"),
        "provider_versions": report.get("provider_versions") if isinstance(report.get("provider_versions"), dict) else {},
        "step_latencies": report.get("latency_ms") if isinstance(report.get("latency_ms"), dict) else {},
        "degrade_events": report.get("degrade_events") if isinstance(report.get("degrade_events"), list) else [],
        "trust_level": report.get("trust_level", "full"),
        "created_at": report.get("created_at"),
        "updated_at": report.get("updated_at"),
        "completed_at": report.get("completed_at"),
        "error": report.get("error"),
        "error_detail": report.get("error_detail"),
    }
    return PictureJob.model_validate({key: value for key, value in payload.items() if value is not None})
