"""Durable HTTP picture jobs; the standalone/CLI in-memory repository is unchanged."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from typing import Any

from common.task_runtime import ExecutionContext, ExecutionFailed
from common.task_store import IdentityConflict, TaskRecord, TaskStore
from picture.application.use_cases import create_orchestrator
from picture.domain.enums import JobStatus
from picture.domain.exceptions import JobNotFoundError
from picture.domain.models import PictureJob
from picture.infra.config import get_settings


def settings_fingerprint() -> str:
    encoded = json.dumps(get_settings().model_dump(mode="json"), sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def snapshot(record: TaskRecord) -> PictureJob:
    job = PictureJob.model_validate(record.data)
    job.created_at = datetime.fromtimestamp(record.created_at, timezone.utc)
    job.updated_at = datetime.fromtimestamp(record.updated_at, timezone.utc)
    job.completed_at = datetime.fromtimestamp(record.completed_at, timezone.utc) if record.completed_at else None
    if record.state == "queued":
        job.status = JobStatus.QUEUED
    elif record.state == "failed":
        job.status = JobStatus.FAILED
        job.error = record.error
        job.error_info = {**(job.error_info or {}), "code": record.error_code,
            "stage": "picture_pipeline", "message": record.error, "retryable": False}
    elif record.state == "running" and job.status in {JobStatus.CREATED, JobStatus.QUEUED, JobStatus.DONE, JobStatus.DROPPED, JobStatus.FAILED}:
        # Completion remains private until the runtime's final fenced commit.
        job.status = JobStatus.DETECTING
    return job


class PictureTaskRepository:
    def __init__(self, store: TaskStore, context: ExecutionContext | None = None):
        self.store, self.context = store, context

    def get_job(self, job_id: str) -> PictureJob:
        record = self.store.get(job_id)
        if record is None:
            raise JobNotFoundError(job_id)
        return snapshot(record)

    def save_job(self, job: PictureJob) -> None:
        if self.context is None or job.job_id != self.context.record.task_id:
            raise IdentityConflict("Picture writes require a live execution or an explicit review")
        self.context.publish(job.model_dump(mode="json"))

    @contextmanager
    def review(self, job_id: str):
        # Local Linux filesystem lock: no SQLite write transaction during rendering.
        lock_dir = self.store.path.parent / "review-locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        name = hashlib.sha256((self.store.namespace + ":" + job_id).encode()).hexdigest()
        with (lock_dir / (name + ".lock")).open("a+b") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise IdentityConflict("Picture review is already in progress") from exc
            try:
                record = self.store.get(job_id)
                if record is None:
                    raise JobNotFoundError(job_id)
                if record.state != "completed":
                    raise IdentityConflict("Only completed picture tasks can be reviewed")
                yield _ReviewRepository(self.store, record)
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


class _ReviewRepository(PictureTaskRepository):
    def __init__(self, store: TaskStore, record: TaskRecord):
        super().__init__(store)
        self.record = record
        self.expected_data = record.data

    def save_job(self, job: PictureJob) -> None:
        if job.job_id != self.record.task_id:
            raise IdentityConflict("Review cannot replace a different task")
        data = job.model_dump(mode="json")
        self.store.amend_completed(job.job_id, self.expected_data, data)
        self.expected_data = data


def enqueue(store: TaskStore, job: PictureJob, *, upload_identity: str = "") -> tuple[PictureJob, bool]:
    options = {key: value for key, value in job.options.items() if key not in {"idempotency_key", "platform_task_id"}}
    identity = {"tenant_id": job.tenant_id, "source": job.source.model_dump(mode="json"),
        "profile": job.profile, "options": options, "contract_version": job.contract_version,
        "settings_fingerprint": settings_fingerprint()}
    if upload_identity:
        identity["source"] = {**identity["source"], "uri": upload_identity}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    job.status = JobStatus.QUEUED
    data = job.model_dump(mode="json")
    record, created = store.submit(job.job_id, {"job": data, "settings_fingerprint": identity["settings_fingerprint"]}, data,
        keys={"idempotency_key": job.idempotency_key, "platform_task_id": job.platform_task_id}, scope=job.tenant_id,
        fingerprint=fingerprint, root_task_id=str(job.options.get("root_task_id") or job.job_id),
        parent_task_id=str(job.options.get("parent_task_id") or ""))
    return snapshot(record), created


def execute(context: ExecutionContext) -> dict[str, Any]:
    if settings_fingerprint() != context.record.request["settings_fingerprint"]:
        raise ExecutionFailed("Picture configuration changed while queued", "TASK_CONFIGURATION_CHANGED")
    job = PictureJob.model_validate(context.record.request["job"])
    repo = PictureTaskRepository(context.store, context)
    try:
        result = create_orchestrator(get_settings(), repository=repo).execute(job)
        repo.save_job(result)
    except Exception as exc:
        raise ExecutionFailed(str(exc), "PICTURE_PIPELINE_FAILED") from exc
    if result.status == JobStatus.FAILED:
        raise ExecutionFailed(result.error or "Picture pipeline failed", "PICTURE_PIPELINE_FAILED")
    if result.status not in {JobStatus.DONE, JobStatus.DROPPED}:
        raise ExecutionFailed("Picture pipeline returned a nonterminal state", "PICTURE_PIPELINE_FAILED")
    return result.model_dump(mode="json")
