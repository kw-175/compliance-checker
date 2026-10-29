"""FastAPI server for video compliance checking."""

from __future__ import annotations

import hashlib
import logging
import json
import shutil
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from starlette.concurrency import run_in_threadpool
from common.task_runtime import ExecutionContext, ExecutionFailed, TaskRuntime, runtime_store
from common.task_store import IdentityConflict, QueueFull, TaskRecord
from video.config.settings import Settings, get_settings
from video.models.schemas import CheckRequest, CheckTaskInfo, TaskStatus
from video.pipeline import VideoCompliancePipeline

logger = logging.getLogger(__name__)
_CONTRACT_VERSION = "compliance-job.v1"
_RESULT_CONTRACT_VERSION = "compliance-result.v1"
_OPERATOR_CATALOG_VERSION = "video-compliance-operators.v1"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    logger.info("Video compliance service starting")
    runtime = TaskRuntime(runtime_store("video"), _run_pipeline)
    app.state.task_runtime = runtime
    runtime.start()
    try:
        yield
    finally:
        await run_in_threadpool(runtime.stop)
        app.state.task_runtime = None
        logger.info("Video compliance service stopping")


app = FastAPI(
    title="Video Data Compliance Checker",
    description="Video compliance service built on top of picture and audio sub-engines.",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


def _status_label(status: TaskStatus | str) -> str:
    value = status.value if isinstance(status, TaskStatus) else str(status)
    return {
        TaskStatus.PENDING.value: "等待执行",
        TaskStatus.RUNNING.value: "检测中",
        TaskStatus.COMPLETED.value: "检测完成",
        TaskStatus.FAILED.value: "检测失败",
    }.get(value, "处理中")


def _operator_ids_from_selection(operator_id: str, selection: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    if operator_id:
        ids.append(operator_id)
    for value in selection.values():
        if isinstance(value, list):
            ids.extend(str(item) for item in value if str(item).strip())
    return list(dict.fromkeys(ids))


def _effective_request(task_id: str, request: CheckRequest) -> dict[str, Any]:
    operator_id = str(request.operator_id or request.options.get("operator_id") or "").strip()
    requested = _operator_ids_from_selection(operator_id, request.operator_selection)
    return {
        "contract_version": request.contract_version or _CONTRACT_VERSION,
        "platform_task_id": request.platform_task_id,
        "idempotency_key": request.idempotency_key,
        "remote_task_id": task_id,
        "modality": "video",
        "root_task_id": request.root_task_id or task_id,
        "parent_task_id": request.parent_task_id,
        "operator_id": operator_id,
        "operator_catalog_version": request.operator_catalog_version or _OPERATOR_CATALOG_VERSION,
        "requested_operator_ids": requested,
        "effective_operator_ids": requested,
        "profile": request.profile,
        "task_context": request.task_context,
        "operator_selection": request.operator_selection,
        "options": request.options,
    }


def _error_info(code: str, stage: str, message: str, retryable: bool = False) -> dict[str, Any]:
    return {
        "code": code,
        "stage": stage,
        "message": message,
        "retryable": retryable,
    }


def _apply_task_contract(task: CheckTaskInfo, effective_request: dict[str, Any]) -> None:
    task.contract_version = effective_request.get("contract_version", _CONTRACT_VERSION)
    task.platform_task_id = effective_request.get("platform_task_id", "")
    task.idempotency_key = effective_request.get("idempotency_key", "")
    task.modality = "video"
    task.stage = "queued"
    task.progress = 0
    task.status_label = _status_label(task.status)
    task.effective_request = effective_request


def _result_consistency(result: dict[str, Any] | None) -> dict[str, Any]:
    payload = result or {}
    risks = payload.get("risk_annotations")
    review_queue = payload.get("review_queue")
    artifacts = payload.get("asset") if isinstance(payload.get("asset"), dict) else {}
    governance = payload.get("governance_result") if isinstance(payload.get("governance_result"), dict) else {}
    policy = payload.get("policy_result") if isinstance(payload.get("policy_result"), dict) else {}
    evidence_count = len(risks) if isinstance(risks, list) else 0
    review_count = len(review_queue) if isinstance(review_queue, list) else 0
    return {
        "modality": "video",
        "evidence_record_count": evidence_count,
        "review_required": bool(governance.get("requires_review")) or review_count > 0,
        "review_task_count": review_count,
        "artifact_keys": sorted(artifacts.keys()) if isinstance(artifacts, dict) else [],
        "decision": str(governance.get("decision") or policy.get("decision") or ""),
    }


def _runtime() -> TaskRuntime:
    runtime = getattr(app.state, "task_runtime", None)
    if runtime is None:
        raise HTTPException(status_code=503, detail="Task runtime is not ready", headers={"Retry-After": "1"})
    return runtime


def _snapshot(record: TaskRecord) -> CheckTaskInfo:
    data = dict(record.data)
    data.update(task_id=record.task_id, status="pending" if record.state == "queued" else record.state,
                created_at=datetime.fromtimestamp(record.created_at, timezone.utc),
                completed_at=datetime.fromtimestamp(record.completed_at, timezone.utc) if record.completed_at is not None else None)
    if record.state == "failed":
        info = dict(data.get("error_info") or {})
        info.update(_error_info(record.error_code, "video_pipeline", record.error,
                               retryable=record.error_code == "TASK_INTERRUPTED"))
        data.update(error=record.error, error_info=info, stage="failed")
    data["status_label"] = _status_label(data["status"])
    return CheckTaskInfo.model_validate(data)


def _load_task(task_id: str) -> CheckTaskInfo | None:
    record = _runtime().store.get(task_id)
    return _snapshot(record) if record is not None else None


def _effective_settings(overrides: dict[str, Any]) -> Settings:
    settings = get_settings()
    values = settings.model_dump()
    values.update({key: value for key, value in overrides.items() if key in type(settings).model_fields})
    return Settings.model_validate(values)


def _settings_fingerprint(settings: Settings) -> str:
    return hashlib.sha256(json.dumps(settings.model_dump(mode="json"), sort_keys=True,
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _enqueue(task_id: str, request: CheckRequest, *, upload_identity: str = "") -> tuple[TaskRecord, bool]:
    try:
        payload = request.model_dump(mode="json", exclude={"idempotency_key", "platform_task_id"})
        stored = {"payload": payload, "settings_fingerprint": _settings_fingerprint(_effective_settings(request.config_overrides))}
        identity = {**stored, "payload": {**payload, "input_path": upload_identity or request.input_path}}
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False,
                                                allow_nan=False).encode()).hexdigest()
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid task options: {exc}") from exc
    task = CheckTaskInfo(task_id=task_id)
    _apply_task_contract(task, _effective_request(task_id, request))
    try:
        return _runtime().store.submit(task_id, stored, task.model_dump(mode="json"), fingerprint=fingerprint,
            keys={"idempotency": request.idempotency_key, "platform": request.platform_task_id},
            scope=request.tenant_id, root_task_id=request.root_task_id, parent_task_id=request.parent_task_id)
    except QueueFull as exc:
        raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "1"}) from exc
    except IdentityConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def _run_pipeline(context: ExecutionContext) -> dict[str, Any]:
    task_id = context.record.task_id
    request = CheckRequest.model_validate(context.record.request["payload"])
    task = dict(context.data)
    task.update(stage="pipeline", progress=35)
    context.publish(task)
    settings = _effective_settings(request.config_overrides)
    if _settings_fingerprint(settings) != context.record.request["settings_fingerprint"]:
        raise ExecutionFailed("Effective settings changed while task was queued; resubmit with a new key",
                              "TASK_CONFIGURATION_CHANGED")
    options = {**request.options, "_runtime_root_task_id": context.record.root_task_id,
               "_runtime_parent_task_id": task_id}
    if request.operator_id:
        options["operator_id"] = request.operator_id
    try:
        pipeline = VideoCompliancePipeline(settings=settings)
        pipeline.run_id = task_id
        pipeline.output_dir = settings.work_dir / task_id
        result = pipeline.execute(
            input_path=request.input_path,
            tenant_id=request.tenant_id,
            profile=request.profile,
            dataset_id=request.dataset_id,
            asset_id=request.asset_id,
            cleaning_run_id=request.cleaning_run_id,
            task_context=request.task_context,
            operator_selection=request.operator_selection,
            options=options,
        )
    except Exception as exc:
        logger.exception("Task %s failed", task_id)
        raise ExecutionFailed(str(exc), "VIDEO_PIPELINE_FAILED") from exc
    task.update(result=result.model_dump(mode="json"), progress=100)
    if str(getattr(result.status, "value", result.status)) == "failed":
        # A pipeline may return a failed result rather than raise: retain its diagnostics.
        task.update(stage="failed", error_info={"error_type": result.error_detail} if result.error_detail else {})
        context.publish(task)
        raise ExecutionFailed(result.error or "Video pipeline failed", "VIDEO_PIPELINE_FAILED")
    task["stage"] = "completed"
    return task


@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    counts = _runtime().store.counts()
    return {
        "status": "healthy",
        "service": "video-compliance-checker",
        "version": "0.1.0",
        "active_tasks": counts["running"],
        "queued_tasks": counts["queued"],
        "task_storage": "sqlite",
        "model_readiness": "not_checked",
    }


@app.post("/api/v1/check", response_model=CheckTaskInfo)
def submit_check(request: CheckRequest) -> CheckTaskInfo:
    record, _ = _enqueue(uuid.uuid4().hex, request)
    return _snapshot(record)


@app.post("/api/v1/check-file", response_model=CheckTaskInfo)
def submit_check_file(
    file: UploadFile = File(...),
    request: str = Form("{}"),
) -> CheckTaskInfo:
    try:
        payload = json.loads(request or "{}")
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"request must be JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="request must be a JSON object")
    task_id = uuid.uuid4().hex
    settings = get_settings()
    filename = Path(file.filename or "input.dat").name
    upload_dir = settings.work_dir / "uploads" / task_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    input_path = upload_dir / filename
    digest = hashlib.sha256()
    try:
        with input_path.open("wb") as handle:
            while chunk := file.file.read(1024 * 1024):
                handle.write(chunk)
                digest.update(chunk)
        payload["input_path"] = str(input_path)
        try:
            check_request = CheckRequest.model_validate(payload)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid task request: {exc}") from exc
        record, created = _enqueue(task_id, check_request,
            upload_identity=json.dumps([filename, digest.hexdigest()]))
    except BaseException:
        shutil.rmtree(upload_dir)
        raise
    if not created:
        shutil.rmtree(upload_dir)
    return _snapshot(record)


@app.get("/api/v1/status/{task_id}", response_model=CheckTaskInfo)
def get_status(task_id: str) -> CheckTaskInfo:
    task = _load_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    return task


@app.get("/api/v1/result/{task_id}")
def get_result(task_id: str) -> dict[str, Any]:
    task = _load_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    if task.status in {TaskStatus.PENDING, TaskStatus.RUNNING}:
        raise HTTPException(status_code=202, detail="Task is not finished yet")
    if task.status == TaskStatus.FAILED:
        raise HTTPException(status_code=500, detail=task.error or "Task failed")
    return {
        "task_id": task.task_id,
        "contract_version": _RESULT_CONTRACT_VERSION,
        "platform_task_id": task.platform_task_id,
        "idempotency_key": task.idempotency_key,
        "modality": "video",
        "status": task.status.value,
        "status_label": _status_label(task.status),
        "created_at": task.created_at.isoformat(),
        "completed_at": task.completed_at.isoformat() if task.completed_at else None,
        "result": task.result,
        "result_consistency": _result_consistency(task.result),
        "effective_request": task.effective_request,
        "warnings": task.warnings,
        "error_info": task.error_info,
    }


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run("video.server:app", host=settings.server_host, port=settings.server_port, reload=False)
