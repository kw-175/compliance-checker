"""
FastAPI server for audio compliance checking.
"""

from __future__ import annotations

import hashlib
from contextlib import asynccontextmanager
import logging
import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from starlette.concurrency import run_in_threadpool
from common.task_runtime import ExecutionContext, ExecutionFailed, TaskRuntime, runtime_store
from common.task_store import IdentityConflict, QueueFull, TaskRecord
from audio.config.settings import Settings, get_settings
from audio.models.schemas import CheckRequest, CheckTaskInfo, TaskStatus
from audio.pipeline import AudioCompliancePipeline
from audio.text_api_bridge import AudioTextApiBridgeExecutor

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
_CONTRACT_VERSION = "compliance-job.v1"
_RESULT_CONTRACT_VERSION = "compliance-result.v1"
_OPERATOR_CATALOG_VERSION = "audio-compliance-operators.v1"


@asynccontextmanager
async def lifespan(app: FastAPI):
    runtime = TaskRuntime(runtime_store("audio"), _run_pipeline)
    app.state.task_runtime = runtime
    runtime.start()
    try:
        yield
    finally:
        await run_in_threadpool(runtime.stop)
        app.state.task_runtime = None


app = FastAPI(
    title="Audio Data Compliance Checker",
    description="Audio compliance checking microservice with normalization, Qwen3-ASR, text compliance bridge, and timeline reporting.",
    version="0.1.0",
    lifespan=lifespan,
)
# 开放 CORS，便于前端或其他服务直接调用本地 API。
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


def _status_label(status: TaskStatus | str) -> str:
    value = status.value if isinstance(status, TaskStatus) else str(status)
    return {
        TaskStatus.PENDING.value: "等待执行",
        TaskStatus.RUNNING.value: "检测中",
        TaskStatus.COMPLETED.value: "检测完成",
        TaskStatus.FAILED.value: "检测失败",
    }.get(value, "处理中")


def _effective_request(task_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    operator_id = str(payload.get("operator_id") or "").strip()
    requested = [operator_id] if operator_id else []
    return {
        "contract_version": str(payload.get("contract_version") or _CONTRACT_VERSION),
        "platform_task_id": str(payload.get("platform_task_id") or ""),
        "idempotency_key": str(payload.get("idempotency_key") or ""),
        "remote_task_id": task_id,
        "modality": "audio",
        "root_task_id": str(payload.get("root_task_id") or task_id),
        "parent_task_id": str(payload.get("parent_task_id") or ""),
        "operator_id": operator_id,
        "operator_catalog_version": str(payload.get("operator_catalog_version") or _OPERATOR_CATALOG_VERSION),
        "requested_operator_ids": requested,
        "effective_operator_ids": requested,
        "profile": str(payload.get("profile") or "default_cn_enterprise"),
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
    task.modality = "audio"
    task.stage = "queued"
    task.progress = 0
    task.status_label = _status_label(task.status)
    task.effective_request = effective_request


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
        data.update(error=record.error, error_info=_error_info(record.error_code, "audio_pipeline", record.error,
                    retryable=record.error_code == "TASK_INTERRUPTED"))
    data["status_label"] = _status_label(data["status"])
    return CheckTaskInfo.model_validate(data)


def _load_task(task_id: str) -> CheckTaskInfo | None:
    record = _runtime().store.get(task_id)
    return _snapshot(record) if record is not None else None


def _settings_fingerprint(settings: Settings) -> str:
    return hashlib.sha256(json.dumps(settings.model_dump(mode="json"), sort_keys=True,
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _enqueue(task_id: str, paths: list[str], overrides: dict[str, Any], contract: dict[str, Any], *,
             upload_identity: str = "") -> tuple[TaskRecord, bool]:
    options = {key: value for key, value in overrides.items()
               if key not in {"idempotency_key", "platform_task_id", "root_task_id", "parent_task_id"}}
    try:
        settings = _apply_config_overrides(get_settings(), options)
        request = {"input_paths": paths, "config_overrides": options,
                   "settings_fingerprint": _settings_fingerprint(settings),
                   "root_task_id": str(contract.get("root_task_id") or ""),
                   "parent_task_id": str(contract.get("parent_task_id") or "")}
        identity = {**request, "input_paths": upload_identity or paths}
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False,
                                                allow_nan=False).encode()).hexdigest()
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid task options: {exc}") from exc
    task = CheckTaskInfo(task_id=task_id)
    _apply_task_contract(task, _effective_request(task_id, contract))
    try:
        return _runtime().store.submit(task_id, request, task.model_dump(mode="json"), fingerprint=fingerprint,
            keys={"idempotency": str(contract.get("idempotency_key") or ""),
                  "platform": str(contract.get("platform_task_id") or "")},
            scope=str(options.get("tenant_id") or ""),
            root_task_id=request["root_task_id"], parent_task_id=request["parent_task_id"])
    except QueueFull as exc:
        raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "1"}) from exc
    except IdentityConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def _apply_config_overrides(settings: Settings, config_overrides: dict[str, Any]) -> Settings:
    valid_overrides = {
        key: value
        for key, value in config_overrides.items()
        if hasattr(settings, key)
    }
    if not valid_overrides:
        return settings

    payload = settings.model_dump()
    payload.update(valid_overrides)
    return Settings.model_validate(payload)


def _resolve_execution_route(settings: Settings, config_overrides: dict[str, Any]) -> str:
    for key in ("compliance_route", "execution_route", "audio_execution_route", "route"):
        value = str(config_overrides.get(key) or "").strip().lower()
        if value:
            if value in {"api", "bridge", "text_api_bridge", "external_api", "compat"}:
                return "api"
            return "local"
    default_route = str(settings.audio_execution_route or "").strip().lower()
    if default_route in {"api", "bridge", "text_api_bridge", "external_api", "compat"}:
        return "api"
    return "local"


def _serialize_result(result: Any) -> Any:
    if result is None:
        return None
    if hasattr(result, "model_dump"):
        return result.model_dump(mode="json")
    if isinstance(result, dict):
        return result
    return result


def _result_consistency(result: Any) -> dict[str, Any]:
    payload = _serialize_result(result)
    if not isinstance(payload, dict):
        return {"modality": "audio", "evidence_record_count": 0, "review_required": False}
    findings = payload.get("findings")
    supplemental = payload.get("supplemental_findings")
    review_tasks = payload.get("review_tasks")
    evidence_count = (len(findings) if isinstance(findings, list) else 0) + (
        len(supplemental) if isinstance(supplemental, list) else 0
    )
    review_count = len(review_tasks) if isinstance(review_tasks, list) else 0
    return {
        "modality": "audio",
        "evidence_record_count": evidence_count,
        "review_required": bool(payload.get("review_required")) or review_count > 0,
        "review_task_count": review_count,
        "artifact_keys": sorted((payload.get("artifacts") or {}).keys()) if isinstance(payload.get("artifacts"), dict) else [],
        "decision": str(payload.get("decision") or payload.get("conclusion") or ""),
    }



def _run_pipeline(context: ExecutionContext) -> dict[str, Any]:
    task_id = context.record.task_id
    request = context.record.request
    task = dict(context.data)
    task.update(stage="pipeline", progress=35)
    context.publish(task)
    options = dict(request["config_overrides"])
    settings = _apply_config_overrides(get_settings(), options)
    if _settings_fingerprint(settings) != request["settings_fingerprint"]:
        raise ExecutionFailed("Effective settings changed while task was queued; resubmit with a new key",
                              "TASK_CONFIGURATION_CHANGED")
    # Child text tasks retain the root even when this audio task is itself a child.
    options["_runtime_root_task_id"] = context.record.root_task_id
    try:
        output_dir = settings.work_dir / task_id
        if _resolve_execution_route(settings, options) == "api":
            operator_id = str(options.get("operator_id") or "").strip().upper()
            dataset_name = str(options.get("dataset_name") or "").strip() or f"{operator_id}-{task_id}"
            executor = AudioTextApiBridgeExecutor(settings=settings, run_id=task_id, output_dir=output_dir)
            decision = executor.execute(request["input_paths"], operator_id=operator_id,
                dataset_name=dataset_name, config_overrides=options)
        else:
            pipeline = AudioCompliancePipeline(settings=settings)
            pipeline.run_id = task_id
            pipeline.output_dir = output_dir
            decision = pipeline.execute(request["input_paths"])
    except Exception as exc:
        raise ExecutionFailed(str(exc), "AUDIO_PIPELINE_FAILED") from exc
    task.update(result=_serialize_result(decision), stage="completed", progress=100)
    return task


@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    counts = _runtime().store.counts()
    return {
        "status": "healthy",
        "service": "audio-compliance-checker",
        "version": "0.1.0",
        "active_tasks": counts["running"],
        "queued_tasks": counts["queued"],
        "task_storage": "sqlite",
        "model_readiness": "not_checked",
    }


@app.post("/api/v1/check", response_model=CheckTaskInfo)
def submit_check(request: CheckRequest) -> CheckTaskInfo:
    overrides = dict(request.config_overrides)
    if request.operator_id:
        overrides["operator_id"] = request.operator_id
    contract = {**overrides, **request.model_dump(exclude={"config_overrides", "input_paths"})}
    contract["operator_id"] = request.operator_id or str(overrides.get("operator_id") or "")
    record, _ = _enqueue(uuid.uuid4().hex, request.input_paths, overrides, contract)
    return _snapshot(record)


@app.post("/api/v1/check-file", response_model=CheckTaskInfo)
def submit_check_file(
    file: UploadFile = File(...),
    config_overrides: str = Form("{}"),
) -> CheckTaskInfo:
    try:
        overrides = json.loads(config_overrides or "{}")
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"config_overrides must be JSON: {exc}")
    if not isinstance(overrides, dict):
        raise HTTPException(status_code=400, detail="config_overrides must be a JSON object")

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
        record, created = _enqueue(task_id, [str(input_path)], overrides, overrides,
            upload_identity=json.dumps([filename, digest.hexdigest()]))
    except BaseException:
        shutil.rmtree(upload_dir)
        raise
    if not created:
        shutil.rmtree(upload_dir)
    return _snapshot(record)


@app.get("/api/v1/status/{task_id}", response_model=CheckTaskInfo)
def get_status(task_id: str) -> CheckTaskInfo:
    # 状态查询仅返回任务元信息，不携带最终结果体。
    task = _load_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    return CheckTaskInfo(
        task_id=task.task_id,
        status=task.status,
        created_at=task.created_at,
        completed_at=task.completed_at,
        error=task.error,
        contract_version=task.contract_version,
        platform_task_id=task.platform_task_id,
        idempotency_key=task.idempotency_key,
        modality=task.modality,
        stage=task.stage,
        progress=task.progress,
        status_label=_status_label(task.status),
        effective_request=task.effective_request,
        warnings=task.warnings,
        error_info=task.error_info,
    )


@app.get("/api/v1/result/{task_id}/redacted-audio")
def redacted_audio(task_id: str, request: Request) -> FileResponse:
    # Only the co-located platform bridge may retrieve a verified, single-file preview.
    # Never resolve a caller-supplied path or serve a copy fallback.
    if not request.client or request.client.host not in {"127.0.0.1", "::1"}:
        raise HTTPException(status_code=403, detail="Local bridge only")
    missing = HTTPException(status_code=404, detail="No verified audio preview")
    if len(task_id) != 32 or any(c not in "0123456789abcdef" for c in task_id):
        raise missing
    task = _load_task(task_id)
    if not task or task.status != TaskStatus.COMPLETED or not isinstance(task.result, dict):
        raise missing
    files = task.result.get("redacted_audio") or []
    if len(files) != 1 or task.result.get("total_documents") != 1:
        raise missing
    item = files[0]
    if item.get("render_strategy") != "silence" or not (item.get("metadata") or {}).get("silence_verified"):
        raise missing
    root = get_settings().work_dir.resolve()
    folder = root / task_id / "redacted_audio"
    path = Path(item["redacted_audio_path"])
    if path.resolve().parent != folder or path.is_symlink() or path.suffix != ".wav" or not path.is_file():
        raise missing
    return FileResponse(path, media_type="audio/wav", filename="redacted.wav", headers={"Cache-Control": "no-store"})


@app.get("/api/v1/result/{task_id}")
def get_result(task_id: str) -> dict[str, Any]:
    # 结果查询：按任务状态返回 202/500/200 语义化响应。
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
        "modality": "audio",
        "status": task.status.value,
        "status_label": _status_label(task.status),
        "created_at": task.created_at.isoformat(),
        "completed_at": task.completed_at.isoformat() if task.completed_at else None,
        "result": _serialize_result(task.result),
        "result_consistency": _result_consistency(task.result),
        "effective_request": task.effective_request,
        "warnings": task.warnings,
        "error_info": task.error_info,
    }


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    # 本地开发入口，生产场景通常由外部进程管理器拉起。
    uvicorn.run("audio.server:app", host=settings.server_host, port=settings.server_port, reload=False)
