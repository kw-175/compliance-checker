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

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import TypeAdapter

from starlette.concurrency import run_in_threadpool
from common.contracts import ComplianceOutput
from common.task_review import ReviewTaskNotFound, completed_task_review
from common.task_runtime import ExecutionContext, ExecutionFailed, TaskRuntime, runtime_store
from common.task_store import IdentityConflict, QueueFull, TaskRecord

from text.api_clients import resolve_provider_config
from text.api_content_safety_service import check_content_safety
from text.api_pipeline import APICompliancePipeline
from text.config.settings import PrivacyFragmentBatchSize, get_settings
from text.jsonl_utils import read_jsonl, write_jsonl
from text.models.schemas import (
    CheckRequest,
    CheckTaskInfo,
    ContentSafetyBatchCheckRequest,
    ContentSafetyBatchCheckResponse,
    TaskStatus,
)
from text.steps.content_safety_review import build_final_decisions, merge_review_results
from text.steps.privacy_review import build_final_decisions as build_privacy_final_decisions, merge_review_results as merge_privacy_review_results

logger = logging.getLogger(__name__)

_OPERATOR_PIPELINE_PROFILE = {
    "CMP_001": "privacy_only",
    "CMP_002": "safety_only",
    "CMP_008": "full",
}
_CONTRACT_VERSION = "compliance-job.v1"
_RESULT_CONTRACT_VERSION = "compliance-result.v1"
_OPERATOR_CATALOG_VERSION = "text-compliance-operators.v1"


def _status_label(status: TaskStatus | str) -> str:
    value = status.value if isinstance(status, TaskStatus) else str(status)
    return {
        TaskStatus.PENDING.value: "等待执行",
        TaskStatus.RUNNING.value: "检测中",
        TaskStatus.COMPLETED.value: "检测完成",
        TaskStatus.FAILED.value: "检测失败",
    }.get(value, "处理中")


def _effective_request(modality: str, task_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    operator_id = str(payload.get("operator_id") or "").strip()
    requested = [operator_id] if operator_id else []
    return {
        "contract_version": str(payload.get("contract_version") or _CONTRACT_VERSION),
        "platform_task_id": str(payload.get("platform_task_id") or ""),
        "idempotency_key": str(payload.get("idempotency_key") or ""),
        "remote_task_id": task_id,
        "modality": modality,
        "root_task_id": str(payload.get("root_task_id") or task_id),
        "parent_task_id": str(payload.get("parent_task_id") or ""),
        "operator_id": operator_id,
        "operator_catalog_version": str(payload.get("operator_catalog_version") or _OPERATOR_CATALOG_VERSION),
        "requested_operator_ids": requested,
        "effective_operator_ids": requested,
        "profile": str(payload.get("profile") or payload.get("profile_id") or "default_cn_enterprise"),
    }


def _error_info(code: str, stage: str, message: str, retryable: bool = False) -> dict[str, Any]:
    return {
        "code": code,
        "stage": stage,
        "message": message,
        "retryable": retryable,
    }


def _task_info(task_id: str) -> CheckTaskInfo:
    task = _load_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    status = task["status"]
    effective = dict(task.get("effective_request") or {})
    return CheckTaskInfo(
        task_id=task["task_id"],
        status=status,
        created_at=task["created_at"],
        completed_at=task["completed_at"],
        result=task["result"],
        error=task["error"],
        contract_version=effective.get("contract_version", _CONTRACT_VERSION),
        platform_task_id=effective.get("platform_task_id", ""),
        idempotency_key=effective.get("idempotency_key", ""),
        modality="text",
        stage=task.get("stage", ""),
        progress=task.get("progress", 0),
        status_label=_status_label(status),
        effective_request=effective,
        warnings=list(task.get("warnings") or []),
        error_info=task.get("error_info"),
    )


def _runtime() -> TaskRuntime:
    runtime = getattr(app.state, "task_runtime", None)
    if runtime is None:
        raise HTTPException(status_code=503, detail="Task runtime is not ready", headers={"Retry-After": "1"})
    return runtime


def _snapshot(record: TaskRecord) -> dict[str, Any]:
    task = dict(record.data)
    task.update(task_id=record.task_id,
        status=TaskStatus("pending" if record.state == "queued" else record.state),
        created_at=datetime.fromtimestamp(record.created_at, timezone.utc),
        completed_at=datetime.fromtimestamp(record.completed_at, timezone.utc) if record.completed_at is not None else None)
    if record.state == "completed" and task.get("compliance_output"):
        task["result"] = task["compliance_output"].get("legacy_decision")
    if record.state == "failed":
        task["error"] = record.error
        task["error_info"] = _error_info(record.error_code, "text_pipeline", record.error,
                                         retryable=record.error_code == "TASK_INTERRUPTED")
    return task


def _load_task(task_id: str) -> dict[str, Any] | None:
    record = _runtime().store.get(task_id)
    return _snapshot(record) if record is not None else None


def _settings_fingerprint(overrides: dict[str, Any]) -> str:
    # Hash, do not copy default credentials into persistent request metadata.
    data = _settings_with_overrides(overrides).model_dump(mode="json")
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _enqueue(task_id: str, paths: list[str], overrides: dict[str, Any], contract: dict[str, Any], *,
             upload_identity: str = "") -> tuple[TaskRecord, bool]:
    # Transport identity is not a model option. Keep lineage in the request
    # fingerprint so a reused key cannot silently attach to a different root.
    options = {key: value for key, value in overrides.items()
               if key not in {"idempotency_key", "platform_task_id", "root_task_id", "parent_task_id"}}
    try:
        settings_hash = _settings_fingerprint(options)
        request = {"package_paths": paths, "config_overrides": options, "settings_fingerprint": settings_hash,
                   "root_task_id": str(contract.get("root_task_id") or ""),
                   "parent_task_id": str(contract.get("parent_task_id") or "")}
        identity = {**request, "package_paths": upload_identity or paths}
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False,
                                                allow_nan=False).encode()).hexdigest()
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid task options: {exc}") from exc
    data = {"result": None, "error": None, "compliance_output": None, "stage": "queued", "progress": 0,
            "effective_request": _effective_request("text", task_id, contract), "warnings": [], "error_info": None}
    try:
        return _runtime().store.submit(task_id, request, data, fingerprint=fingerprint,
            keys={"idempotency": str(contract.get("idempotency_key") or ""),
                  "platform": str(contract.get("platform_task_id") or "")},
            scope=str(overrides.get("tenant_id") or ""),
            root_task_id=str(contract.get("root_task_id") or ""),
            parent_task_id=str(contract.get("parent_task_id") or ""))
    except QueueFull as exc:
        raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "1"}) from exc
    except IdentityConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    runtime = TaskRuntime(runtime_store("text"), _run_api_pipeline)
    app.state.task_runtime = runtime
    runtime.start()
    try:
        yield
    finally:
        await run_in_threadpool(runtime.stop)
        app.state.task_runtime = None


app = FastAPI(
    title="Text API Compliance Checker",
    description="Runs the JSONL-native text compliance workflow through local-model-first compliance operators.",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _settings_with_overrides(config_overrides: dict[str, Any]):
    settings = get_settings()
    if not config_overrides:
        return settings
    valid_overrides = {key: value for key, value in config_overrides.items() if hasattr(settings, key)}
    for key, value in list(valid_overrides.items()):
        if key.endswith("_path") or key in {"work_dir", "upload_dir"}:
            valid_overrides[key] = Path(value)
        elif key in {"local_context_on_demand", "local_compact_adjudication"}:
            valid_overrides[key] = TypeAdapter(bool).validate_python(value)
        elif key == "local_privacy_fragment_batch_size":
            # model_copy does not validate overrides against the environment setting's bounds.
            valid_overrides[key] = TypeAdapter(PrivacyFragmentBatchSize).validate_python(value)
    return settings.model_copy(update=valid_overrides)


def _resolve_pipeline_profile(config_overrides: dict[str, Any]) -> str:
    explicit_profile = str(config_overrides.get("pipeline_profile") or "").strip().lower()
    if explicit_profile:
        return explicit_profile
    operator_id = str(config_overrides.get("operator_id") or "").strip().upper()
    return _OPERATOR_PIPELINE_PROFILE.get(operator_id, "full")


def _run_api_pipeline(context: ExecutionContext) -> dict[str, Any]:
    request = context.record.request
    task = dict(context.data)
    task.update(stage="pipeline", progress=35)
    context.publish(task)
    overrides = request["config_overrides"]
    if _settings_fingerprint(overrides) != request["settings_fingerprint"]:
        raise ExecutionFailed("Effective settings changed while task was queued; resubmit with a new key",
                              "TASK_CONFIGURATION_CHANGED")
    try:
        settings = _settings_with_overrides(overrides)
        pipeline = APICompliancePipeline(settings=settings, run_id=context.record.task_id)
        output = pipeline.execute(request["package_paths"], profile=_resolve_pipeline_profile(overrides))
    except Exception as exc:
        raise ExecutionFailed(str(exc), "TEXT_PIPELINE_FAILED") from exc
    task.update(result=None, compliance_output=output.model_dump(mode="json"),
                artifact_paths=output.metadata.get("artifact_paths", {}), stage="completed", progress=100)
    return task


@app.get("/api/v1/health")
def health_check() -> dict[str, Any]:
    settings = get_settings()
    try:
        provider = resolve_provider_config(settings)
        provider_mode = provider.mode
        provider_model = provider.model
    except Exception:
        provider_mode = "unconfigured"
        provider_model = ""
    counts = _runtime().store.counts()
    return {
        "status": "healthy",
        "service": "text-api-compliance-checker",
        "service_mode": "preferred",
        "api_base_url_configured": bool(settings.api_compliance_base_url),
        "api_model_configured": bool(settings.api_compliance_model),
        "local_base_url_configured": bool(settings.local_compliance_base_url),
        "local_model_configured": bool(settings.local_compliance_model),
        "provider_mode": provider_mode,
        "provider_model": provider_model,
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
    contract = {**overrides, **request.model_dump(exclude={"config_overrides", "package_paths", "input_paths"})}
    contract["operator_id"] = request.operator_id or str(overrides.get("operator_id") or "")
    record, _ = _enqueue(uuid.uuid4().hex, request.package_paths, overrides, contract)
    return _task_info(record.task_id)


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
    upload_dir = Path(settings.upload_dir) / task_id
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
    return _task_info(record.task_id)


@app.post("/api/v2/text/content-safety/check", response_model=ContentSafetyBatchCheckResponse)
def content_safety_check(request: ContentSafetyBatchCheckRequest) -> ContentSafetyBatchCheckResponse:
    settings = get_settings()
    return check_content_safety(request, settings=settings)


@app.get("/api/v1/status/{task_id}", response_model=CheckTaskInfo)
def get_task_status(task_id: str) -> CheckTaskInfo:
    return _task_info(task_id)


@app.get("/api/v1/result/{task_id}")
def get_task_result(task_id: str) -> dict[str, Any]:
    task = _load_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    if task["status"] in {TaskStatus.PENDING, TaskStatus.RUNNING}:
        raise HTTPException(status_code=202, detail=f"Task is {task['status'].value}")
    if task["status"] == TaskStatus.FAILED:
        raise HTTPException(status_code=500, detail=task["error"] or "Task failed")

    compliance_output = ComplianceOutput.model_validate(task["compliance_output"])
    final_decision_path = _artifact_path(task_id, "content_safety_final_decisions", task)
    final_decisions = read_jsonl(final_decision_path) if final_decision_path.exists() else []
    privacy_final_decision_path = _artifact_path(task_id, "privacy_final_decisions", task)
    privacy_final_decisions = read_jsonl(privacy_final_decision_path) if privacy_final_decision_path.exists() else []
    user_document_explanations = [
        {
            "doc_id": item.get("doc_id", ""),
            "explanation": item.get("explanation", "") or item.get("summary", "") or "",
        }
        for item in compliance_output.legacy_decision.get("documents", [])
        if isinstance(item, dict)
    ]
    result_payload = {
        "task_id": task_id,
        "contract_version": _RESULT_CONTRACT_VERSION,
        "platform_task_id": task.get("effective_request", {}).get("platform_task_id", ""),
        "idempotency_key": task.get("effective_request", {}).get("idempotency_key", ""),
        "modality": "text",
        "status": task["status"].value,
        "status_label": _status_label(task["status"]),
        "created_at": task["created_at"].isoformat(),
        "completed_at": task["completed_at"].isoformat() if task["completed_at"] else None,
        "decision": compliance_output.decision.value,
        "trust_level": compliance_output.trust_level.value,
        "annotation_package_uri": compliance_output.annotation_package_uri,
        "audit_package_uri": compliance_output.audit_package_uri,
        "review_suggestions": compliance_output.review_suggestions,
        "explanation_summary": compliance_output.explanation_summary,
        "user_summary": compliance_output.explanation_summary,
        "document_explanations": user_document_explanations,
        "content_safety_final_decisions_uri": str(final_decision_path),
        "content_safety_final_decisions": final_decisions,
        "content_safety_review_task_count": sum(int(item.get("review_task_count", 0) or 0) for item in final_decisions),
        "privacy_final_decisions_uri": str(privacy_final_decision_path),
        "privacy_final_decisions": privacy_final_decisions,
        "privacy_review_task_count": sum(int(item.get("review_task_count", 0) or 0) for item in privacy_final_decisions),
        "legacy_decision": compliance_output.legacy_decision,
        "artifact_records": _inline_artifact_records(task_id, task),
        "effective_request": task.get("effective_request") or {},
        "warnings": task.get("warnings") or [],
        "error_info": task.get("error_info"),
        "metadata": compliance_output.metadata,
    }
    windows = result_payload["artifact_records"].get("content_candidate_windows") or []
    unresolved = sum(int((w.get("metadata") or {}).get("unaligned") or 0) for w in windows)
    if unresolved:
        result_payload["degrade_summary"] = (
            f"{unresolved} 处模型证据未能定位到原文，相关内容已转为逐条核查，请人工复核。"
        )
    result_payload["result_consistency"] = _result_consistency(task_id, result_payload)
    return result_payload


def _artifact_path(task_id: str, name: str, task: dict[str, Any] | None = None) -> Path:
    if task is None:
        task = _load_task(task_id)
    artifact_paths = dict((task or {}).get("artifact_paths") or {})
    if artifact_paths.get(name):
        return Path(str(artifact_paths[name]))
    settings = get_settings()
    default_names = {
        "content_safety_decisions": "02b_content_safety_decisions.jsonl",
        "content_safety_review_tasks": "02d_content_safety_review_tasks.jsonl",
        "content_safety_review_results": "02e_content_safety_review_results.jsonl",
        "content_safety_final_decisions": "02f_content_safety_final_decisions.jsonl",
        "privacy_decisions": "03c_privacy_policy_decisions.jsonl",
        "privacy_review_tasks": "03e_privacy_review_tasks.jsonl",
        "privacy_review_results": "03h_privacy_review_results.jsonl",
        "privacy_final_decisions": "03i_privacy_final_decisions.jsonl",
    }
    return settings.work_dir / task_id / default_names[name]


def _inline_artifact_records(task_id: str, task: dict[str, Any] | None = None) -> dict[str, Any]:
    if task is None:
        task = _load_task(task_id) or {}
    artifact_paths = dict(task.get("artifact_paths") or {})
    records: dict[str, Any] = {}
    for name, raw_path in artifact_paths.items():
        path = Path(str(raw_path))
        if not path.exists() or not path.is_file():
            continue
        if path.suffix.lower() == ".jsonl":
            records[name] = read_jsonl(path)
        elif path.suffix.lower() == ".json":
            try:
                records[name] = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                logger.warning("Unable to inline JSON artifact: %s", path)
    return records


def _result_consistency(task_id: str, result_payload: dict[str, Any]) -> dict[str, Any]:
    artifact_records = result_payload.get("artifact_records")
    if not isinstance(artifact_records, dict):
        artifact_records = _inline_artifact_records(task_id)
    evidence_count = 0
    for key in ("privacy", "content_safety", "annotation"):
        value = artifact_records.get(key)
        if isinstance(value, list):
            evidence_count += len(value)
    review_task_count = 0
    for key in ("privacy_review_tasks", "content_safety_review_tasks"):
        value = artifact_records.get(key)
        if isinstance(value, list):
            review_task_count += len(value)
    return {
        "modality": "text",
        "evidence_artifact_keys": sorted(artifact_records.keys()),
        "evidence_record_count": evidence_count,
        "review_required": review_task_count > 0,
        "review_task_count": review_task_count,
        "decision": result_payload.get("decision", ""),
        "trust_level": result_payload.get("trust_level", ""),
    }


@app.get("/api/v1/review/tasks/{task_id}")
def get_content_safety_review_tasks(task_id: str) -> dict[str, Any]:
    task = _load_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    if task["status"] in {TaskStatus.PENDING, TaskStatus.RUNNING}:
        raise HTTPException(status_code=202, detail=f"Task is {task['status'].value}")
    review_path = _artifact_path(task_id, "content_safety_review_tasks", task)
    if not review_path.exists():
        raise HTTPException(status_code=404, detail=f"Review tasks for {task_id} not found")
    tasks = read_jsonl(review_path)
    return {
        "task_id": task_id,
        "review_task_count": len(tasks),
        "tasks": tasks,
        "artifact_path": str(review_path),
    }


@app.post("/api/v1/review/tasks/{task_id}/decisions")
def submit_content_safety_review_decisions(task_id: str, submissions: list[dict[str, Any]]) -> dict[str, Any]:
    return _submit_review_decisions(task_id, submissions, kind="content_safety")


@app.get("/api/v1/privacy/review/tasks/{task_id}")
def get_privacy_review_tasks(task_id: str) -> dict[str, Any]:
    task = _load_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    if task["status"] in {TaskStatus.PENDING, TaskStatus.RUNNING}:
        raise HTTPException(status_code=202, detail=f"Task is {task['status'].value}")
    review_path = _artifact_path(task_id, "privacy_review_tasks", task)
    if not review_path.exists():
        raise HTTPException(status_code=404, detail=f"Privacy review tasks for {task_id} not found")
    tasks = read_jsonl(review_path)
    return {
        "task_id": task_id,
        "review_task_count": len(tasks),
        "tasks": tasks,
        "artifact_path": str(review_path),
    }


@app.post("/api/v1/privacy/review/tasks/{task_id}/decisions")
def submit_privacy_review_decisions(task_id: str, submissions: list[dict[str, Any]]) -> dict[str, Any]:
    return _submit_review_decisions(task_id, submissions, kind="privacy")


def _submit_review_decisions(task_id: str, submissions: list[dict[str, Any]], *, kind: str) -> dict[str, Any]:
    store = _runtime().store
    try:
        # Content and privacy review share one task lock; neither can lose the
        # other's reference update. Old files stay immutable for concurrent GETs.
        with completed_task_review(store, task_id) as record:
            task = record.data
            review_path = _artifact_path(task_id, f"{kind}_review_tasks", task)
            result_path = _artifact_path(task_id, f"{kind}_review_results", task)
            initial_path = _artifact_path(task_id, f"{kind}_decisions", task)
            if not review_path.is_file():
                raise HTTPException(status_code=404, detail=f"Review tasks for {task_id} not found")
            tasks = read_jsonl(review_path)
            previous = read_jsonl(result_path) if result_path.exists() else []
            initial = read_jsonl(initial_path) if initial_path.exists() else []
            merge = merge_privacy_review_results if kind == "privacy" else merge_review_results
            finalize = build_privacy_final_decisions if kind == "privacy" else build_final_decisions
            results = previous + merge(tasks, submissions)
            final_decisions = finalize(initial, tasks, results)
            revision_dir = review_path.parent / "reviews" / uuid.uuid4().hex
            result_path = revision_dir / f"{kind}_review_results.jsonl"
            final_path = revision_dir / f"{kind}_final_decisions.jsonl"
            write_jsonl(results, result_path)
            write_jsonl(final_decisions, final_path)
            updates = {f"{kind}_review_results": str(result_path), f"{kind}_final_decisions": str(final_path)}
            data = {**task, "artifact_paths": {**(task.get("artifact_paths") or {}), **updates}}
            # Persist both reference views in one CAS. Original model decisions
            # and exports are not silently recomputed by the review endpoint.
            output = dict(task.get("compliance_output") or {})
            metadata = dict(output.get("metadata") or {})
            metadata["artifact_paths"] = {**(metadata.get("artifact_paths") or {}), **updates}
            data["compliance_output"] = {**output, "metadata": metadata}
            store.amend_completed(task_id, task, data)
            return {"task_id": task_id, "review_result_count": len(results),
                "artifact_path": str(result_path), "final_decision_artifact_path": str(final_path),
                "results": results, "final_decisions": final_decisions}
    except ReviewTaskNotFound as exc:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found") from exc
    except IdentityConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/v1/tasks")
def list_tasks(limit: int = Query(50, ge=1, le=500)) -> list[dict[str, Any]]:
    return [
        {"task_id": row["task_id"],
         "status": "pending" if row["state"] == "queued" else row["state"],
         "created_at": datetime.fromtimestamp(row["created_at"], timezone.utc).isoformat(),
         "completed_at": datetime.fromtimestamp(row["completed_at"], timezone.utc).isoformat() if row["completed_at"] is not None else None}
        for row in _runtime().store.summaries(limit)
    ]


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run("text.api_server:app", host=settings.server_host, port=settings.api_server_port, reload=False)
