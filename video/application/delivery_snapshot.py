"""Phase 0 delivery/status snapshot helpers for video jobs."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger(__name__)

_ARTIFACT_NAMES = (
    "analysis_frame_plan.json",
    "scene_manifest.jsonl",
    "frame_manifest.jsonl",
    "segment_manifest.jsonl",
    "video_findings.jsonl",
    "clip_windows.jsonl",
    "clip_moderation_audit.jsonl",
    "risk_annotations.jsonl",
    "risk_tracks.json",
    "display_risks.jsonl",
    "review_queue.jsonl",
    "quality_report.json",
    "risk_summary.json",
    "policy_decision.json",
    "action_plan.json",
    "annotation_overlay.json",
    "audit_package.jsonl",
    "compliance_output.json",
    "report.json",
)
_MEDIA_OPERATIONS = ("probe", "frame_decode", "native_audio_extract")
_PICTURE_OPERATIONS = ("health", "submit", "status_poll", "report")


def build_delivery_snapshot(
    output_dir: Path,
    *,
    pipeline_status: Any,
    delivery_status: str,
    current_stage: str,
    branch_status: Mapping[str, Any],
    failure_reasons: list[Mapping[str, Any]] | None = None,
    media_observation: Mapping[str, Any] | None = None,
    picture_observation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a compact delivery/status index without duplicating compliance results."""
    status_value = getattr(pipeline_status, "value", pipeline_status)
    normalized_delivery = delivery_status if delivery_status in {"complete", "partial", "failed"} else "failed"
    return {
        "schema_version": "video.phase0_delivery.v1",
        "pipeline_status": str(status_value or ""),
        "delivery_status": normalized_delivery,
        "current_stage": str(current_stage or ""),
        "branch_status": {
            str(stage): str(status or "not_started")
            for stage, status in branch_status.items()
        },
        "failure_reasons": _safe_failure_reasons(failure_reasons or []),
        "evidence_refs": _evidence_refs(output_dir),
        "media": _safe_media_observation(media_observation),
        "picture": _safe_picture_observation(picture_observation),
    }


def persist_delivery_snapshot(
    output_dir: Path,
    snapshot: Mapping[str, Any],
    *,
    filename: str = "phase0_delivery_snapshot.json",
) -> Path | None:
    """Persist a snapshot atomically; return None on write failure without raising."""
    temporary_path: Path | None = None
    destination = output_dir / filename
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=str(output_dir),
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(dict(snapshot), handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
        return destination
    except Exception as exc:
        logger.warning("Phase 0 delivery snapshot persistence failed: %s", type(exc).__name__)
        return None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                logger.debug("Unable to clean temporary delivery snapshot file")


def _evidence_refs(output_dir: Path) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    for name in _ARTIFACT_NAMES:
        try:
            present = (output_dir / name).exists()
        except OSError:
            present = False
        if present:
            refs.append({"name": name, "present": True})
    return refs


def _safe_failure_reasons(reasons: list[Mapping[str, Any]]) -> list[dict[str, str]]:
    safe: list[dict[str, str]] = []
    for reason in reasons:
        if not isinstance(reason, Mapping):
            continue
        safe.append({
            "code": str(reason.get("code") or "pipeline_failure"),
            "stage": str(reason.get("stage") or "unknown"),
            "error_type": str(reason.get("error_type") or "Exception"),
        })
    return safe


def _safe_media_observation(snapshot: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(snapshot, Mapping):
        return None
    operations = snapshot.get("operations")
    safe_operations: dict[str, Any] = {}
    if isinstance(operations, Mapping):
        for operation in _MEDIA_OPERATIONS:
            item = operations.get(operation)
            if not isinstance(item, Mapping):
                continue
            safe_operations[operation] = _safe_operation(item, include_request_fields=False)
    return {
        "schema": str(snapshot.get("schema") or "video.media_observation"),
        "version": str(snapshot.get("version") or "1.0"),
        "instrumented": bool(snapshot.get("instrumented")),
        "status": str(snapshot.get("status") or "unknown"),
        "source_kind": str(snapshot.get("source_kind") or ""),
        "operations": safe_operations,
    }


def _safe_picture_observation(snapshot: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(snapshot, Mapping):
        return None
    raw_requests = snapshot.get("requests")
    requests: dict[str, Any] = {}
    if isinstance(raw_requests, Mapping):
        for operation in ("total", *_PICTURE_OPERATIONS):
            item = raw_requests.get(operation)
            if isinstance(item, Mapping):
                requests[operation] = _safe_counter(item, ("attempts", "successes", "failures"))
    logical_jobs = snapshot.get("logical_jobs")
    return {
        "schema": str(snapshot.get("schema") or "video.picture_api_observation"),
        "version": str(snapshot.get("version") or "1.0"),
        "instrumented": bool(snapshot.get("instrumented")),
        "status": str(snapshot.get("status") or "unknown"),
        "requests": requests,
        "logical_jobs": _safe_counter(logical_jobs, ("attempted", "completed", "failed")),
    }


def _safe_operation(item: Mapping[str, Any], *, include_request_fields: bool) -> dict[str, Any]:
    fields = ("attempts", "successes", "failures") if include_request_fields else ("attempts", "successes", "failures")
    result: dict[str, Any] = _safe_counter(item, fields)
    result.update({
        "status": str(item.get("status") or "unknown"),
        "skip_reason": str(item.get("skip_reason") or ""),
        "source_kind": str(item.get("source_kind") or ""),
    })
    return result


def _safe_counter(value: Any, fields: tuple[str, ...]) -> dict[str, int]:
    if not isinstance(value, Mapping):
        return {field: 0 for field in fields}
    return {
        field: int(value.get(field) or 0)
        if isinstance(value.get(field), int) and not isinstance(value.get(field), bool)
        else 0
        for field in fields
    }
