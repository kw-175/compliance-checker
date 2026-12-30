"""Quality and review artifacts for video compliance jobs."""

from __future__ import annotations

from collections import Counter
from typing import Any

from picture.domain.models import PictureJob
from video.application.operator_selection import ResolvedOperatorSelection
from video.application.services import SequenceBundle
from video.domain.models import VideoActionPlan, VideoFinding, VideoGovernancePolicyResult, VideoRiskAnnotation


def face_localization_reviews(
    findings: list[VideoFinding], selection: ResolvedOperatorSelection,
) -> list[dict[str, Any]]:
    """Retain time evidence even when there is no box suitable for tracking."""
    if "face" not in selection.visual_sensitive_object_types:
        return []
    reviews = []
    for item in findings:
        face = item.picture_finding
        if (face is None or face.category != "face" or face.region is not None
                or item.reason_code != "VISION_UNLOCALIZED_FACE"):
            continue
        start, end = item.span.start_ms / 1000, item.span.end_ms / 1000
        when = f"{start:g} 至 {end:g} 秒" if end > start else f"{start:g} 秒附近"
        reviews.append({
            "review_id": f"review_{item.finding_id}",
            "priority": "high",
            "review_type": "unlocalized_face",
            "reason": f"画面中疑似有人脸，未能定位，请人工复核 {when}。",
            "reason_codes": [item.reason_code],
            "span": item.span.model_dump(mode="json"),
            "operator_id": "VVIS_VPI_001",
            "redaction_ready": False,
        })
    return reviews


def build_review_queue(
    risks: list[VideoRiskAnnotation],
    policy: VideoGovernancePolicyResult,
    action_plan: VideoActionPlan,
) -> list[dict[str, Any]]:
    """Build a compact human-review queue from risk and policy outputs."""
    queue: list[dict[str, Any]] = []
    if policy.requires_review:
        queue.append({
            "review_id": "policy_review",
            "priority": "high",
            "review_type": "policy_decision",
            "reason": "策略要求人工复核",
            "reason_codes": policy.reason_codes,
            "span": {"start_ms": 0, "end_ms": 0},
        })
    queue.extend(policy.metadata.get("localization_reviews", []))
    for risk in risks:
        tracking = risk.metadata.get("tracking") if isinstance(risk.metadata.get("tracking"), dict) else {}
        priority = _priority(risk, tracking)
        if priority == "none":
            continue
        queue.append({
            "review_id": f"review_{risk.risk_id}",
            "priority": priority,
            "review_type": "risk_annotation",
            "risk_id": risk.risk_id,
            "track_id": risk.track_id,
            "category": risk.category,
            "operator_id": risk.operator_id,
            "source_modality": risk.source_modality,
            "severity": risk.severity,
            "confidence": risk.confidence,
            "span": (risk.display_span or risk.span).model_dump(mode="json"),
            "representative_frame_uri": risk.metadata.get("representative_frame_uri", ""),
            "reason_codes": risk.reason_codes,
            "review_reasons": _review_reasons(risk, tracking),
            "redaction_scope": tracking.get("redaction_scope", ""),
            "redaction_ready": bool(tracking.get("redaction_ready", False)),
            "quality_flags": tracking.get("quality_flags", []) if isinstance(tracking.get("quality_flags"), list) else [],
        })
    for operation in action_plan.operations:
        if not operation.regions and operation.modality not in {"audio"}:
            queue.append({
                "review_id": f"operation_region_{operation.operation_id}",
                "priority": "medium",
                "review_type": "redaction_region_missing",
                "risk_id": operation.risk_id,
                "track_id": operation.track_id,
                "operation": operation.operation,
                "span": {"start_ms": operation.start_ms, "end_ms": operation.end_ms},
                "review_reasons": ["脱敏操作缺少空间区域，需要人工确认或补框"],
            })
    return queue


def build_quality_report(
    sequence: SequenceBundle,
    frame_jobs: list[PictureJob],
    risks: list[VideoRiskAnnotation],
    scene_windows: list[dict[str, Any]],
    clip_windows: list[dict[str, Any]],
    clip_audits: list[dict[str, Any]],
    clip_moderation_enabled: bool = True,
    analysis_plan: dict[str, Any] | None = None,
    picture_api_observation: dict[str, Any] | None = None,
    media_observation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize runtime coverage, cache behavior, and residual risk."""
    cached_frames = [frame for frame in sequence.frames if frame.metadata.get("cached_from_frame_id")]
    by_category = Counter(risk.category for risk in risks)
    by_modality = Counter(risk.source_modality for risk in risks)
    failed_clip_windows = [item for item in clip_audits if item.get("status") == "failed"]
    frame_findings = sum(len(job.findings) for job in frame_jobs)
    analyzed_frame_ids = {
        str(job.source.uri)
        for job in frame_jobs
        if job.source and job.source.uri
    }
    analysis_plan = dict(analysis_plan or {})
    picture_api_call_count = sum(1 for frame in sequence.frames if frame.metadata.get("picture_api_submitted"))
    planned_analysis_count = sum(1 for frame in sequence.frames if frame.metadata.get("analysis_selected"))
    phase0_baseline = _build_phase0_baseline(
        sequence,
        clip_windows,
        clip_audits,
        clip_moderation_enabled,
        picture_api_observation,
        media_observation,
    )
    return {
        "source_kind": sequence.source_kind,
        "duration_ms": sequence.total_duration_ms,
        "input_frame_count": sequence.total_input_frames,
        "sampled_frame_count": len(sequence.frames),
        "picture_result_count": len(frame_jobs),
        "heavy_analysis": {
            **analysis_plan,
            "planned_analysis_frame_count": planned_analysis_count,
            "picture_api_call_count": picture_api_call_count,
            "effective_call_reduction_ratio": round(
                1.0 - picture_api_call_count / max(1, len(sequence.frames)),
                4,
            ),
            "effective_acceleration_factor": round(
                len(sequence.frames) / max(1, picture_api_call_count),
                2,
            ),
        },
        "frame_cache": {
            "cached_frame_count": len(cached_frames),
            "cache_ratio": round(len(cached_frames) / max(1, len(sequence.frames)), 4),
            "cache_reasons": dict(Counter(str(frame.metadata.get("cache_reason") or "none") for frame in cached_frames)),
        },
        "scene_count": len(scene_windows),
        "clip_window_count": len(clip_windows),
        "clip_moderation": {
            "enabled": clip_moderation_enabled,
            "completed_windows": sum(1 for item in clip_audits if item.get("status") == "completed"),
            "reused_windows": sum("reused_from_window_id" in item for item in clip_audits),
            "submitted_windows": sum("reused_from_window_id" not in item for item in clip_audits),
            "localization_attempts": sum(len(item.get("localization_attempts") or []) for item in clip_audits),
            "failed_windows": len(failed_clip_windows),
            "failed_window_ids": [str(item.get("window_id") or "") for item in failed_clip_windows],
        },
        "risk_count": len(risks),
        "risk_by_category": dict(by_category),
        "risk_by_modality": dict(by_modality),
        "frame_finding_count": frame_findings,
        "spatial_track_count": sum(1 for risk in risks if risk.metadata.get("tracking", {}).get("has_spatial_track")),
        "needs_full_frame_review_count": sum(1 for risk in risks if risk.metadata.get("tracking", {}).get("requires_full_frame_review")),
        "redaction_ready_count": sum(1 for risk in risks if risk.metadata.get("tracking", {}).get("redaction_ready")),
        "manual_redaction_review_count": sum(1 for risk in risks if _manual_redaction_review_needed(risk)),
        "redaction_scope_count": dict(Counter(str(risk.metadata.get("tracking", {}).get("redaction_scope") or "unknown") for risk in risks)),
        "analyzed_frame_uri_count": len(analyzed_frame_ids),
        "phase0_baseline": phase0_baseline,
        "quality_flags": _quality_flags(
            sequence,
            risks,
            failed_clip_windows,
            clip_moderation_enabled,
            clip_windows,
            analysis_plan,
        ),
    }


def _build_phase0_baseline(
    sequence: SequenceBundle,
    clip_windows: list[dict[str, Any]],
    clip_audits: list[dict[str, Any]],
    clip_moderation_enabled: bool,
    picture_api_observation: dict[str, Any] | None = None,
    media_observation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an observation-only accounting namespace without changing pipeline behavior."""
    frames = list(sequence.frames)
    sampled_count = len(frames)
    analysis_selected_count = sum(
        1 for frame in frames if bool(getattr(frame, "metadata", {}).get("analysis_selected"))
    )
    picture_submitted_count = sum(
        1 for frame in frames if bool(getattr(frame, "metadata", {}).get("picture_api_submitted"))
    )
    return {
        "schema": "video.phase0_baseline",
        "schema_version": "video.phase0_baseline.v1",
        "version": "1.0",
        "mode": "observe_only",
        "frame_accounting": _frame_accounting(
            frames,
            sampled_count,
            analysis_selected_count,
            picture_submitted_count,
        ),
        "manifest_guard": _manifest_guard(frames),
        "timeline_capability": _timeline_capability(frames),
        "call_ledger": _call_ledger(
            picture_submitted_count,
            clip_windows,
            clip_audits,
            clip_moderation_enabled,
            picture_api_observation,
            sequence.source_kind,
            media_observation,
        ),
    }


def _measurement(
    measurement: Any,
    status: str,
    semantics: str,
    *,
    reason: str | None = None,
    **details: Any,
) -> dict[str, Any]:
    """Return the stable shape used by all Phase 0 measurements."""
    record: dict[str, Any] = {
        "measurement": measurement,
        "status": status,
        "semantics": semantics,
    }
    if reason:
        record["reason"] = reason
    record.update(details)
    return record


def _unknown_measurement(semantics: str, reason: str) -> dict[str, Any]:
    return _measurement(None, "unknown", semantics, reason=reason)


def _frame_accounting(
    frames: list[Any],
    sampled_count: int,
    analysis_selected_count: int,
    picture_submitted_count: int,
) -> dict[str, Any]:
    """Count sampled and marked frames, and report only auditable invariants."""
    analysis_marker_present = any(
        "analysis_selected" in getattr(frame, "metadata", {}) for frame in frames
    )
    submitted_marker_present = any(
        "picture_api_submitted" in getattr(frame, "metadata", {}) for frame in frames
    )

    invariants: dict[str, dict[str, Any]] = {}
    anomalies: list[dict[str, Any]] = []

    analysis_le_sampled = analysis_selected_count <= sampled_count
    invariants["analysis_selected_le_sampled"] = _measurement(
        analysis_le_sampled,
        "pass" if analysis_le_sampled else "anomaly",
        "F_a must not exceed F.",
        expression="F_a <= F",
        observed={"F_a": analysis_selected_count, "F": sampled_count},
    )
    if not analysis_le_sampled:
        anomalies.append({
            "code": "analysis_selected_exceeds_sampled",
            "status": "anomaly",
            "detail": "F_a is greater than F.",
            "observed": {"F_a": analysis_selected_count, "F": sampled_count},
        })

    submitted_le_sampled = picture_submitted_count <= sampled_count
    invariants["picture_submitted_le_sampled"] = _measurement(
        submitted_le_sampled,
        "pass" if submitted_le_sampled else "anomaly",
        "F_p must not exceed F; it counts markers attached to sampled frames.",
        expression="F_p <= F",
        observed={"F_p": picture_submitted_count, "F": sampled_count},
    )
    if not submitted_le_sampled:
        anomalies.append({
            "code": "picture_submitted_exceeds_sampled",
            "status": "anomaly",
            "detail": "F_p is greater than F.",
            "observed": {"F_p": picture_submitted_count, "F": sampled_count},
        })

    submitted_le_analysis = picture_submitted_count <= analysis_selected_count
    if submitted_le_analysis:
        submitted_analysis_status = "pass"
    elif not analysis_marker_present:
        # Direct callers and older jobs may not carry the adaptive marker at all.
        # Do not call that compatible absence an invariant violation.
        submitted_analysis_status = "unknown"
    else:
        submitted_analysis_status = "anomaly"
        anomalies.append({
            "code": "picture_submitted_exceeds_analysis_selected",
            "status": "anomaly",
            "detail": "F_p is greater than F_a while analysis markers are present.",
            "observed": {"F_p": picture_submitted_count, "F_a": analysis_selected_count},
        })
    invariants["picture_submitted_le_analysis_selected"] = _measurement(
        submitted_le_analysis,
        submitted_analysis_status,
        "F_p should be bounded by F_a when adaptive analysis markers are available; omitted markers are not inferred as failed submissions.",
        expression="F_p <= F_a",
        observed={"F_p": picture_submitted_count, "F_a": analysis_selected_count},
        marker_presence={
            "analysis_selected": analysis_marker_present,
            "picture_api_submitted": submitted_marker_present,
        },
    )

    return {
        "F": _measurement(
            sampled_count,
            "observed",
            "Number of FrameReference entries in sequence.frames available to the video orchestrator (sampled candidate frames).",
        ),
        "F_a": _measurement(
            analysis_selected_count,
            "observed",
            "Number of sampled frames with the orchestrator's analysis_selected marker; this is the heavyweight analysis plan count.",
        ),
        "F_p": _measurement(
            picture_submitted_count,
            "observed",
            "Number of sampled frames with picture_api_submitted. This is only a video-orchestrator submission marker/attempt, not proof of a real HTTP request or model invocation.",
        ),
        "invariants": invariants,
        "anomalies": anomalies,
    }


def _manifest_guard(frames: list[Any]) -> dict[str, Any]:
    frame_ids = [str(getattr(frame, "frame_id", "") or "") for frame in frames]
    frame_indexes = [getattr(frame, "frame_index", None) for frame in frames]
    pts_values = [getattr(frame, "pts_ms", None) for frame in frames]
    duplicate_ids = [
        frame_id
        for frame_id, count in Counter(frame_ids).items()
        if count > 1
    ]
    missing_image_uri_count = sum(
        1
        for frame in frames
        if not str(getattr(frame, "image_uri", "") or "").strip()
    )
    frame_index_non_decreasing = _is_non_decreasing(frame_indexes)
    pts_non_decreasing = _is_non_decreasing(pts_values)
    ids_unique = not duplicate_ids

    anomalies: list[dict[str, Any]] = []
    if duplicate_ids:
        anomalies.append({
            "code": "duplicate_frame_id",
            "status": "anomaly",
            "detail": "FrameReference.frame_id is repeated in sequence.frames.",
            "duplicate_ids": duplicate_ids,
        })
    if frame_index_non_decreasing is False:
        anomalies.append({
            "code": "frame_index_not_non_decreasing",
            "status": "anomaly",
            "detail": "FrameReference.frame_index decreases in sequence order.",
        })
    if pts_non_decreasing is False:
        anomalies.append({
            "code": "pts_ms_not_non_decreasing",
            "status": "anomaly",
            "detail": "FrameReference.pts_ms decreases in sequence order.",
        })
    if missing_image_uri_count:
        anomalies.append({
            "code": "missing_image_uri",
            "status": "anomaly",
            "detail": "One or more sampled frames have no image_uri.",
            "count": missing_image_uri_count,
        })

    return {
        "frame_id_unique": _measurement(
            ids_unique,
            _guard_status(ids_unique, bool(frames)),
            "Whether all frame_id values are unique; this report does not rewrite IDs or the frame manifest.",
        ),
        "frame_index_non_decreasing": _measurement(
            frame_index_non_decreasing,
            _guard_status(frame_index_non_decreasing, bool(frames)),
            "Whether frame_index is non-decreasing in the existing sequence order.",
        ),
        "pts_ms_non_decreasing": _measurement(
            pts_non_decreasing,
            _guard_status(pts_non_decreasing, bool(frames)),
            "Whether legacy pts_ms is non-decreasing in the existing sequence order.",
        ),
        "missing_image_uri_count": _measurement(
            missing_image_uri_count,
            "anomaly" if missing_image_uri_count else "pass",
            "Count of sampled FrameReference entries whose image_uri is empty.",
        ),
        "duplicate_frame_ids": _measurement(
            duplicate_ids,
            "anomaly" if duplicate_ids else "pass",
            "Frame IDs occurring more than once, preserving first-seen order.",
        ),
        "anomalies": anomalies,
    }


def _is_non_decreasing(values: list[Any]) -> bool | None:
    if not values:
        return None
    try:
        return all(left <= right for left, right in zip(values, values[1:]))
    except TypeError:
        return False


def _guard_status(value: bool | None, has_frames: bool) -> str:
    if value is None or not has_frames:
        return "unknown"
    return "pass" if value else "anomaly"


def _timeline_capability(frames: list[Any]) -> dict[str, Any]:
    has_legacy_pts = bool(frames) and all(getattr(frame, "pts_ms", None) is not None for frame in frames)
    time_base = _unknown_measurement("Decoder time base unavailable.", "No complete FFmpeg timing series.")
    if has_legacy_pts and all(frame.metadata.get("timing_source") == "ffmpeg_pts" for frame in frames):
        actual_pts = _measurement(
            {"field": "FrameReference.pts_ms", "sample_count": len(frames)}, "observed",
            "Decoder timestamps relative to the first sampled frame, rounded to milliseconds.",
        )
        precision = _measurement("decoder_pts_ms", "observed", "FFmpeg presentation timestamps at sample positions.")
        time_base = _measurement(frames[0].metadata["time_base"], "observed", "Filter input time base in seconds.")
    elif has_legacy_pts:
        actual_pts = _measurement(
            {"field": "FrameReference.pts_ms", "sample_count": len(frames)},
            "approximate",
            "Legacy pts_ms values are observable, but the current video layer does not expose decoder-native PTS provenance or a reliable time base.",
            reason="SequenceBundle/FrameReference carries pts_ms only; requested_time_ms and native PTS/time_base are not retained.",
        )
        precision = _measurement(
            "approximate",
            "approximate",
            "Timeline precision for legacy pts_ms is approximate, not exact.",
            reason="No native PTS/time_base field is available in the current video layer.",
        )
    else:
        actual_pts = _unknown_measurement(
            "Actual PTS is not observable because one or more frames lack pts_ms.",
            "FrameReference.pts_ms is missing for at least one sampled frame.",
        )
        precision = _unknown_measurement(
            "Timeline precision cannot be established.",
            "No complete pts_ms series or native time-base field is available.",
        )

    return {
        "legacy_pts_observable": _measurement(
            has_legacy_pts,
            "observed" if has_legacy_pts else "unknown",
            "Whether the legacy FrameReference.pts_ms field can be read for every sampled frame.",
            reason=None if has_legacy_pts else "No complete pts_ms series is available.",
        ),
        "requested_time_ms": _unknown_measurement(
            "Requested decode/sample time is not represented by the current frame contract.",
            "FrameReference has no requested_time_ms field and build_quality_report receives no request-time ledger.",
        ),
        "actual_pts_ms": actual_pts,
        "time_base": time_base,
        "precision": precision,
    }


def _picture_observation_ledger(
    snapshot: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    unknown_reason = "No attached Picture API observation snapshot was supplied."
    if isinstance(snapshot, dict) and snapshot.get("instrumented") is not True:
        unknown_reason = str(snapshot.get("reason") or "Picture API observer was not instrumented.")

    observation = _unknown_measurement(
        "Whether a Picture API observer was attached to the client.",
        unknown_reason,
    )
    real_http_requests = _unknown_measurement(
        "Picture provider HTTP attempts/successes/failures are not observable without an attached observer.",
        unknown_reason,
    )
    logical_jobs = _unknown_measurement(
        "Picture logical job attempts/completions/failures are not observable without an attached observer.",
        unknown_reason,
    )
    if not isinstance(snapshot, dict) or snapshot.get("instrumented") is not True:
        return {
            "observation": observation,
            "real_http_requests": real_http_requests,
            "logical_jobs": logical_jobs,
        }

    requests = snapshot.get("requests")
    operations = ("total", "health", "submit", "status_poll", "report")
    parsed_requests = {
        operation: _counter_record(requests.get(operation) if isinstance(requests, dict) else None)
        for operation in operations
    }
    parsed_jobs = _counter_record(snapshot.get("logical_jobs"), fields=("attempted", "completed", "failed"))
    if any(parsed_requests[operation] is None for operation in operations) or parsed_jobs is None:
        malformed_reason = "Attached Picture API observer snapshot did not contain complete counters."
        return {
            "observation": _unknown_measurement(
                "Whether a Picture API observer was attached to the client.",
                malformed_reason,
            ),
            "real_http_requests": _unknown_measurement(
                "Picture provider HTTP attempts/successes/failures are not observable from an incomplete snapshot.",
                malformed_reason,
            ),
            "logical_jobs": _unknown_measurement(
                "Picture logical job attempts/completions/failures are not observable from an incomplete snapshot.",
                malformed_reason,
            ),
        }

    return {
        "observation": _measurement(
            True,
            "observed",
            "Picture API observer was attached to the production client and supplied a counter snapshot.",
        ),
        "real_http_requests": _measurement(
            parsed_requests,
            "observed",
            "Outbound Picture API request counters; total and each operation are counted at _request boundaries, not inferred from model results.",
        ),
        "logical_jobs": _measurement(
            parsed_jobs,
            "observed",
            "Picture logical job counters: one attempt per run_frame, completed only after report conversion, and failed on any run_frame exception.",
        ),
    }


def _counter_record(
    value: Any,
    *,
    fields: tuple[str, ...] = ("attempts", "successes", "failures"),
) -> dict[str, int] | None:
    if not isinstance(value, dict):
        return None
    parsed: dict[str, int] = {}
    for field in fields:
        raw = value.get(field)
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            return None
        parsed[field] = raw
    return parsed


def _media_observation_ledger(
    snapshot: dict[str, Any] | None,
    source_kind: str,
) -> dict[str, Any]:
    operations = ("probe", "frame_decode", "native_audio_extract")
    if source_kind in {"frame_directory", "animated_image"}:
        return {
            "source_kind": source_kind,
            **{
                operation: _measurement(
                    None,
                    "not_applicable",
                    f"{operation} is not an FFmpeg media operation for this source kind.",
                    skip_reason="source_kind_not_video_container",
                    source_kind=source_kind,
                )
                for operation in operations
            },
        }

    if not isinstance(snapshot, dict) or snapshot.get("instrumented") is not True:
        reason = "No attached media observation snapshot was supplied."
        if isinstance(snapshot, dict):
            reason = str(snapshot.get("reason") or "Media observer was not instrumented.")
        return {
            "source_kind": source_kind,
            **{
                operation: _unknown_measurement(
                    f"{operation} attempts/successes/failures are not observable without an attached media observer.",
                    reason,
                )
                for operation in operations
            },
        }

    raw_operations = snapshot.get("operations")
    if not isinstance(raw_operations, dict):
        reason = "Attached media observer snapshot did not contain operation counters."
        return {
            "source_kind": source_kind,
            **{
                operation: _unknown_measurement(
                    f"{operation} counters are not observable from an incomplete media snapshot.",
                    reason,
                )
                for operation in operations
            },
        }

    ledger: dict[str, Any] = {"source_kind": source_kind}
    for operation in operations:
        item = raw_operations.get(operation)
        counters = _counter_record(item)
        if not isinstance(item, dict) or counters is None:
            ledger[operation] = _unknown_measurement(
                f"{operation} counters are not observable from an incomplete media snapshot.",
                "Attached media observer snapshot did not contain complete operation counters.",
            )
            continue
        status = str(item.get("status") or "unknown")
        ledger[operation] = _measurement(
            counters,
            status,
            f"Observed {operation} media operation counter at the existing FFmpeg boundary.",
            skip_reason=str(item.get("skip_reason") or ""),
            failure_reason=str(item.get("failure_reason") or ""),
            source_kind=str(item.get("source_kind") or source_kind),
        )
    return ledger


def _call_ledger(
    picture_submitted_count: int,
    clip_windows: list[dict[str, Any]],
    clip_audits: list[dict[str, Any]],
    clip_moderation_enabled: bool,
    picture_api_observation: dict[str, Any] | None = None,
    source_kind: str = "",
    media_observation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    completed_windows = sum(1 for item in clip_audits if item.get("status") == "completed")
    failed_windows = sum(1 for item in clip_audits if item.get("status") == "failed")
    picture_observation = _picture_observation_ledger(picture_api_observation)
    media_observation_ledger = _media_observation_ledger(media_observation, source_kind)
    return {
        "picture": {
            "submission_markers": _measurement(
                picture_submitted_count,
                "observed",
                "Video-orchestrator picture submission markers/attempts; not a real HTTP or model-invocation count.",
            ),
            "observation": picture_observation["observation"],
            "real_http_requests": picture_observation["real_http_requests"],
            "logical_jobs": picture_observation["logical_jobs"],
            "model_invocations": _unknown_measurement(
                "Picture model invocations are not directly observable here.",
                "HTTP request telemetry cannot establish model invocation count, and no model telemetry is provided.",
            ),
        },
        "media": media_observation_ledger,
        "ocr": {
            "layout_requests": _unknown_measurement(
                "OCR layout requests are not instrumented in the video quality report.",
                "PictureJob fields do not provide a reliable layout-request ledger.",
            ),
            "spotting_requests": _unknown_measurement(
                "OCR spotting requests are not instrumented in the video quality report.",
                "PictureJob fields do not provide a reliable spotting-request ledger.",
            ),
        },
        "text": {
            "package_count": _unknown_measurement(
                "Text package count is not observable in the current video quality-report inputs.",
                "No text-package ledger is passed to build_quality_report.",
            ),
            "logical_units": _unknown_measurement(
                "Text logical-unit count is not observable in the current video quality-report inputs.",
                "No text-unit ledger is passed to build_quality_report.",
            ),
            "http_requests": _unknown_measurement(
                "Text HTTP requests are not instrumented in the current video quality report.",
                "No text-provider request counter or trace is available.",
            ),
            "model_invocations": _unknown_measurement(
                "Text model invocations are not instrumented in the current video quality report.",
                "No text-provider model invocation telemetry is available.",
            ),
        },
        "asr": {
            "model_invocations": _unknown_measurement(
                "ASR model invocations are not observable in the current video quality-report inputs.",
                "Audio sidecar results and paths are not passed as an invocation ledger.",
            ),
            "retries": _unknown_measurement(
                "ASR retry count is not observable in the current video quality-report inputs.",
                "Audio sidecar retry telemetry is not passed to build_quality_report.",
            ),
        },
        "clip": {
            "enabled": _measurement(
                bool(clip_moderation_enabled),
                "observed",
                "Whether clip moderation was enabled for this orchestration attempt.",
            ),
            "windows": _measurement(
                len(clip_windows),
                "observed",
                "Number of clip windows supplied to the clip moderation stage.",
            ),
            "completed": _measurement(
                completed_windows,
                "observed",
                "Number of clip audits with status=completed.",
            ),
            "failed": _measurement(
                failed_windows,
                "observed",
                "Number of clip audits with status=failed.",
            ),
        },
        "sam": {
            "model_invocations": _unknown_measurement(
                "SAM/video-tracking model invocations are not observable in the current video quality-report inputs.",
                "Tracking execution telemetry is not passed to build_quality_report.",
            ),
        },
        "render": {
            "hit_frames": _unknown_measurement(
                "Rendered hit-frame count is not observable at quality-report construction time.",
                "Rendering occurs after build_quality_report and no render-hit ledger is an input.",
            ),
        },
    }


def _priority(risk: VideoRiskAnnotation, tracking: dict[str, Any]) -> str:
    if risk.severity in {"critical", "high"}:
        return "high"
    if risk.confidence < 0.65:
        return "medium"
    if tracking.get("requires_full_frame_review"):
        return "medium"
    if risk.source_modality == "video_clip":
        return "medium"
    return "none"


def _review_reasons(risk: VideoRiskAnnotation, tracking: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if risk.severity in {"critical", "high"}:
        reasons.append("高风险或严重风险")
    if risk.confidence < 0.65:
        reasons.append("模型置信度较低")
    if tracking.get("requires_full_frame_review"):
        reasons.append("缺少空间定位，需要人工确认")
    if risk.category.startswith("privacy.") and not tracking.get("redaction_ready", False) and risk.source_modality != "audio":
        reasons.append("隐私风险缺少可自动脱敏的空间轨道，需要人工框选或复核")
    for flag in tracking.get("quality_flags", []) if isinstance(tracking.get("quality_flags"), list) else []:
        reasons.append(_quality_flag_zh(str(flag)))
    if risk.source_modality == "video_clip":
        reasons.append("短片段行为审核命中，需要人工复核动作语义")
    return reasons or ["需要抽样复核"]


def _quality_flags(
    sequence: SequenceBundle,
    risks: list[VideoRiskAnnotation],
    failed_clip_windows: list[dict[str, Any]],
    clip_moderation_enabled: bool,
    clip_windows: list[dict[str, Any]],
    analysis_plan: dict[str, Any] | None = None,
) -> list[str]:
    flags: list[str] = []
    if sequence.total_duration_ms and len(sequence.frames) < max(2, sequence.total_duration_ms // 5000):
        flags.append("采样帧较少，短暂风险漏检概率较高")
    if failed_clip_windows:
        flags.append("部分短片段多模态审核失败")
    if clip_windows and not clip_moderation_enabled:
        flags.append("短片段行为审核已关闭，时序动作风险可能漏检")
    analysis_plan = analysis_plan or {}
    configured_gap = int(analysis_plan.get("configured_max_gap_ms", 0) or 0)
    observed_gap = int(analysis_plan.get("max_observed_analysis_gap_ms", 0) or 0)
    if configured_gap > 0 and observed_gap > configured_gap:
        flags.append("重模型分析帧实际间隔超过配置上限，需要检查源视频采样率")
    if any(risk.source_modality == "video_clip" and not risk.regions for risk in risks):
        flags.append("存在片段级风险但缺少空间框，需要结合关键帧复核")
    if any(_manual_redaction_review_needed(risk) for risk in risks):
        flags.append("存在隐私风险缺少可自动脱敏区域，需要人工框选或复核")
    if not risks:
        flags.append("未检出风险，建议对高风险数据集抽样复核")
    return flags


def _manual_redaction_review_needed(risk: VideoRiskAnnotation) -> bool:
    if not risk.category.startswith("privacy.") or risk.source_modality == "audio":
        return False
    tracking = risk.metadata.get("tracking") if isinstance(risk.metadata.get("tracking"), dict) else {}
    return not bool(tracking.get("redaction_ready", False))


def _quality_flag_zh(flag: str) -> str:
    return {
        "missing_spatial_localization": "没有获得空间定位结果",
        "single_frame_localization": "仅有单帧定位，连续脱敏需复核",
        "sampled_frames_only": "仅覆盖采样帧，未形成连续视频轨道",
        "low_confidence_spatial_points": "部分空间定位置信度较低",
        "semantic_window_without_region": "只有片段语义命中，缺少具体区域",
        "ambiguous_sam3_points_same_frame": "同一帧存在多个疑似追踪目标，需要人工确认",
        "duplicate_sam3_points_same_frame": "同一帧存在重复追踪框，需要人工确认",
        "low_quality_coarse_localization": "定位来源为低质量粗框，不能直接自动脱敏",
        "sam3_track_skipped": "SAM3 时序追踪已跳过该低可信定位",
        "unstable_sam3_track": "时序轨迹跳变较大，需要人工确认",
    }.get(flag, flag)
