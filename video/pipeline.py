"""Pipeline orchestrator for video compliance checking."""

from __future__ import annotations

import logging
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from audio.models.schemas import Decision as AudioDecision
from common.enums import TrustLevel
from picture.infra.storage import LocalFileStorageBackend
from video.application.action_planner import build_action_plan
from video.application.clip_moderator import ClipModerationConfig, moderate_clip_windows
from video.application.delivery_snapshot import build_delivery_snapshot, persist_delivery_snapshot
from video.application.display_consolidation import consolidate_display_risks
from video.application.exporter import export_governance_artifacts
from video.application.media_observation import MediaObservation
from video.application.operator_selection import resolve_operator_selection
from video.application.redaction import render_redacted_derivative
from video.application.risk_builder import build_audio_risks, build_frame_risks
from video.application.picture_api_client import PictureApiConfig, PictureApiObservation
from video.application.quality import build_quality_report, build_review_queue, face_localization_reviews
from video.application.scene_sampling import build_adaptive_analysis_plan, build_clip_windows, detect_scene_windows, frame_change_scores
from video.application.sam3_video_tracker import Sam3VideoTrackerConfig, enrich_with_sam3_video_tracking
from video.application.services import (
    aggregate_policy,
    analyze_frames,
    build_video_findings,
    derive_segments,
    extract_audio_track,
    is_silent_native_audio,
    load_sequence,
    prepare_input_source,
    resolve_sidecar_audio,
    resolve_video_route,
    run_audio_sidecar,
    write_json,
    write_jsonl,
)
from video.application.policy import evaluate_policy
from video.application.temporal_aggregation import aggregate_risks, risk_summary
from video.application.tracking import build_risk_tracks, enrich_risk_tracks
from video.config.settings import Settings, get_settings
from video.domain.enums import VideoDecisionType, VideoJobStatus
from video.domain.models import ComplianceOperatorSelection, TaskContext, VideoAsset, VideoJob, VideoReport

logger = logging.getLogger(__name__)

_DELIVERY_STAGES = (
    "preprocess",
    "media",
    "picture",
    "audio",
    "policy",
    "clip",
    "sam",
    "render",
    "export",
    "report",
)


class VideoCompliancePipeline:
    """A runnable video compliance pipeline built on top of picture/audio."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.run_id = uuid.uuid4().hex
        self.output_dir = self.settings.work_dir / self.run_id
        self.storage = LocalFileStorageBackend(self.settings.storage_base_path)

    def execute(
        self,
        input_path: str,
        tenant_id: str = "default",
        profile: str | None = None,
        dataset_id: str = "",
        asset_id: str = "",
        cleaning_run_id: str = "",
        task_context: TaskContext | dict[str, object] | None = None,
        operator_selection: ComplianceOperatorSelection | dict[str, object] | None = None,
        options: dict[str, object] | None = None,
    ) -> VideoJob:
        options = dict(options or {})
        options.setdefault("_runtime_root_task_id", self.run_id)
        options["_runtime_parent_task_id"] = self.run_id
        profile = profile or self.settings.default_profile
        context = task_context if isinstance(task_context, TaskContext) else TaskContext(**dict(task_context or {}))
        resolved_selection = resolve_operator_selection(operator_selection, options)
        text_only = options.get("detection_profile") == "text_only"
        downstream_options = {**options, **resolved_selection.picture_options()}
        downstream_options.setdefault("skip_duplicate_frames", self.settings.skip_duplicate_frames)
        downstream_options.setdefault("frame_difference_threshold", self.settings.frame_difference_threshold)
        if text_only:
            downstream_options.update(
                picture_mode="ocr_text", enable_visual_safety_detection=False,
                enable_visual_sensitive_object_detection=False, visual_sensitive_object_types=[],
                visual_sensitive_object_operator_ids=[], visual_safety_operator_ids=[],
                visual_safety_target_labels=[],
            )
            options.update(enable_clip_moderation=False, sam3_video_tracking_enabled=False)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        job = VideoJob(tenant_id=tenant_id, source_uri=input_path, profile=profile, options=options)
        job.task_context = context
        job.operator_selection = resolved_selection.selection
        job.preserved_training_targets = resolved_selection.preserved_targets(task_type=context.task_type)
        total_start = time.monotonic()
        current_stage = "preprocess"
        branch_status = {stage: "not_started" for stage in _DELIVERY_STAGES}
        failure_reasons: list[dict[str, str]] = []
        media_observation = MediaObservation()
        picture_api_observation = PictureApiObservation()
        branch_pool: ThreadPoolExecutor | None = None
        job.asset = VideoAsset(original_uri=input_path)

        try:
            branch_status["preprocess"] = "running"
            prepared_source = prepare_input_source(input_path, self.output_dir / "input")
            job.asset.original_uri = prepared_source
            if asset_id:
                job.asset.metadata["asset_id"] = asset_id
            if dataset_id:
                job.asset.metadata["dataset_id"] = dataset_id
            if cleaning_run_id:
                job.asset.metadata["cleaning_run_id"] = cleaning_run_id
            self._set_status(job, VideoJobStatus.PREPROCESSING)
            branch_status["preprocess"] = "completed"
            current_stage = "media"
            branch_status["media"] = "running"

            sequence = load_sequence(
                prepared_source,
                self.output_dir,
                frame_stride=int(options.get("frame_stride", self.settings.frame_stride)),
                sample_fps=float(options.get("sample_fps", self.settings.sample_fps)),
                max_frames=int(options.get("max_frames", self.settings.max_frames)),
                default_frame_duration_ms=int(options.get("default_frame_duration_ms", self.settings.default_frame_duration_ms)),
                ffmpeg_bin=self.settings.ffmpeg_bin,
                ffprobe_bin=self.settings.ffprobe_bin,
                observer=media_observation,
            )
            job.frames = sequence.frames
            job.asset.normalized_uri = prepared_source
            job.asset.metadata.update({
                "source_kind": sequence.source_kind,
                "detection_profile": "text_only" if text_only else "full",
                "fps": sequence.fps,
                "total_duration_ms": sequence.total_duration_ms,
                "has_native_audio": sequence.has_native_audio,
            })
            if sequence.source_kind == "video_container":
                job.asset.metadata.update({key: value for key, value in sequence.media_info.items() if value not in (None, "")})
                job.provider_versions["video_demux"] = "ffmpeg"
            else:
                job.provider_versions["video_demux"] = sequence.source_kind
            branch_status["media"] = "completed"
            job.step_latencies["source_prepare"] = (time.monotonic() - total_start) * 1000

            scene_start = time.monotonic()
            detect_scenes = bool(options.get("scene_detection_enabled", self.settings.scene_detection_enabled))
            change_scores = frame_change_scores(sequence.frames) if detect_scenes else None
            scene_windows = detect_scene_windows(
                sequence.frames,
                change_threshold=float(options.get("scene_change_threshold", self.settings.scene_change_threshold)),
                min_scene_duration_ms=int(options.get("scene_min_duration_ms", self.settings.scene_min_duration_ms)),
                change_scores=change_scores,
            ) if detect_scenes else []
            clip_windows = [] if text_only else build_clip_windows(
                sequence.frames,
                scene_windows,
                max_window_ms=int(options.get("clip_window_ms", self.settings.clip_window_ms)),
                overlap_ms=int(options.get("clip_window_overlap_ms", self.settings.clip_window_overlap_ms)),
            )
            analysis_frames, analysis_plan = build_adaptive_analysis_plan(
                sequence.frames,
                scene_windows,
                change_scores=change_scores,
                enabled=bool(options.get("adaptive_frame_sampling_enabled", self.settings.adaptive_frame_sampling_enabled)),
                target_fps=float(options.get("analysis_sample_fps", self.settings.analysis_sample_fps)),
                max_gap_ms=int(options.get("analysis_max_gap_ms", self.settings.analysis_max_gap_ms)),
                scene_keyframes=int(options.get("analysis_scene_keyframes", self.settings.analysis_scene_keyframes)),
                change_threshold=float(options.get("analysis_change_threshold", self.settings.analysis_change_threshold)),
                local_change_enabled=bool(options.get("analysis_local_change_enabled", self.settings.analysis_local_change_enabled)),
            )
            write_jsonl(scene_windows, self.output_dir / "scene_manifest.jsonl")
            write_jsonl(clip_windows, self.output_dir / "clip_windows.jsonl")
            # 先保存计划，检测中断时仍有可核对的采样记录。执行数随资产结果另存。
            write_json(analysis_plan, self.output_dir / "analysis_frame_plan.json")
            job.asset.metadata["scene_count"] = len(scene_windows)
            job.asset.metadata["clip_window_count"] = len(clip_windows)
            job.asset.metadata["analysis_frame_plan"] = analysis_plan
            job.step_latencies["scene_sampling"] = (time.monotonic() - scene_start) * 1000

            # 音频侧路与片段审核只依赖源文件、采样帧时间轴和片段窗口，不依赖逐帧检测结果：
            # 与逐帧检测并行执行。后台分支只返回结果，job/branch_status 的写入都在主线程合流时完成。
            clip_moderation_enabled = bool(options.get("enable_clip_moderation", self.settings.clip_moderation_enabled))
            branch_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="video-branch") if bool(
                options.get("parallel_branches", self.settings.parallel_branches)
            ) else None
            audio_branch = _Branch(
                branch_pool, self._run_audio_branch, prepared_source, sequence.source_kind,
                options, resolved_selection, dataset_id, media_observation, sequence.has_native_audio,
            )
            clip_branch = _Branch(
                branch_pool,
                self._run_clip_branch,
                sequence.frames,
                clip_windows,
                options,
                asset_id or job.asset.asset_id,
                resolved_selection,
            ) if clip_moderation_enabled else None

            self._set_status(job, VideoJobStatus.DETECTING)
            current_stage = "picture"
            branch_status["picture"] = "running"
            detect_start = time.monotonic()
            frame_jobs = analyze_frames(
                sequence.frames,
                tenant_id=tenant_id,
                profile=profile,
                options=downstream_options,
                max_workers=int(options.get("max_workers", self.settings.max_workers)),
                picture_api_config=self._picture_api_config(options),
                analysis_frames=analysis_frames,
                observer=picture_api_observation,
            )
            job.step_latencies["frame_detect"] = (time.monotonic() - detect_start) * 1000

            job.route = resolve_video_route(frame_jobs)
            job.segments = derive_segments(sequence.frames, frame_jobs)
            job.findings = build_video_findings(sequence.frames, frame_jobs)
            job.provider_versions.update(_collect_provider_versions(frame_jobs))

            frame_manifest = [
                {
                    "frame_id": frame.frame_id,
                    "frame_index": frame.frame_index,
                    "pts_ms": frame.pts_ms,
                    "pts": frame.metadata.get("pts"),
                    "time_base": frame.metadata.get("time_base"),
                    "timing_source": frame.metadata.get("timing_source", sequence.source_kind),
                    "duration_ms": frame.metadata.get("duration_ms", 0),
                    "route": frame_job.route.value if frame_job.route else None,
                    "decision": frame_job.policy_result.decision.value if frame_job.policy_result else None,
                    "reason_codes": frame_job.policy_result.reason_codes if frame_job.policy_result else [],
                    "findings": len(frame_job.findings),
                    "analysis_hash": frame.metadata.get("analysis_hash", ""),
                    "frame_sha256": frame.metadata.get("frame_sha256", ""),
                    "picture_job_id": frame_job.job_id,
                    "evidence_frame_id": frame.metadata.get("evidence_frame_id", frame.frame_id),
                    "picture_evidence_exact": frame.metadata.get("picture_evidence_exact"),
                    "analysis_selected": bool(frame.metadata.get("analysis_selected", False)),
                    "analysis_reasons": frame.metadata.get("analysis_reasons", []),
                    "picture_api_submitted": bool(frame.metadata.get("picture_api_submitted", False)),
                    "cached_from_frame_id": frame.metadata.get("cached_from_frame_id", ""),
                    "cache_reason": frame.metadata.get("cache_reason", ""),
                }
                for frame, frame_job in zip(sequence.frames, frame_jobs)
            ]
            job.asset.metadata["analysis_frame_plan"] = {
                **analysis_plan,
                "submitted_frame_count": sum(row["picture_api_submitted"] for row in frame_manifest),
                "reused_frame_count": sum(bool(row["cached_from_frame_id"]) for row in frame_manifest),
            }
            write_jsonl(frame_manifest, self.output_dir / "frame_manifest.jsonl")
            write_jsonl(job.segments, self.output_dir / "segment_manifest.jsonl")
            write_jsonl(job.findings, self.output_dir / "video_findings.jsonl")
            if any(frame_job.trust_level != TrustLevel.FULL.value for frame_job in frame_jobs):
                branch_status["picture"] = "partial"
                failure_reasons.append({
                    "code": "picture_degraded", "stage": "picture", "error_type": "PictureTrustDegraded",
                })
            else:
                branch_status["picture"] = "completed"

            audio_work_dir = self.output_dir / "audio_work"
            current_stage = "audio"
            branch_status["audio"] = "running"
            if audio_branch.pending:
                self._set_status(job, VideoJobStatus.AUDIO_PROCESSING)
            audio_result = audio_branch.result()
            job.step_latencies.update(audio_result.latencies)
            job.asset.metadata.update(audio_result.asset_metadata)
            job.provider_versions.update(audio_result.provider_versions)
            failure_reasons.extend(audio_result.failure_reasons)
            branch_status["audio"] = audio_result.status
            audio_path = audio_result.audio_path
            if audio_path:
                job.asset.audio_uri = audio_path
            if audio_result.error is not None:
                raise audio_result.error
            audio_decision = audio_result.decision
            audio_output_dir = audio_result.output_dir
            render_audio_path = audio_result.render_audio_path

            self._set_status(job, VideoJobStatus.POLICY_EVALUATING)
            current_stage = "policy"
            branch_status["policy"] = "running"
            policy_start = time.monotonic()
            job.policy_result = aggregate_policy(frame_jobs, profile, audio_decision=audio_decision)
            frame_risks = build_frame_risks(
                sequence.frames,
                frame_jobs,
                asset_id=asset_id or job.asset.asset_id,
                operator_selection=resolved_selection,
            )
            audio_risks = build_audio_risks(
                audio_output_dir,
                asset_id=asset_id or job.asset.asset_id,
                operator_selection=resolved_selection,
            )
            clip_risks = []
            clip_moderation_audits = []
            current_stage = "clip"
            branch_status["clip"] = "running" if clip_moderation_enabled else "skipped"
            if clip_branch is not None:
                clip_risks, clip_moderation_audits, clip_latency_ms = clip_branch.result()
                write_jsonl(clip_moderation_audits, self.output_dir / "clip_moderation_audit.jsonl")
                job.provider_versions["clip_moderator"] = "qwen_video_action_recognition"
                job.step_latencies["clip_moderation"] = clip_latency_ms
            else:
                write_jsonl([], self.output_dir / "clip_moderation_audit.jsonl")
                job.step_latencies["clip_moderation"] = 0.0
            if clip_moderation_enabled:
                completed = sum(item.get("status") == "completed" for item in clip_moderation_audits)
                if completed != len(clip_windows) or completed != len(clip_moderation_audits):
                    branch_status["clip"] = "partial"
                    failure_reasons.append({
                        "code": "clip_window_failed",
                        "stage": "clip",
                        "error_type": "ClipModerationError",
                    })
                else:
                    branch_status["clip"] = "completed"
            job.risk_annotations = aggregate_risks(
                frame_risks + audio_risks + clip_risks,
                gap_tolerance_ms=int(options.get("risk_gap_tolerance_ms", self.settings.track_gap_tolerance_ms)),
                iou_threshold=float(options.get("risk_iou_threshold", self.settings.track_iou_threshold)),
            )
            _attach_representative_frames(job.risk_annotations, sequence.frames)
            current_stage = "sam"
            branch_status["sam"] = "running"
            sam3_start = time.monotonic()
            sam3_tracking_report = self._sam3_video_tracking_report(job.risk_annotations, sequence.frames, options)
            job.step_latencies["sam3_video_tracking"] = (time.monotonic() - sam3_start) * 1000
            job.asset.metadata["sam3_video_tracking"] = sam3_tracking_report
            if sam3_tracking_report.get("applied"):
                job.provider_versions["sam3_video_tracker"] = "sam3_video_tracker_api"
            if sam3_tracking_report.get("applied") and not sam3_tracking_report.get("failed_request_count"):
                branch_status["sam"] = "completed"
            elif not sam3_tracking_report.get("enabled"):
                branch_status["sam"] = "skipped"
            elif sam3_tracking_report.get("reason") in {"no_frames", "no_seeded_visual_risks"}:
                branch_status["sam"] = "skipped"
            else:
                branch_status["sam"] = "partial"
                failure_reasons.append({
                    "code": "sam_tracking_fallback",
                    "stage": "sam",
                    "error_type": "SAMTrackingFallback",
                })
            # SAM is an optional enrichment branch; downstream enrichment, policy,
            # and quality work all belong to the policy stage for delivery status.
            current_stage = "policy"
            enrich_risk_tracks(
                job.risk_annotations,
                sequence.frames,
                gap_tolerance_ms=int(options.get("risk_gap_tolerance_ms", self.settings.track_gap_tolerance_ms)),
                iou_threshold=float(options.get("risk_iou_threshold", self.settings.track_iou_threshold)),
            )
            job.display_risks = consolidate_display_risks(job.risk_annotations)
            job.risk_tracks = build_risk_tracks(job.risk_annotations, sequence.frames)
            incomplete_stages = tuple(stage for stage, status in branch_status.items() if status == "partial")
            if incomplete_stages and job.policy_result.decision != VideoDecisionType.DROP:
                job.policy_result.decision = VideoDecisionType.REVIEW
                job.policy_result.reason_codes.extend(f"INCOMPLETE_{stage.upper()}" for stage in incomplete_stages)
            face_reviews = face_localization_reviews(job.findings, resolved_selection)
            upstream_reviews = [code for code in job.policy_result.reason_codes
                                if code in {"PICTURE_REVIEW", "AUDIO_REVIEW"}]
            if face_reviews:
                upstream_reviews.append("VISION_UNLOCALIZED_FACE")
            job.governance_result = evaluate_policy(
                job.risk_annotations,
                context,
                profile=profile,
                operator_selection=resolved_selection.selection,
                preserved_targets=job.preserved_training_targets,
                incomplete_stages=incomplete_stages,
                upstream_reviews=tuple(upstream_reviews),
            )
            if face_reviews:
                job.governance_result.metadata["localization_reviews"] = face_reviews
            job.action_plan = build_action_plan(job.risk_annotations, job.governance_result, context, options=options)
            review_queue = build_review_queue(job.risk_annotations, job.governance_result, job.action_plan)
            quality_report = build_quality_report(
                sequence,
                frame_jobs,
                job.risk_annotations,
                scene_windows,
                clip_windows,
                clip_moderation_audits,
                clip_moderation_enabled=clip_moderation_enabled,
                analysis_plan=analysis_plan,
                picture_api_observation=picture_api_observation.snapshot(),
                media_observation=media_observation.snapshot(),
            )
            write_jsonl(review_queue, self.output_dir / "review_queue.jsonl")
            quality_report["detection_profile"] = job.asset.metadata["detection_profile"]
            write_json(quality_report, self.output_dir / "quality_report.json")
            branch_status["policy"] = "completed"
            job.step_latencies["policy"] = (time.monotonic() - policy_start) * 1000

            compliant_path = None
            preview_path = None
            if job.action_plan.render_redacted_asset:
                current_stage = "render"
                branch_status["render"] = "running"
                self._set_status(job, VideoJobStatus.RENDERING)
                render_start = time.monotonic()
                compliant_path, preview_path = render_redacted_derivative(
                    sequence,
                    frame_jobs,
                    job.action_plan,
                    self.output_dir,
                    render_preview=bool(options.get("render_preview", self.settings.render_preview)),
                    ffmpeg_bin=self.settings.ffmpeg_bin,
                    audio_path=render_audio_path,
                )
                job.step_latencies["render"] = (time.monotonic() - render_start) * 1000
                branch_status["render"] = "completed"
            else:
                job.step_latencies["render"] = 0.0
                branch_status["render"] = "skipped"

            # Persisting rendered assets and manifests is part of export.  Set the
            # stage before any storage call so failures are attributed correctly.
            current_stage = "export"
            branch_status["export"] = "running"
            if compliant_path:
                compliant_suffix = Path(compliant_path).suffix or ".gif"
                job.asset.compliant_video_uri = self.storage.save(compliant_path, f"{job.job_id}/compliant_video{compliant_suffix}")
            if preview_path:
                preview_suffix = Path(preview_path).suffix or ".gif"
                job.asset.metadata["preview_uri"] = self.storage.save(preview_path, f"{job.job_id}/preview{preview_suffix}")
            job.asset.frame_manifest_uri = self.storage.save(str((self.output_dir / "frame_manifest.jsonl").resolve()), f"{job.job_id}/frame_manifest.jsonl")
            trust_level, degrade_summary = _video_trust_level(
                clip_moderation_enabled,
                clip_windows,
                clip_moderation_audits,
                incomplete_stages=incomplete_stages,
            )
            if face_reviews:
                if trust_level == TrustLevel.FULL:
                    trust_level = TrustLevel.DEGRADED
                degrade_summary += face_reviews[0]["reason"]
                if len(face_reviews) > 1:
                    degrade_summary += f"另有 {len(face_reviews) - 1} 个时间段需复核。"
            job.asset.metadata.update(trust_level=trust_level.value, degrade_summary=degrade_summary)
            compliance_output = export_governance_artifacts(
                self.output_dir,
                self.run_id,
                job.risk_annotations,
                job.governance_result,
                job.action_plan,
                context,
                operator_selection=resolved_selection.selection,
                preserved_targets=job.preserved_training_targets,
                display_risks=job.display_risks,
                trust_level=trust_level,
                degrade_summary=degrade_summary,
                extra_artifacts={
                    "frame_manifest": str((self.output_dir / "frame_manifest.jsonl").resolve()),
                    "scene_manifest": str((self.output_dir / "scene_manifest.jsonl").resolve()),
                    "analysis_frame_plan": str((self.output_dir / "analysis_frame_plan.json").resolve()),
                    "clip_windows": str((self.output_dir / "clip_windows.jsonl").resolve()),
                    "clip_moderation_audit": str((self.output_dir / "clip_moderation_audit.jsonl").resolve()),
                    "segment_manifest": str((self.output_dir / "segment_manifest.jsonl").resolve()),
                    "video_findings": str((self.output_dir / "video_findings.jsonl").resolve()),
                    "risk_tracks": str((self.output_dir / "risk_tracks.json").resolve()),
                    "display_risks": str((self.output_dir / "display_risks.jsonl").resolve()),
                    "review_queue": str((self.output_dir / "review_queue.jsonl").resolve()),
                    "quality_report": str((self.output_dir / "quality_report.json").resolve()),
                    "phase0_delivery_snapshot": str((self.output_dir / "phase0_delivery_snapshot.json").resolve()),
                },
            )
            write_json(job.risk_tracks, self.output_dir / "risk_tracks.json")
            job.asset.metadata["compliance_output_uri"] = str((self.output_dir / "compliance_output.json").resolve())
            branch_status["export"] = "completed"

            current_stage = "report"
            branch_status["report"] = "running"
            report = VideoReport(
                job_id=job.job_id,
                route=job.route or resolve_video_route(frame_jobs),
                decision=job.policy_result.decision if job.policy_result else VideoDecisionType.PASS_RAW,
                findings=job.findings,
                provider_info=job.provider_versions,
                reason_codes=job.policy_result.reason_codes if job.policy_result else [],
                artifacts={
                    "source": prepared_source,
                    "frame_manifest": str((self.output_dir / "frame_manifest.jsonl").resolve()),
                    "scene_manifest": str((self.output_dir / "scene_manifest.jsonl").resolve()),
                    "analysis_frame_plan": str((self.output_dir / "analysis_frame_plan.json").resolve()),
                    "clip_windows": str((self.output_dir / "clip_windows.jsonl").resolve()),
                    "clip_moderation_audit": str((self.output_dir / "clip_moderation_audit.jsonl").resolve()),
                    "segment_manifest": str((self.output_dir / "segment_manifest.jsonl").resolve()),
                    "video_findings": str((self.output_dir / "video_findings.jsonl").resolve()),
                    "compliant_video": compliant_path or "",
                    "preview": preview_path or "",
                    "audio_work_dir": str(audio_work_dir.resolve()) if audio_path else "",
                    "render_audio_path": render_audio_path or "",
                    "risk_annotations": str((self.output_dir / "risk_annotations.jsonl").resolve()),
                    "display_risks": str((self.output_dir / "display_risks.jsonl").resolve()),
                    "risk_tracks": str((self.output_dir / "risk_tracks.json").resolve()),
                    "review_queue": str((self.output_dir / "review_queue.jsonl").resolve()),
                    "quality_report": str((self.output_dir / "quality_report.json").resolve()),
                    "preserved_training_targets": str((self.output_dir / "preserved_training_targets.jsonl").resolve()),
                    "operator_selection_snapshot": str((self.output_dir / "operator_selection_snapshot.json").resolve()),
                    "operator_catalog_snapshot": str((self.output_dir / "operator_catalog_snapshot.json").resolve()),
                    "policy_decision": str((self.output_dir / "policy_decision.json").resolve()),
                    "action_plan": str((self.output_dir / "action_plan.json").resolve()),
                    "annotation_overlay": str((self.output_dir / "annotation_overlay.json").resolve()),
                    "audit_package": str((self.output_dir / "audit_package.jsonl").resolve()),
                    "compliance_output": str((self.output_dir / "compliance_output.json").resolve()),
                    "phase0_delivery_snapshot": str((self.output_dir / "phase0_delivery_snapshot.json").resolve()),
                },
                latency_ms=dict(job.step_latencies),
                risk_summary={
                    **risk_summary(job.risk_annotations),
                    "display": risk_summary(job.display_risks),
                },
                display_risks=job.display_risks,
                governance_decision=job.governance_result.model_dump(mode="json") if job.governance_result else {},
                action_plan=job.action_plan.model_dump(mode="json") if job.action_plan else {},
                preserved_training_targets=[item.model_dump(mode="json") for item in job.preserved_training_targets],
            )
            report_path = self.output_dir / "report.json"
            write_json(report, report_path)
            job.asset.report_uri = self.storage.save(str(report_path.resolve()), f"{job.job_id}/report.json")

            job.completed_at = datetime.now(timezone.utc)
            job.step_latencies["total"] = (time.monotonic() - total_start) * 1000
            final_status = VideoJobStatus.DROPPED if job.policy_result and job.policy_result.decision == VideoDecisionType.DROP else VideoJobStatus.DONE
            self._set_status(job, final_status)
            branch_status["report"] = "completed"
            current_stage = "completed"
            delivery_status = "partial" if failure_reasons or any(status == "partial" for status in branch_status.values()) else "complete"
            _persist_phase0_delivery(
                job,
                self.output_dir,
                current_stage=current_stage,
                branch_status=branch_status,
                failure_reasons=failure_reasons,
                delivery_status=delivery_status,
                media_observation=media_observation.snapshot(),
                picture_observation=picture_api_observation.snapshot(),
            )
            return job

        except Exception as exc:
            logger.exception("Video pipeline failed for %s", input_path)
            job.error = str(exc)
            job.error_detail = type(exc).__name__
            job.completed_at = datetime.now(timezone.utc)
            job.step_latencies["total"] = (time.monotonic() - total_start) * 1000
            if current_stage in branch_status and branch_status[current_stage] in {"not_started", "running"}:
                branch_status[current_stage] = "failed"
            failure_reasons.append({
                "code": "pipeline_stage_failed",
                "stage": current_stage,
                "error_type": type(exc).__name__,
            })
            self._set_status(job, VideoJobStatus.FAILED)
            delivery_status = "partial" if _has_delivery_evidence(job, self.output_dir) else "failed"
            _persist_phase0_delivery(
                job,
                self.output_dir,
                current_stage=current_stage,
                branch_status=branch_status,
                failure_reasons=failure_reasons,
                delivery_status=delivery_status,
                media_observation=media_observation.snapshot(),
                picture_observation=picture_api_observation.snapshot(),
            )
            return job
        finally:
            if branch_pool is not None:
                # 失败路径不等待仍在运行的后台分支；成功路径此时两个分支都已合流。
                branch_pool.shutdown(wait=False, cancel_futures=True)

    def _run_audio_branch(
        self,
        prepared_source: str,
        source_kind: str,
        options: dict[str, object],
        resolved_selection: Any,
        dataset_id: str | None,
        media_observation: MediaObservation,
        has_native_audio: bool | None = None,
    ) -> "_AudioBranchResult":
        """Resolve/extract audio and run the audio sidecar; returns results instead of mutating the job."""
        result = _AudioBranchResult()
        if options.get("audio_checks_selected") is False:
            media_observation.mark_skipped("native_audio_extract", "not_selected")
            result.asset_metadata["audio_skip_reason"] = "not_selected"
            result.status = "skipped"
            return result
        audio_path = resolve_sidecar_audio(prepared_source, options, enabled=bool(options.get("enable_audio_sidecar", self.settings.enable_audio_sidecar)), sidecar_extensions=list(self.settings.sidecar_audio_extensions))
        strict = self.settings.fail_on_audio_error or options.get("fail_on_audio_error") is True
        if source_kind == "video_container" and audio_path:
            media_observation.mark_skipped("native_audio_extract", "sidecar_present")
            result.asset_metadata["audio_input"] = "sidecar"
        elif source_kind == "video_container" and not bool(options.get("extract_native_audio", self.settings.extract_native_audio)):
            media_observation.mark_skipped("native_audio_extract", "disabled")
            result.asset_metadata["audio_skip_reason"] = "disabled"
        elif source_kind == "video_container" and has_native_audio is False:
            media_observation.mark_not_applicable("native_audio_extract", "no_audio_stream")
            result.asset_metadata["audio_skip_reason"] = "no_audio_stream"
        elif source_kind == "video_container":
            extract_start = time.monotonic()
            try:
                audio_path = extract_audio_track(
                    prepared_source,
                    self.output_dir / "native_audio",
                    ffmpeg_bin=self.settings.ffmpeg_bin,
                    observer=media_observation,
                )
                if not audio_path:
                    raise RuntimeError("Native audio extraction failed")
            except Exception as exc:
                result.asset_metadata["audio_error"] = "native_audio_extract_failed"
                result.status = "failed" if strict else "partial"
                result.error = exc if strict else None
                result.failure_reasons.append({
                    "code": "native_audio_extract_failed",
                    "stage": "audio",
                    "error_type": "NativeAudioExtractionError",
                })
                return result
            finally:
                result.latencies["native_audio_extract"] = (time.monotonic() - extract_start) * 1000

            result.asset_metadata["native_audio_extracted"] = True
            result.asset_metadata["audio_input"] = "native"
            if is_silent_native_audio(audio_path):
                result.status = "skipped"
                result.audio_path = result.render_audio_path = audio_path
                result.asset_metadata["audio_skip_reason"] = "silent_pcm"
                result.latencies["audio_pipeline"] = 0.0
                return result

        result.audio_path = audio_path
        if not audio_path:
            result.asset_metadata.setdefault("audio_skip_reason", "no_audio_source")
            return result

        audio_start = time.monotonic()
        try:
            operator_id = str(options.get("operator_id") or "CMP_008")
            audio_overrides = {
                **resolved_selection.audio_config_overrides(),
                "operator_id": operator_id,
                "dataset_name": f"{operator_id}-{dataset_id or Path(prepared_source).stem}",
                "_runtime_root_task_id": str(options.get("_runtime_root_task_id") or self.run_id),
                "_runtime_parent_task_id": self.run_id,
            }
            if isinstance(options.get("audio_redaction_enabled"), bool):
                audio_overrides["audio_redaction_enabled"] = (
                    options["audio_redaction_enabled"] and bool(options.get("render_redacted_asset", True))
                )
            audio_decision, audio_output_dir, redacted_audio_path = run_audio_sidecar(
                audio_path,
                self.output_dir / "audio_work",
                config_overrides=audio_overrides,
            )
            result.decision = audio_decision
            result.output_dir = audio_output_dir
            result.provider_versions["audio_pipeline"] = "AudioTextApiBridge"
            result.asset_metadata["audio_output_dir"] = str(audio_output_dir.resolve())
            if redacted_audio_path:
                result.asset_metadata["redacted_audio_path"] = redacted_audio_path
            result.render_audio_path = _choose_audio_for_render(audio_path, redacted_audio_path, audio_decision)
            if not result.render_audio_path:
                result.asset_metadata["audio_render_source"] = "withheld"
            else:
                result.asset_metadata["audio_render_source"] = "redacted" if result.render_audio_path != audio_path else "original"
        except Exception as audio_exc:
            result.failure_reasons.append({
                "code": "audio_sidecar_failed",
                "stage": "audio",
                "error_type": type(audio_exc).__name__,
            })
            if strict:
                result.status = "failed"
                result.error = audio_exc
            else:
                logger.exception("Audio sidecar processing failed for %s", audio_path)
                result.asset_metadata["audio_error"] = "sidecar_processing_failed"
                result.status = "partial"
        else:
            result.status = "completed"
        result.latencies["audio_pipeline"] = (time.monotonic() - audio_start) * 1000
        return result

    def _run_clip_branch(
        self,
        frames: list[Any],
        clip_windows: list[Any],
        options: dict[str, object],
        asset_id: str,
        resolved_selection: Any,
    ) -> tuple[list[Any], list[dict[str, Any]], float]:
        clip_start = time.monotonic()
        clip_risks, clip_moderation_audits = moderate_clip_windows(
            frames,
            clip_windows,
            ClipModerationConfig(
                base_url=str(options.get("clip_moderation_base_url") or self.settings.clip_moderation_base_url),
                endpoint=str(options.get("clip_moderation_endpoint") or self.settings.clip_moderation_endpoint),
                timeout_seconds=int(options.get("clip_moderation_timeout_seconds", self.settings.clip_moderation_timeout_seconds)),
                max_frames=int(options.get("clip_moderation_max_frames", self.settings.clip_moderation_max_frames)),
                static_reuse_enabled=bool(options.get("clip_static_reuse_enabled", self.settings.clip_static_reuse_enabled)),
                max_workers=int(options.get("clip_moderation_max_workers", self.settings.clip_moderation_max_workers)),
                confidence_threshold=float(options.get("clip_moderation_confidence_threshold", self.settings.clip_moderation_confidence_threshold)),
                fail_on_error=bool(options.get("clip_moderation_fail_on_error", self.settings.clip_moderation_fail_on_error)),
            ),
            asset_id=asset_id,
            operator_selection=resolved_selection,
        )
        return clip_risks, clip_moderation_audits, (time.monotonic() - clip_start) * 1000

    def _set_status(self, job: VideoJob, status: VideoJobStatus) -> None:
        job.status = status
        job.updated_at = datetime.now(timezone.utc)

    def _picture_api_config(self, options: dict[str, object]) -> PictureApiConfig:
        return PictureApiConfig(
            base_url=str(options.get("picture_api_base_url") or self.settings.picture_api_base_url),
            submit_path=str(options.get("picture_api_submit_path") or self.settings.picture_api_submit_path),
            status_path=str(options.get("picture_api_status_path") or self.settings.picture_api_status_path),
            report_path=str(options.get("picture_api_report_path") or self.settings.picture_api_report_path),
            health_path=str(options.get("picture_api_health_path") or self.settings.picture_api_health_path),
            timeout_seconds=int(options.get("picture_api_timeout_seconds") or self.settings.picture_api_timeout_seconds),
            task_timeout_seconds=int(options.get("picture_api_task_timeout_seconds") or self.settings.picture_api_task_timeout_seconds),
            poll_interval_seconds=float(options.get("picture_api_poll_interval_seconds") or self.settings.picture_api_poll_interval_seconds),
        )

    def _sam3_video_tracking_report(self, risks, frames, options: dict[str, object]) -> dict[str, object]:  # type: ignore[no-untyped-def]
        enabled = bool(options.get("sam3_video_tracking_enabled", self.settings.sam3_video_tracking_enabled))
        if not enabled:
            return {"enabled": False, "applied": False, "backend": "sam3_video_tracker"}
        return enrich_with_sam3_video_tracking(
            risks,
            frames,
            Sam3VideoTrackerConfig(
                base_url=str(options.get("sam3_video_tracker_base_url") or self.settings.sam3_video_tracker_base_url),
                endpoint=str(options.get("sam3_video_tracker_endpoint") or self.settings.sam3_video_tracker_endpoint),
                timeout_seconds=int(options.get("sam3_video_tracker_timeout_seconds") or self.settings.sam3_video_tracker_timeout_seconds),
                fail_on_error=bool(options.get("sam3_video_tracker_fail_on_error", self.settings.sam3_video_tracker_fail_on_error)),
                return_masks=bool(options.get("sam3_video_tracker_return_masks", self.settings.sam3_video_tracker_return_masks)),
                context_ms=int(options.get("sam3_video_tracker_context_ms", self.settings.sam3_video_tracker_context_ms)),
                max_frames_per_request=int(options.get("sam3_video_tracker_max_frames_per_request", self.settings.sam3_video_tracker_max_frames_per_request)),
                offload_video_to_cpu=bool(options.get("sam3_video_tracker_offload_video_to_cpu", self.settings.sam3_video_tracker_offload_video_to_cpu)),
                offload_state_to_cpu=bool(options.get("sam3_video_tracker_offload_state_to_cpu", self.settings.sam3_video_tracker_offload_state_to_cpu)),
            ),
        )


@dataclass
class _AudioBranchResult:
    status: str = "not_requested"
    audio_path: str | None = None
    decision: AudioDecision | None = None
    output_dir: Path | None = None
    render_audio_path: str | None = None
    latencies: dict[str, float] = field(default_factory=dict)
    asset_metadata: dict[str, object] = field(default_factory=dict)
    provider_versions: dict[str, str] = field(default_factory=dict)
    failure_reasons: list[dict[str, str]] = field(default_factory=list)
    error: Exception | None = None


class _Branch:
    """A pipeline branch run in the background pool, or lazily inline when pool is None (serial mode)."""

    def __init__(self, pool: ThreadPoolExecutor | None, fn: Callable[..., Any], *args: Any) -> None:
        self._fn = fn
        self._args = args
        self._future: Future[Any] | None = pool.submit(fn, *args) if pool is not None else None

    @property
    def pending(self) -> bool:
        return self._future is None or not self._future.done()

    def result(self) -> Any:
        if self._future is None:
            return self._fn(*self._args)
        return self._future.result()



def _choose_audio_for_render(original_audio_path: str, redacted_audio_path: str | None, audio_decision: AudioDecision | None) -> str | None:
    if redacted_audio_path and Path(redacted_audio_path).exists():
        return redacted_audio_path
    if audio_decision in {None, AudioDecision.ALLOW} and Path(original_audio_path).exists():
        return original_audio_path
    return None


def _has_delivery_evidence(job: VideoJob, output_dir: Path) -> bool:
    if job.frames or job.findings or job.risk_annotations:
        return True
    for name in (
        "analysis_frame_plan.json",
        "frame_manifest.jsonl",
        "segment_manifest.jsonl",
        "video_findings.jsonl",
        "quality_report.json",
        "report.json",
    ):
        if (output_dir / name).exists():
            return True
    return False


def _persist_phase0_delivery(
    job: VideoJob,
    output_dir: Path,
    *,
    current_stage: str,
    branch_status: dict[str, str],
    failure_reasons: list[dict[str, str]],
    delivery_status: str,
    media_observation: dict[str, object] | None,
    picture_observation: dict[str, object] | None,
) -> None:
    snapshot: dict[str, object] | None = None
    persisted_path: Path | None = None
    try:
        snapshot = build_delivery_snapshot(
            output_dir,
            pipeline_status=job.status,
            delivery_status=delivery_status,
            current_stage=current_stage,
            branch_status=branch_status,
            failure_reasons=failure_reasons,
            media_observation=media_observation,
            picture_observation=picture_observation,
        )
        try:
            persisted_path = persist_delivery_snapshot(output_dir, snapshot)
        except Exception as exc:
            # Delivery indexing must never replace the original pipeline result/error.
            logger.warning("Phase 0 delivery snapshot persist failed: %s", type(exc).__name__)
    except Exception as exc:
        # Delivery indexing must never replace the original pipeline result/error.
        logger.warning("Phase 0 delivery snapshot build failed: %s", type(exc).__name__)

    if snapshot is None or job.asset is None:
        return

    delivery_metadata = dict(snapshot)
    if persisted_path is not None:
        delivery_metadata["snapshot_write_status"] = "completed"
        delivery_metadata["snapshot_uri"] = str(Path(persisted_path).resolve())
    else:
        delivery_metadata["snapshot_write_status"] = "failed"
        delivery_metadata.pop("snapshot_uri", None)
    try:
        job.asset.metadata["phase0_delivery"] = delivery_metadata
    except Exception as exc:
        # Metadata indexing must never replace the original pipeline result/error.
        logger.warning("Phase 0 delivery metadata update failed: %s", type(exc).__name__)


def _video_trust_level(
    clip_moderation_enabled: bool,
    clip_windows: list[dict[str, object]],
    clip_audits: list[dict[str, object]],
    *,
    incomplete_stages: tuple[str, ...] = (),
) -> tuple[TrustLevel, str]:
    trust, summary = _clip_trust_level(clip_moderation_enabled, clip_windows, clip_audits)
    if "audio" in incomplete_stages:
        trust = TrustLevel.PARTIAL
        summary += "音频检测未完成，需复核音轨。"
    if "picture" in incomplete_stages:
        trust = TrustLevel.PARTIAL
        summary += "部分帧的图片检测可信度不足，需复核画面。"
    if "sam" in incomplete_stages:
        if trust == TrustLevel.FULL:
            trust = TrustLevel.DEGRADED
        summary += "部分 SAM3 跟踪未完成，需复核定位。"
    return trust, summary


def _clip_trust_level(
    clip_moderation_enabled: bool,
    clip_windows: list[dict[str, object]],
    clip_audits: list[dict[str, object]],
) -> tuple[TrustLevel, str]:
    if not clip_windows:
        return TrustLevel.FULL, ""
    if not clip_moderation_enabled:
        return TrustLevel.PARTIAL, "短片段行为审核已关闭，结果仅覆盖视频帧、音频和静态视觉风险。"

    completed = sum(1 for item in clip_audits if item.get("status") == "completed")
    failed = sum(1 for item in clip_audits if item.get("status") == "failed")
    if completed == len(clip_windows) == len(clip_audits):
        return TrustLevel.FULL, ""
    if completed == 0:
        return TrustLevel.PARTIAL, "短片段行为审核未成功覆盖任何时间窗，时序动作风险可能漏检。"
    return TrustLevel.DEGRADED, (
        f"短片段行为审核仅完成 {completed}/{len(clip_windows)} 个时间窗，"
        f"失败 {failed} 个时间窗。"
    )


def _attach_representative_frames(risks, frames) -> None:  # type: ignore[no-untyped-def]
    if not frames:
        return
    frame_by_id = {frame.frame_id: frame for frame in frames}
    for risk in risks:
        frame = frame_by_id.get(risk.frame_ids[0]) if risk.frame_ids else None
        if frame is None:
            span_start = getattr(risk.span, "start_ms", 0) or 0
            frame = min(frames, key=lambda item: abs((item.pts_ms or 0) - span_start))
        if frame is None:
            continue
        risk.metadata["representative_frame_id"] = frame.frame_id
        risk.metadata["representative_frame_uri"] = frame.image_uri
        risk.metadata["representative_frame_pts_ms"] = frame.pts_ms


def _collect_provider_versions(frame_jobs) -> dict[str, str]:  # type: ignore[no-untyped-def]
    providers: dict[str, str] = {}
    for frame_job in frame_jobs:
        for key, value in frame_job.provider_versions.items():
            providers[f"picture_{key}"] = value
    providers["video_pipeline"] = "VideoCompliancePipeline"
    return providers
