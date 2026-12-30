"""Frame identity, scoped video checks and timeline rendering regressions."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from picture.domain.enums import DecisionType, FindingType
from picture.domain.models import BBox, PictureFinding, PictureJob, PicturePolicyResult, RegionMask, SourceSpec
from video.application import clip_moderator as clip, services
from video.application.risk_builder import build_frame_risks
from video.application.scene_sampling import build_adaptive_analysis_plan, build_clip_windows
from video.application.temporal_aggregation import aggregate_risks
from video.application.tracking import enrich_risk_tracks
from video.config.settings import Settings
from video.domain.enums import VideoDecisionType
from video.domain.models import FrameReference
from video.pipeline import VideoCompliancePipeline


def frames_for(tmp_path, labels):
    frames = []
    for index, label in enumerate(labels):
        path = tmp_path / f"{index:03d}.png"
        image = Image.new("RGB", (320, 128), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((25, 24, 116, 39), fill="black")
        if label == "B":
            draw.rectangle((92, 27, 96, 34), fill="white")
        image.save(path)
        frames.append(FrameReference(frame_index=index, pts_ms=index * 250, image_uri=str(path),
                                     metadata={"duration_ms": 250}))
    return frames


def test_single_sample_change_survives_hash_collision_and_preserves_both_edges(tmp_path):
    frames = frames_for(tmp_path, "AABAAAAAA")
    assert services._average_hash(Path(frames[0].image_uri)) == services._average_hash(Path(frames[2].image_uri))
    selected, plan = build_adaptive_analysis_plan(frames)
    assert [f.frame_index for f in selected] == [0, 2, 3, 4, 8]
    assert plan["selection_reasons"]["local_change"] == 2
    submitted = services._select_submission_frames(selected, .02)
    assert [f.frame_index for f in submitted] == [0, 2]
    assert frames[3].metadata["cached_from_frame_id"] == frames[0].frame_id
    jobs = [PictureJob(source=SourceSpec(uri=f.image_uri)) for f in submitted]
    expanded = services._expand_cached_frame_results(frames, submitted, jobs)
    assert expanded[2] is jobs[1] and all(job is jobs[0] for i, job in enumerate(expanded) if i != 2)
    assert all(f.metadata["picture_evidence_exact"] for f in frames)
    traditional, _ = build_adaptive_analysis_plan(frames, local_change_enabled=False)
    assert [f.frame_index for f in traditional] == [0, 4, 8]


def test_unresolved_reference_cannot_silently_inherit_previous_verdict(tmp_path):
    frames = frames_for(tmp_path, "AB")
    frames[1].metadata["cached_from_frame_id"] = frames[1].frame_id
    with pytest.raises(RuntimeError, match="Missing picture evidence"):
        services._expand_cached_frame_results(frames, frames[:1], [PictureJob()])


@pytest.mark.parametrize("first,expected", [
    ({"events": []}, 1),
    ({"events": [], "review_required": True}, 2),
    ({"events": [{"category": "weapon_threat", "confidence": .95, "evidence": "课堂中的明确威胁"}]}, 2),
    ({}, 2),
    ({"events": [None]}, 2),
])
def test_static_reuse_needs_explicit_clear_and_preserves_window_audit(tmp_path, monkeypatch, first, expected):
    frames = frames_for(tmp_path, "A" * 8)
    build_adaptive_analysis_plan(frames)
    windows = build_clip_windows(frames, max_window_ms=1000, overlap_ms=0)
    calls = []

    def respond(config, payload):
        calls.append(payload)
        return first if len(calls) == 1 else {"events": []}

    monkeypatch.setattr(clip, "_post_json", respond)
    risks, audit = clip.moderate_clip_windows(frames, windows, clip.ClipModerationConfig())
    assert len(calls) == expected
    assert [row["window_id"] for row in audit] == [w["window_id"] for w in windows]
    assert all(len(payload["frames"]) == 1 for payload in calls)
    if expected == 1:
        assert audit[1]["reused_from_window_id"] == windows[0]["window_id"]
        assert audit[1]["request_frame_count"] == 0
    elif first.get("events") and first["events"][0]:
        assert risks[0].category == "content.graphic_violence"
    else:
        assert audit[0]["status"] == "failed"


def test_intervening_change_never_uses_static_clip_shortcut(tmp_path, monkeypatch):
    frames = frames_for(tmp_path, "AABAAAAA")
    build_adaptive_analysis_plan(frames)
    calls = []
    monkeypatch.setattr(clip, "_post_json", lambda config, body: calls.append(body) or {"events": []})
    _, audit = clip.moderate_clip_windows(frames, build_clip_windows(frames), clip.ClipModerationConfig(max_frames=2))
    assert len(calls[0]["frames"]) == 2
    assert audit[0]["identical_sample_count"] == 0


def test_text_only_keeps_ocr_and_skips_clip_and_tracking(tmp_path, monkeypatch):
    import video.pipeline as pipeline

    source = tmp_path / "input"
    source.mkdir()
    frames_for(source, "AAAA")
    options = []

    def analyze(frames, **kwargs):
        options.append(kwargs["options"])
        return [PictureJob(source=SourceSpec(uri=frame.image_uri), policy_result=PicturePolicyResult(
            decision=DecisionType.REVIEW, reason_codes=["OCR_REDACTION_PENDING"])) for frame in frames]

    monkeypatch.setattr(pipeline, "analyze_frames", analyze)
    monkeypatch.setattr(pipeline, "moderate_clip_windows", lambda *a, **k: pytest.fail("unexpected clip call"))
    monkeypatch.setattr(pipeline, "enrich_with_sam3_video_tracking", lambda *a, **k: pytest.fail("unexpected SAM call"))
    settings = Settings(_env_file=None, work_dir=tmp_path/"work", storage_base_path=tmp_path/"storage", frame_stride=1)
    app = VideoCompliancePipeline(settings)
    result = app.execute(str(source), operator_selection={}, options={"detection_profile": "text_only"})
    assert not result.error and result.policy_result.decision == VideoDecisionType.REVIEW
    assert result.governance_result.requires_review
    assert options[0]["enable_text_privacy_detection"] and options[0]["enable_text_content_detection"]
    assert not options[0]["enable_visual_safety_detection"] and not options[0]["enable_visual_sensitive_object_detection"]
    quality = json.loads((app.output_dir/"quality_report.json").read_text())
    assert quality["detection_profile"] == "text_only" and quality["clip_window_count"] == 0


def test_ocr_spans_respect_gaps_and_original_redaction_approval(tmp_path):
    frames = frames_for(tmp_path, "AAAA")
    jobs = [PictureJob(source=SourceSpec(uri=f.image_uri)) for f in frames]
    for index in (0, 2, 3):
        jobs[index].findings = [PictureFinding(finding_type=FindingType.TEXT_PII, category="phone_number",
            text_span="123456", score=.98, region=RegionMask(bbox=BBox(x=30, y=20, w=55, h=23)),
            metadata={"ocr_contract": "ocr_original_instances_v1", "ocr_redaction_approved": index != 3})]
    risks = aggregate_risks(build_frame_risks(frames, jobs))
    enrich_risk_tracks(risks, frames)
    assert [(r.span.start_ms, r.span.end_ms) for r in risks] == [(0, 250), (500, 750), (750, 1000)]
    assert [r.eligible_for_redaction for r in risks] == [True, True, False]
    assert all(not r.metadata["tracking"]["interpolated_bbox_series"] for r in risks)


def test_native_pts_are_kept_only_with_complete_monotonic_decode_log():
    header = "[Parsed_showinfo_1 @ 0xabc] config in time_base: 1/15360, frame_rate: 30/1"
    log = "\n".join([header] + [
        f"[Parsed_showinfo_1 @ 0xabc] n: {index} pts: {pts} pts_time:0"
        for index, pts in enumerate((1536, 4096, 11264))
    ])
    assert services._decoded_timeline(log, 3, 1100) == (
        [0, 167, 633], [1536, 4096, 11264], "1/15360")
    for invalid in ("", log.replace("n: 1", "n: 2"), log.replace("4096", "1536"), log.replace("/15360", "/0")):
        assert services._decoded_timeline(invalid, 3, 1100) is None
    assert services._decoded_timeline(log, 4, 1100) is None


def test_variable_rate_coverage_uses_previous_sample_before_gap(tmp_path):
    frames = frames_for(tmp_path, "AAAAAA")
    for frame, pts in zip(frames, (0, 167, 633, 867, 1100, 1600)):
        frame.pts_ms = pts
    selected, report = build_adaptive_analysis_plan(frames, max_gap_ms=1000)
    assert [frame.pts_ms for frame in selected] == [0, 867, 1600]
    assert report["max_observed_analysis_gap_ms"] <= 1000


def test_reused_decision_keeps_moving_pixels_when_rendering(tmp_path, monkeypatch):
    frames = frames_for(tmp_path, "AB")
    frames[1].metadata["picture_evidence_exact"] = False
    seq = services.SequenceBundle("video_container", frames, [250, 250], 2, 500)
    job = PictureJob(source=SourceSpec(uri=frames[0].image_uri), compliant_image_uri=frames[0].image_uri)
    paths = []

    def compose(inputs, durations, target, *args):
        paths.extend(inputs)
        return True

    monkeypatch.setattr(services, "compose_video_container", compose)
    services.render_sequence_outputs(seq, [job, job], tmp_path / "out", VideoDecisionType.PASS_REDACTED,
                                     render_preview=False)
    assert paths == [frame.image_uri for frame in frames]


@pytest.mark.parametrize("offset,ready", [(2, True), (60, False)])
def test_match_supports_primary_region_without_discarding_disagreement(tmp_path, offset, ready):
    from video.domain.models import TimeSpan, VideoRiskAnnotation

    frame = frames_for(tmp_path, "A")[0]
    frame.metadata["picture_evidence_exact"] = True
    risk = VideoRiskAnnotation(source_modality="visual", category="privacy.face", frame_ids=[frame.frame_id],
        span=TimeSpan(start_ms=0, end_ms=250), metadata={"tracking_backend": "sam3_video_tracker"},
        regions=[{"frame_id": frame.frame_id, "bbox": {"x": x, "y": 10, "w": 40, "h": 30},
                  "confidence": .95, "source": name}
                 for x, name in [(20, "specialist"), (20+offset, "sam3_video_tracker")]])
    enrich_risk_tracks([risk], [frame])
    assert len(risk.regions) == 2
    track = risk.metadata["tracking"]
    assert track["redaction_ready"] is ready
    assert len(track["bbox_series"]) == (1 if ready else 2)
    if ready:
        assert track["bbox_series"][0]["source"] == "specialist"
    else:
        assert "duplicate_sam3_points_same_frame" in track["quality_flags"]


def test_audio_phone_uses_mute_and_never_creates_a_picture_box():
    from video.application.action_planner import build_action_plan
    from video.application.policy import evaluate_policy
    from video.domain.models import TaskContext, TimeSpan, VideoRiskAnnotation

    risk = VideoRiskAnnotation(source_modality="audio", category="privacy.phone",
                               span=TimeSpan(start_ms=250, end_ms=1500), audio_segment={"index": 1})
    ctx = TaskContext()
    plan = build_action_plan([risk], evaluate_policy([risk], ctx), ctx)
    assert [(op.modality, op.operation, op.regions) for op in plan.operations] == [("audio", "mute", [])]


@pytest.mark.parametrize("positions", [(2, 3), (0, 1, 4, 5)])
def test_static_code_on_one_slide_does_not_spread_to_unrelated_slides(tmp_path, positions):
    from video.application.sam3_video_tracker import Sam3VideoTrackerConfig, enrich_with_sam3_video_tracking
    from video.domain.models import TimeSpan, VideoRiskAnnotation

    frames = frames_for(tmp_path, "AABBAA")
    build_adaptive_analysis_plan(frames)
    for frame in frames:
        frame.metadata["picture_evidence_exact"] = True
    ids = [frames[index].frame_id for index in positions]
    risk = VideoRiskAnnotation(source_modality="visual", category="privacy.qr_code", frame_ids=ids,
        span=TimeSpan(start_ms=250 * positions[0], end_ms=250 * (positions[-1] + 1)),
        regions=[{"frame_id": f, "bbox": {"x": 40, "y": 30, "w": 42, "h": 42}} for f in ids])
    report = enrich_with_sam3_video_tracking([risk], frames, Sam3VideoTrackerConfig(fail_on_error=True))
    assert report["covered_without_tracking"] == 1 and not report["applied"]
    enrich_risk_tracks([risk], frames)
    assert [p["frame_id"] for p in risk.metadata["tracking"]["redaction_series"]] == ids


def test_repeated_picture_job_keeps_separate_occurrences_on_either_side_of_clean_frame():
    from video.domain.models import TimeSpan, VideoRiskAnnotation

    instances = [
        VideoRiskAnnotation(
            source_modality="visual", category="privacy.qr_code", frame_ids=[str(i)],
            span=TimeSpan(start_ms=i * 250, end_ms=(i + 1) * 250),
            regions=[{"frame_id": str(i), "bbox": {"x": 40, "y": 30, "w": 42, "h": 42}}],
            metadata={"picture_job_id": "reused-slide"},
        )
        for i in (0, 1, 3, 4)
    ]
    assert [r.frame_ids for r in aggregate_risks(instances)] == [["0", "1"], ["3", "4"]]


def test_copy_fallback_is_not_a_redacted_track(tmp_path, monkeypatch):
    from audio.models.schemas import Decision as AudioDecision

    audio = tmp_path / "speech.wav"
    audio.write_bytes(b"original")
    settings = services.get_audio_settings().model_copy(update={"audio_execution_route": "api"})
    monkeypatch.setattr(services, "get_audio_settings", lambda: settings)

    def review(executor, *args, **kwargs):
        executor.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = executor.output_dir / "31_redacted_audio_manifest.jsonl"
        manifest.write_text(json.dumps({"render_strategy": "copy", "redacted_audio_path": str(audio)}) + "\n")
        return {"decision": "review"}

    monkeypatch.setattr(services.AudioTextApiBridgeExecutor, "execute", review)
    decision, _, rendered = services.run_audio_sidecar(str(audio), tmp_path / "sidecar")
    assert decision == AudioDecision.REVIEW
    assert rendered is None


def test_non_static_clip_with_equal_endpoints_is_not_reused(tmp_path, monkeypatch):
    frames = frames_for(tmp_path, "AAAAABAA")
    build_adaptive_analysis_plan(frames)
    calls = []
    monkeypatch.setattr(clip, "_post_json", lambda config, body: calls.append(body) or {"events": []})
    windows = build_clip_windows(frames, max_window_ms=1000, overlap_ms=0)
    _, audit = clip.moderate_clip_windows(frames, windows, clip.ClipModerationConfig(max_frames=2))
    assert len(calls) == 2 and audit[1]["request_frame_count"] == 2


@pytest.mark.parametrize("enabled,render,expected", [(True, True, True), (True, False, False), (False, True, False)])
def test_audio_review_and_opt_in_redaction_reach_video_policy(tmp_path, monkeypatch, enabled, render, expected):
    from audio.models.schemas import Decision as AudioDecision
    from video import pipeline
    from video.application.media_observation import MediaObservation
    from video.application.operator_selection import resolve_operator_selection
    from video.application.policy import evaluate_policy
    from video.domain.models import TaskContext

    audio = tmp_path / "speech.wav"
    audio.write_bytes(b"fixture")
    captured = {}

    def sidecar(path, output, config_overrides):
        captured.update(config_overrides)
        return AudioDecision.REVIEW, output, None

    monkeypatch.setattr(pipeline, "run_audio_sidecar", sidecar)
    monkeypatch.setattr(pipeline, "resolve_sidecar_audio", lambda *args, **kw: str(audio))
    settings = Settings(_env_file=None, work_dir=tmp_path/"work", storage_base_path=tmp_path/"storage")
    app = VideoCompliancePipeline(settings)
    branch = app._run_audio_branch(str(audio), "frame_directory",
        {"audio_redaction_enabled": enabled, "render_redacted_asset": render},
        resolve_operator_selection(None), "dataset", MediaObservation())
    assert captured["audio_redaction_enabled"] is expected
    assert branch.render_audio_path is None and branch.asset_metadata["audio_render_source"] == "withheld"
    policy = services.aggregate_policy([], "default_cn_enterprise", branch.decision)
    assert policy.decision == VideoDecisionType.REVIEW and policy.reason_codes == ["AUDIO_REVIEW"]
    result = evaluate_policy([], TaskContext(), upstream_reviews=tuple(policy.reason_codes))
    assert result.requires_review and not result.allow_original_for_annotation
