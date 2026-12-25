"""音频侧路、片段审核与逐帧检测并行执行的回归测试（不依赖真实模型服务）。"""
from __future__ import annotations

import json
import subprocess
import threading
import wave
import uuid
from pathlib import Path

import pytest
from PIL import Image

import video.pipeline as video_pipeline
from audio.models.schemas import Decision as AudioDecision
from video.config.settings import Settings
from video.domain.enums import VideoJobStatus
from video.domain.models import TimeSpan, VideoRiskAnnotation
from video.pipeline import VideoCompliancePipeline

_WAIT_SECONDS = 5.0


def _case_dir(tmp_path: Path) -> Path:
    base = tmp_path / f"case_{uuid.uuid4().hex[:8]}"
    frame_dir = base / "sequence"
    frame_dir.mkdir(parents=True)
    for index in range(3):
        Image.new("RGB", (32, 24), (40 * index, 80, 160)).save(frame_dir / f"frame_{index:03d}.png")
    return base


def _settings(base: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "work_dir": base / "video_work",
        "storage_base_path": base / "video_storage",
        "max_workers": 1,
        "clip_moderation_enabled": True,
        "sam3_video_tracking_enabled": False,
        "enable_audio_sidecar": True,
    }
    values.update(overrides)
    return Settings(**values)


def _install_fakes(monkeypatch: pytest.MonkeyPatch, *, frame_waits_for: list[threading.Event], audio_hook=None, clip_hook=None):
    """frame detection 必须等到给定事件（由后台分支触发）才返回；串行实现下会等到超时。"""
    observed = {"frame_saw_branches": False}

    def fake_analyze_frames(frames, *args, **kwargs):
        observed["frame_saw_branches"] = all(event.wait(_WAIT_SECONDS) for event in frame_waits_for)
        return [_frame_job() for _ in frames]

    def fake_resolve_sidecar_audio(prepared_source, options, enabled, sidecar_extensions):
        return str(Path(prepared_source) / "fake_audio.wav")

    def fake_run_audio_sidecar(audio_path, work_dir, config_overrides=None):
        if audio_hook is not None:
            audio_hook()
        work_dir.mkdir(parents=True, exist_ok=True)
        return AudioDecision.ALLOW, work_dir, None

    def fake_moderate_clip_windows(frames, clip_windows, config, asset_id="", operator_selection=None):
        if clip_hook is not None:
            clip_hook()
        return [
            VideoRiskAnnotation(
                asset_id=asset_id,
                source_modality="video_clip",
                category="content.graphic_violence",
                operator_id="VVIS_CSA_003",
                source_operator_id="CSA_003",
                target_type="content.graphic_violence",
                severity="critical",
                confidence=0.93,
                span=TimeSpan(start_ms=0, end_ms=300),
                frame_ids=[frames[0].frame_id],
                provider="fake_clip_moderator",
                reason_codes=["CLIP_CSA_003"],
            )
        ], [{"window_id": "clip_0001", "status": "completed", "event_count": 1}]

    monkeypatch.setattr(video_pipeline, "analyze_frames", fake_analyze_frames)
    monkeypatch.setattr(video_pipeline, "resolve_sidecar_audio", fake_resolve_sidecar_audio)
    monkeypatch.setattr(video_pipeline, "run_audio_sidecar", fake_run_audio_sidecar)
    monkeypatch.setattr(video_pipeline, "moderate_clip_windows", fake_moderate_clip_windows)
    monkeypatch.setattr(video_pipeline, "build_audio_risks", lambda *args, **kwargs: [])
    return observed


def _frame_job():
    from picture.domain.enums import DecisionType, JobStatus, RouteType
    from picture.domain.models import PictureJob, PicturePolicyResult, SourceSpec

    return PictureJob(
        tenant_id="test-tenant",
        source=SourceSpec(uri="frame.png", mime_type="image/png"),
        profile="default_cn_enterprise",
        status=JobStatus.DONE,
        route=RouteType.UNIFIED,
        policy_result=PicturePolicyResult(decision=DecisionType.PASS_RAW, reason_codes=[]),
    )


def test_audio_and_clip_branches_overlap_frame_detection(tmp_path, monkeypatch):
    audio_started = threading.Event()
    clip_started = threading.Event()
    observed = _install_fakes(
        monkeypatch,
        frame_waits_for=[audio_started, clip_started],
        audio_hook=audio_started.set,
        clip_hook=clip_started.set,
    )
    base = _case_dir(tmp_path)
    pipeline = VideoCompliancePipeline(settings=_settings(base))

    job = pipeline.execute(str(base / "sequence"), tenant_id="test-tenant")

    assert job.status == VideoJobStatus.DONE, job.error
    assert observed["frame_saw_branches"], "audio/clip branches did not run while frame detection was in progress"
    for key in ("frame_detect", "audio_pipeline", "clip_moderation", "sam3_video_tracking"):
        assert key in job.step_latencies
    assert job.provider_versions.get("audio_pipeline") == "AudioTextApiBridge"
    assert job.provider_versions.get("clip_moderator") == "qwen_video_action_recognition"
    assert any(risk.source_modality == "video_clip" for risk in job.risk_annotations)


def test_parallel_branches_disabled_runs_serially(tmp_path, monkeypatch):
    order: list[str] = []
    observed = _install_fakes(
        monkeypatch,
        frame_waits_for=[],
        audio_hook=lambda: order.append("audio"),
        clip_hook=lambda: order.append("clip"),
    )
    original = video_pipeline.analyze_frames

    def recording_analyze(frames, *args, **kwargs):
        order.append("frames")
        return original(frames, *args, **kwargs)

    monkeypatch.setattr(video_pipeline, "analyze_frames", recording_analyze)
    base = _case_dir(tmp_path)
    pipeline = VideoCompliancePipeline(settings=_settings(base, parallel_branches=False))

    job = pipeline.execute(str(base / "sequence"), tenant_id="test-tenant")

    assert job.status == VideoJobStatus.DONE, job.error
    assert order == ["frames", "audio", "clip"]
    assert observed["frame_saw_branches"] is True  # no events to wait for


def test_audio_failure_with_fail_on_audio_error_fails_job_at_audio_stage(tmp_path, monkeypatch):
    def boom() -> None:
        raise RuntimeError("audio backend down")

    _install_fakes(monkeypatch, frame_waits_for=[], audio_hook=boom)
    base = _case_dir(tmp_path)
    pipeline = VideoCompliancePipeline(settings=_settings(base, fail_on_audio_error=True))

    job = pipeline.execute(str(base / "sequence"), tenant_id="test-tenant")

    assert job.status == VideoJobStatus.FAILED
    assert "audio backend down" in str(job.error)
    assert job.asset.audio_uri and job.asset.audio_uri.endswith("fake_audio.wav")  # 与串行实现一致：失败前已记录音频来源
    snapshot = (pipeline.output_dir / "phase0_delivery_snapshot.json").read_text(encoding="utf-8")
    assert '"audio_sidecar_failed"' in snapshot
    assert '"pipeline_stage_failed"' in snapshot


def test_audio_failure_without_fail_flag_is_partial(tmp_path, monkeypatch):
    def boom() -> None:
        raise RuntimeError("audio backend down")

    _install_fakes(monkeypatch, frame_waits_for=[], audio_hook=boom)
    base = _case_dir(tmp_path)
    pipeline = VideoCompliancePipeline(settings=_settings(base))

    job = pipeline.execute(str(base / "sequence"), tenant_id="test-tenant")

    assert job.status == VideoJobStatus.DONE, job.error
    assert job.asset.metadata.get("audio_error") == "sidecar_processing_failed"
    assert "audio_pipeline" in job.step_latencies


def test_frame_detection_failure_does_not_wait_for_branches(tmp_path, monkeypatch):
    release = threading.Event()
    _install_fakes(monkeypatch, frame_waits_for=[], audio_hook=lambda: release.wait(_WAIT_SECONDS))

    def failing_analyze(frames, *args, **kwargs):
        raise RuntimeError("picture api down")

    monkeypatch.setattr(video_pipeline, "analyze_frames", failing_analyze)
    base = _case_dir(tmp_path)
    pipeline = VideoCompliancePipeline(settings=_settings(base))
    finished = threading.Event()
    result: dict[str, object] = {}

    def _run() -> None:
        result["job"] = pipeline.execute(str(base / "sequence"), tenant_id="test-tenant")
        finished.set()

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    try:
        assert finished.wait(_WAIT_SECONDS / 2), "execute() blocked on in-flight audio branch after frame failure"
    finally:
        release.set()
        worker.join(_WAIT_SECONDS)
    job = result["job"]
    assert job.status == VideoJobStatus.FAILED
    assert "picture api down" in str(job.error)


def test_missing_audio_evidence_requires_review_even_with_clean_frames(tmp_path, monkeypatch):
    def fail_audio():
        raise RuntimeError("ASR transcript unavailable")

    _install_fakes(monkeypatch, frame_waits_for=[], audio_hook=fail_audio)
    monkeypatch.setattr(video_pipeline, "moderate_clip_windows", lambda frames, windows, *a, **kw:
                        ([], [{"status": "completed"} for window in windows]))
    base = _case_dir(tmp_path)
    pipeline = VideoCompliancePipeline(_settings(base))
    job = pipeline.execute(str(base / "sequence"))

    output = json.loads((pipeline.output_dir / "compliance_output.json").read_text())
    assert job.asset.metadata["phase0_delivery"]["delivery_status"] == "partial"
    assert output["trust_level"] == "partial"
    assert "音频" in output["degrade_summary"]
    assert output["decision"] == "review"
    assert job.policy_result.decision.value == "review"
    assert job.governance_result.requires_review
    assert not job.governance_result.allow_original_for_annotation
    assert (pipeline.output_dir / "review_queue.jsonl").read_text().strip()


@pytest.mark.parametrize("track", ["absent", "silent", "nonzero", "failed"])
def test_native_audio_coverage_and_single_probe(tmp_path, monkeypatch, track):
    from video.application import services

    base = _case_dir(tmp_path)
    source = base / "source.mp4"
    source.write_bytes(b"test")
    calls = []
    _install_fakes(monkeypatch, frame_waits_for=[], audio_hook=lambda: calls.append("asr"))
    monkeypatch.setattr(video_pipeline, "resolve_sidecar_audio", lambda *a, **kw: None)
    monkeypatch.setattr(video_pipeline, "moderate_clip_windows", lambda frames, windows, *a, **kw:
                        ([], [{"status": "completed"} for window in windows]))

    def decode(command, **kwargs):
        if "-show_streams" in command:
            calls.append("probe")
            streams = [{"codec_type": "video", "width": 32, "avg_frame_rate": "4/1"}]
            if track != "absent":
                streams.append({"codec_type": "audio"})
            payload = {"streams": streams, "format": {"duration": "0.25"}}
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps(payload))
        target = Path(command[-1])
        Image.new("RGB", (32, 24)).save(str(target).replace("%05d", "00001"))
        return True

    def extract(path, output_dir, **kwargs):
        calls.append("extract")
        if track == "failed":
            return None
        wav = base / "track.wav"
        with wave.open(str(wav), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes(bytes(70000) + bytes([int(track == "nonzero"), 0]))
        return str(wav)

    monkeypatch.setattr(services, "run_command", decode)
    monkeypatch.setattr(video_pipeline, "extract_audio_track", extract)
    pipeline = VideoCompliancePipeline(_settings(base))
    job = pipeline.execute(str(source))
    assert job.status == VideoJobStatus.DONE, job.error
    assert job.asset.metadata["width"] == 32
    assert job.route.value == job.segments[0].route.value == "unified"
    assert calls.count("probe") == 1
    assert calls.count("extract") == int(track != "absent")
    assert calls.count("asr") == int(track == "nonzero")
    snapshot = job.asset.metadata["phase0_delivery"]
    output = json.loads((pipeline.output_dir / "compliance_output.json").read_text())
    if track == "failed":
        assert snapshot["delivery_status"] == output["trust_level"] == "partial"
    else:
        assert snapshot["delivery_status"] == "complete"
        assert output["trust_level"] == "full"
    if track == "silent":
        assert job.asset.metadata["audio_skip_reason"] == "silent_pcm"
        assert snapshot["branch_status"]["audio"] == "skipped"


def test_scene_and_sampling_share_one_thumbnail_per_frame(tmp_path, monkeypatch):
    from video.application import scene_sampling

    base = _case_dir(tmp_path)
    _install_fakes(monkeypatch, frame_waits_for=[])
    original = scene_sampling._thumbnail_vector
    reads = []

    def thumbnail(path):
        reads.append(path)
        return original(path)

    monkeypatch.setattr(scene_sampling, "_thumbnail_vector", thumbnail)
    pipeline = VideoCompliancePipeline(_settings(base, frame_stride=1))
    job = pipeline.execute(str(base / "sequence"))
    assert job.status == VideoJobStatus.DONE, job.error
    assert len(reads) == len(set(reads)) == len(job.frames) == 3


def test_partial_sam_request_is_reported_even_if_other_tracks_succeeded(tmp_path, monkeypatch):
    _install_fakes(monkeypatch, frame_waits_for=[])
    base = _case_dir(tmp_path)
    pipeline = VideoCompliancePipeline(_settings(base))
    monkeypatch.setattr(pipeline, "_sam3_video_tracking_report", lambda *args: {
        "enabled": True, "applied": True, "failed_request_count": 1,
    })
    job = pipeline.execute(str(base / "sequence"))
    assert job.asset.metadata["phase0_delivery"]["branch_status"]["sam"] == "partial"
    output = json.loads((pipeline.output_dir / "compliance_output.json").read_text())
    assert output["trust_level"] == "degraded"
    assert "SAM3" in output["degrade_summary"]


def test_silence_check_rejects_empty_truncated_and_unreadable_wav(tmp_path):
    from video.application.services import is_silent_native_audio

    path = tmp_path / "zero.wav"
    assert not is_silent_native_audio(str(path))
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
    assert not is_silent_native_audio(str(path))
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes(256))
    path.write_bytes(path.read_bytes()[:-2])
    assert not is_silent_native_audio(str(path))
