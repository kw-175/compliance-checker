from __future__ import annotations

import json
from pathlib import Path

import pytest

from video.application import delivery_snapshot
from video.application import services
from video.application.media_observation import MediaObservation
from video.application.picture_api_client import PictureApiObservation
from video.application.services import SequenceBundle
from video.config.settings import Settings
from video.domain.enums import VideoJobStatus
from video.domain.models import FrameReference, VideoAsset, VideoJob
from video.models.schemas import CheckRequest, TaskStatus
from video.pipeline import VideoCompliancePipeline


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        work_dir=tmp_path / "work",
        storage_base_path=tmp_path / "storage",
        max_workers=1,
        clip_moderation_enabled=False,
        sam3_video_tracking_enabled=False,
    )


def test_delivery_snapshot_persists_atomically_and_sanitizes_observers(tmp_path: Path) -> None:
    artifact = tmp_path / "analysis_frame_plan.json"
    artifact.write_text("{}", encoding="utf-8")
    media = MediaObservation()
    media.set_source_kind("video_container")
    picture = PictureApiObservation()
    snapshot = delivery_snapshot.build_delivery_snapshot(
        tmp_path,
        pipeline_status=VideoJobStatus.FAILED,
        delivery_status="partial",
        current_stage="picture",
        branch_status={"preprocess": "completed", "picture": "failed"},
        failure_reasons=[{"code": "picture_failed", "stage": "picture", "error_type": "RuntimeError", "payload": "secret"}],
        media_observation=media.snapshot(),
        picture_observation=picture.snapshot(),
    )
    path = delivery_snapshot.persist_delivery_snapshot(tmp_path, snapshot)

    assert path == tmp_path / "phase0_delivery_snapshot.json"
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "video.phase0_delivery.v1"
    assert loaded["delivery_status"] == "partial"
    assert loaded["pipeline_status"] == "failed"
    assert loaded["evidence_refs"] == [{"name": "analysis_frame_plan.json", "present": True}]
    assert loaded["failure_reasons"] == [{
        "code": "picture_failed",
        "stage": "picture",
        "error_type": "RuntimeError",
    }]
    serialized = json.dumps(loaded, ensure_ascii=False)
    assert "payload" not in serialized
    assert "traceback" not in serialized
    assert "secret" not in serialized
    assert not list(tmp_path.glob(".phase0_delivery_snapshot.json.*.tmp"))


def test_pipeline_preprocess_failure_keeps_asset_error_and_snapshot(tmp_path: Path) -> None:
    pipeline = VideoCompliancePipeline(settings=_settings(tmp_path))
    missing = tmp_path / "does-not-exist.mp4"
    result = pipeline.execute(str(missing))

    assert result.status == VideoJobStatus.FAILED
    assert result.asset is not None
    assert result.asset.original_uri == str(missing)
    assert result.error and "Input path not found" in result.error
    assert result.error_detail == "FileNotFoundError"
    path = pipeline.output_dir / "phase0_delivery_snapshot.json"
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    assert snapshot["delivery_status"] == "failed"
    assert snapshot["branch_status"]["preprocess"] == "failed"
    assert snapshot["failure_reasons"][0]["stage"] == "preprocess"
    assert result.asset.metadata["phase0_delivery"]["delivery_status"] == "failed"


def test_pipeline_picture_failure_is_partial_and_does_not_fabricate_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "input.mp4"
    source.write_bytes(b"fake")
    frame = FrameReference(frame_id="frame_1", frame_index=0, pts_ms=0, image_uri="/tmp/frame.png")
    sequence = SequenceBundle("frame_directory", [frame], [250], 1, 250)
    pipeline = VideoCompliancePipeline(settings=_settings(tmp_path))
    monkeypatch.setattr("video.pipeline.prepare_input_source", lambda input_path, output_dir: str(source))
    monkeypatch.setattr("video.pipeline.load_sequence", lambda *args, **kwargs: sequence)
    monkeypatch.setattr("video.pipeline.detect_scene_windows", lambda *args, **kwargs: [])
    monkeypatch.setattr("video.pipeline.build_clip_windows", lambda *args, **kwargs: [])
    monkeypatch.setattr("video.pipeline.build_adaptive_analysis_plan", lambda *args, **kwargs: ([frame], {"enabled": True}))

    def fail_picture(*args: object, **kwargs: object) -> list[object]:
        raise RuntimeError("picture branch failed")

    monkeypatch.setattr("video.pipeline.analyze_frames", fail_picture)
    result = pipeline.execute(str(source))

    assert result.status == VideoJobStatus.FAILED
    assert result.error == "picture branch failed"
    assert result.asset is not None
    snapshot = json.loads((pipeline.output_dir / "phase0_delivery_snapshot.json").read_text(encoding="utf-8"))
    assert snapshot["delivery_status"] == "partial"
    assert snapshot["branch_status"]["picture"] == "failed"
    assert {item["name"] for item in snapshot["evidence_refs"]} >= {
        "analysis_frame_plan.json",
        "scene_manifest.jsonl",
        "clip_windows.jsonl",
    }
    assert not (pipeline.output_dir / "quality_report.json").exists()
    assert not (pipeline.output_dir / "report.json").exists()


def test_pipeline_policy_failure_is_attributed_to_policy_stage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "input.mp4"
    source.write_bytes(b"fake")
    frame = FrameReference(frame_id="frame_1", frame_index=0, pts_ms=0, image_uri="/tmp/frame.png")
    sequence = SequenceBundle("frame_directory", [frame], [250], 1, 250)
    pipeline = VideoCompliancePipeline(settings=_settings(tmp_path))
    monkeypatch.setattr("video.pipeline.prepare_input_source", lambda input_path, output_dir: str(source))
    monkeypatch.setattr("video.pipeline.load_sequence", lambda *args, **kwargs: sequence)
    monkeypatch.setattr("video.pipeline.detect_scene_windows", lambda *args, **kwargs: [])
    monkeypatch.setattr("video.pipeline.build_clip_windows", lambda *args, **kwargs: [])
    monkeypatch.setattr("video.pipeline.build_adaptive_analysis_plan", lambda *args, **kwargs: ([frame], {"enabled": True}))
    monkeypatch.setattr("video.pipeline.analyze_frames", lambda *args, **kwargs: [])

    def fail_policy(*args: object, **kwargs: object) -> object:
        raise RuntimeError("policy branch failed")

    monkeypatch.setattr("video.pipeline.evaluate_policy", fail_policy)
    result = pipeline.execute(str(source))

    assert result.status == VideoJobStatus.FAILED
    assert result.error == "policy branch failed"
    snapshot = json.loads((pipeline.output_dir / "phase0_delivery_snapshot.json").read_text(encoding="utf-8"))
    assert snapshot["current_stage"] == "policy"
    assert snapshot["branch_status"]["policy"] == "failed"
    assert snapshot["failure_reasons"][-1]["stage"] == "policy"


def test_tolerated_audio_and_dropped_statuses_are_partial_and_complete(tmp_path: Path) -> None:
    partial = delivery_snapshot.build_delivery_snapshot(
        tmp_path,
        pipeline_status=VideoJobStatus.DONE,
        delivery_status="partial",
        current_stage="completed",
        branch_status={"audio": "partial"},
        failure_reasons=[{"code": "audio_sidecar_failed", "stage": "audio", "error_type": "RuntimeError"}],
    )
    complete = delivery_snapshot.build_delivery_snapshot(
        tmp_path,
        pipeline_status=VideoJobStatus.DROPPED,
        delivery_status="complete",
        current_stage="completed",
        branch_status={"policy": "completed"},
    )
    assert partial["pipeline_status"] == "done"
    assert partial["delivery_status"] == "partial"
    assert partial["branch_status"]["audio"] == "partial"
    assert complete["pipeline_status"] == "dropped"
    assert complete["delivery_status"] == "complete"


def test_pipeline_error_survives_snapshot_persist_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pipeline = VideoCompliancePipeline(settings=_settings(tmp_path))
    monkeypatch.setattr("video.pipeline.persist_delivery_snapshot", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")))
    result = pipeline.execute(str(tmp_path / "missing.mp4"))
    assert result.status == VideoJobStatus.FAILED
    assert result.error and "Input path not found" in result.error
    assert result.asset is not None
    metadata = result.asset.metadata["phase0_delivery"]
    assert metadata["snapshot_write_status"] == "failed"
    assert "snapshot_uri" not in metadata


def test_server_preserves_failed_result_when_optional_dependency_is_available(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    try:
        import video.server as server
    except RuntimeError as exc:
        if "python-multipart" in str(exc):
            pytest.skip("python-multipart is not installed in this test environment")
        raise

    class FakePipeline:
        def __init__(self, settings: object) -> None:
            del settings

        def execute(self, **kwargs: object) -> VideoJob:
            del kwargs
            return VideoJob(status=VideoJobStatus.FAILED, error="kept failure", error_detail="RuntimeError")

    from common.task_runtime import TaskRuntime
    from common.task_store import TaskStore

    monkeypatch.setattr(server, "VideoCompliancePipeline", FakePipeline)
    monkeypatch.setattr(server, "get_settings", lambda: _settings(tmp_path))
    runtime = TaskRuntime(TaskStore(tmp_path / "tasks.sqlite3", "video"), server._run_pipeline)
    monkeypatch.setattr(server.app.state, "task_runtime", runtime, raising=False)
    server._enqueue("task_1", CheckRequest(input_path="/tmp/input.mp4"))
    runtime._execute(runtime.store.claim(runtime.owner))
    task = server._load_task("task_1")

    assert task.status == TaskStatus.FAILED
    assert task.stage == "failed"
    assert task.result is not None
    assert task.error == "kept failure"
    assert task.error_info["error_type"] == "RuntimeError"
    assert task.error_info["code"] == "VIDEO_PIPELINE_FAILED"
