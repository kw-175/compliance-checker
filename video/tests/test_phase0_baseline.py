from __future__ import annotations

from picture.domain.models import PictureJob, SourceSpec

from video.application.quality import build_quality_report
from video.application.services import SequenceBundle
from video.domain.models import FrameReference


def _report(frames: list[FrameReference], *, clip_audits: list[dict[str, object]] | None = None) -> dict[str, object]:
    sequence = SequenceBundle(
        source_kind="frame_directory",
        frames=frames,
        frame_durations_ms=[250 for _ in frames],
        total_input_frames=len(frames),
        total_duration_ms=max(250, len(frames) * 250),
    )
    jobs = [PictureJob(source=SourceSpec(uri=frame.image_uri)) for frame in frames[:1]]
    return build_quality_report(
        sequence,
        jobs,
        [],
        [],
        [{"window_id": "clip_1"}],
        clip_audits or [{"window_id": "clip_1", "status": "completed"}],
        clip_moderation_enabled=True,
        analysis_plan={"enabled": True},
    )


def test_phase0_baseline_preserves_legacy_fields_and_marks_observable_counts() -> None:
    frames = [
        FrameReference(
            frame_id="frame_a",
            frame_index=0,
            pts_ms=0,
            image_uri="/tmp/frame_a.png",
            metadata={"analysis_selected": True, "picture_api_submitted": True},
        ),
        FrameReference(
            frame_id="frame_b",
            frame_index=1,
            pts_ms=250,
            image_uri="/tmp/frame_b.png",
            metadata={"analysis_selected": True, "picture_api_submitted": False},
        ),
        FrameReference(
            frame_id="frame_c",
            frame_index=2,
            pts_ms=500,
            image_uri="/tmp/frame_c.png",
            metadata={"analysis_selected": False, "picture_api_submitted": False},
        ),
    ]

    report = _report(frames)
    baseline = report["phase0_baseline"]
    accounting = baseline["frame_accounting"]

    assert report["sampled_frame_count"] == 3
    assert report["heavy_analysis"]["planned_analysis_frame_count"] == 2
    assert baseline["schema_version"] == "video.phase0_baseline.v1"
    assert baseline["mode"] == "observe_only"
    assert accounting["F"]["measurement"] == 3
    assert accounting["F_a"]["measurement"] == 2
    assert accounting["F_p"]["measurement"] == 1
    assert "orchestrator" in accounting["F_p"]["semantics"]
    assert accounting["invariants"]["picture_submitted_le_analysis_selected"]["status"] == "pass"

    manifest = baseline["manifest_guard"]
    assert manifest["frame_id_unique"]["status"] == "pass"
    assert manifest["frame_index_non_decreasing"]["status"] == "pass"
    assert manifest["pts_ms_non_decreasing"]["status"] == "pass"
    assert manifest["missing_image_uri_count"]["measurement"] == 0
    assert baseline["timeline_capability"]["actual_pts_ms"]["status"] == "approximate"
    assert baseline["timeline_capability"]["requested_time_ms"]["status"] == "unknown"

    ledger = baseline["call_ledger"]
    assert ledger["picture"]["submission_markers"]["measurement"] == 1
    assert ledger["clip"]["windows"]["measurement"] == 1
    assert ledger["clip"]["completed"]["measurement"] == 1
    assert ledger["ocr"]["layout_requests"]["status"] in {"unknown", "not_instrumented"}
    assert ledger["ocr"]["layout_requests"]["reason"]
    assert ledger["render"]["hit_frames"]["status"] in {"unknown", "not_instrumented"}


def test_phase0_manifest_guard_reports_duplicate_ids_and_reverse_timeline() -> None:
    frames = [
        FrameReference(frame_id="duplicate", frame_index=1, pts_ms=500, image_uri="/tmp/a.png"),
        FrameReference(frame_id="duplicate", frame_index=0, pts_ms=250, image_uri="/tmp/b.png"),
    ]

    baseline = _report(frames)["phase0_baseline"]
    manifest = baseline["manifest_guard"]

    assert manifest["frame_id_unique"]["status"] == "anomaly"
    assert manifest["duplicate_frame_ids"]["measurement"] == ["duplicate"]
    assert manifest["frame_index_non_decreasing"]["status"] == "anomaly"
    assert manifest["pts_ms_non_decreasing"]["status"] == "anomaly"
    codes = {item["code"] for item in manifest["anomalies"]}
    assert {"duplicate_frame_id", "frame_index_not_non_decreasing", "pts_ms_not_non_decreasing"} <= codes
