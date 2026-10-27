from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from video.application import services
from video.application.media_observation import MediaObservation
from video.application.quality import build_quality_report
from video.application.services import SequenceBundle
from video.domain.models import FrameReference


def _probe_json() -> str:
    return json.dumps({
        "streams": [{
            "codec_type": "video",
            "avg_frame_rate": "2/1",
            "duration": "1.0",
            "nb_frames": "2",
            "width": 8,
            "height": 8,
            "codec_name": "h264",
        }],
        "format": {"duration": "1.0"},
    })


def _result(stdout: str = "") -> SimpleNamespace:
    return SimpleNamespace(stdout=stdout)


def test_probe_decode_and_native_extract_counters(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source = tmp_path / "sample.mp4"
    source.write_bytes(b"fake mp4")
    output_dir = tmp_path / "work"
    observer = MediaObservation()
    observer.set_source_kind("video_container")

    def fake_run_command(command: list[str], timeout: int) -> SimpleNamespace:
        del timeout
        if "-show_streams" in command:
            return _result(_probe_json())
        if "-vn" in command:
            Path(command[-1]).parent.mkdir(parents=True, exist_ok=True)
            Path(command[-1]).write_bytes(b"fake wav")
            return _result()
        pattern = Path(command[-1])
        pattern.parent.mkdir(parents=True, exist_ok=True)
        pattern.with_name(pattern.name.replace("%05d", "00000")).write_bytes(b"fake png")
        return _result()

    monkeypatch.setattr(services, "run_command", fake_run_command)
    sequence = services.load_sequence(str(source), output_dir, observer=observer)
    metadata_probe = services.probe_media(source, observer=observer)
    extracted_audio = services.extract_audio_track(str(source), tmp_path / "native", observer=observer)

    assert sequence.source_kind == "video_container"
    assert len(sequence.frames) == 1
    assert metadata_probe["frame_count"] == 2
    assert extracted_audio is not None
    snapshot = observer.snapshot()
    assert snapshot["operations"]["probe"]["attempts"] == 2
    assert snapshot["operations"]["probe"]["successes"] == 2
    assert snapshot["operations"]["frame_decode"] == {
        "attempts": 1,
        "successes": 1,
        "failures": 0,
        "status": "observed",
        "skip_reason": "",
        "failure_reason": "",
        "source_kind": "video_container",
    }
    assert snapshot["operations"]["native_audio_extract"]["successes"] == 1

    serialized = json.dumps(snapshot)
    assert str(source) not in serialized
    assert "ffmpeg" not in serialized
    assert "-show_streams" not in serialized


def test_probe_failure_and_decode_without_output_preserve_existing_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "sample.mp4"
    source.write_bytes(b"fake mp4")

    probe_observer = MediaObservation()
    probe_observer.set_source_kind("video_container")
    monkeypatch.setattr(services, "run_command", lambda command, timeout: None)
    assert services.probe_media(source, observer=probe_observer) == {}
    assert probe_observer.snapshot()["operations"]["probe"]["failures"] == 1

    decode_observer = MediaObservation()
    decode_observer.set_source_kind("video_container")

    def no_output(command: list[str], timeout: int) -> SimpleNamespace:
        del timeout
        if "-show_streams" in command:
            return _result(_probe_json())
        return _result()

    monkeypatch.setattr(services, "run_command", no_output)
    with pytest.raises(RuntimeError, match="No frames were extracted"):
        services.load_sequence(str(source), tmp_path / "empty", observer=decode_observer)
    decode_snapshot = decode_observer.snapshot()
    assert decode_snapshot["operations"]["frame_decode"]["attempts"] == 1
    assert decode_snapshot["operations"]["frame_decode"]["failures"] == 1
    assert decode_snapshot["operations"]["frame_decode"]["successes"] == 0


def test_quality_media_statuses_cover_not_applicable_unknown_observed_and_skipped() -> None:
    frame = FrameReference(frame_id="f1", frame_index=0, pts_ms=0, image_uri="/tmp/f1.png")
    directory_sequence = SequenceBundle("frame_directory", [frame], [250], 1, 250)
    directory_quality = build_quality_report(directory_sequence, [], [], [], [], [])
    directory_media = directory_quality["phase0_baseline"]["call_ledger"]["media"]
    assert all(directory_media[operation]["status"] == "not_applicable" for operation in ("probe", "frame_decode", "native_audio_extract"))
    assert directory_media["native_audio_extract"]["skip_reason"] == "source_kind_not_video_container"

    container_sequence = SequenceBundle("video_container", [frame], [250], 1, 250)
    unknown_quality = build_quality_report(container_sequence, [], [], [], [], [])
    unknown_media = unknown_quality["phase0_baseline"]["call_ledger"]["media"]
    assert all(unknown_media[operation]["status"] == "unknown" for operation in ("probe", "frame_decode", "native_audio_extract"))

    observer = MediaObservation()
    observer.set_source_kind("video_container")
    observer.record_attempt("probe")
    observer.record_success("probe")
    observer.record_attempt("frame_decode")
    observer.record_success("frame_decode")
    observer.mark_skipped("native_audio_extract", "sidecar_present")
    observed_quality = build_quality_report(
        container_sequence,
        [],
        [],
        [],
        [],
        [],
        media_observation=observer.snapshot(),
    )
    observed_media = observed_quality["phase0_baseline"]["call_ledger"]["media"]
    assert observed_media["probe"]["status"] == "observed"
    assert observed_media["probe"]["measurement"]["attempts"] == 1
    assert observed_media["frame_decode"]["status"] == "observed"
    assert observed_media["native_audio_extract"]["status"] == "skipped"
    assert observed_media["native_audio_extract"]["skip_reason"] == "sidecar_present"
