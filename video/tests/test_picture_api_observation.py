from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from urllib.error import URLError

import pytest

from video.application import picture_api_client
from video.application.quality import build_quality_report
from video.application.services import SequenceBundle
from video.domain.models import FrameReference


class _Response:
    def __init__(self, payload: dict[str, object]):
        self._raw = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *_args: object) -> bool:
        return False

    def read(self) -> bytes:
        return self._raw


def _config() -> picture_api_client.PictureApiConfig:
    return picture_api_client.PictureApiConfig(
        base_url="http://secret-picture-api.example",
        task_timeout_seconds=2,
        poll_interval_seconds=0,
    )


def test_picture_observation_counts_health_and_concurrent_jobs(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    for index in range(4):
        (tmp_path / f"frame_{index}.png").write_bytes(b"synthetic frame")
    calls: list[str] = []

    def fake_urlopen(request: object, timeout: int) -> _Response:
        del timeout
        url = str(getattr(request, "full_url"))
        calls.append(url)
        if url.endswith("/api/v1/health"):
            return _Response({"status": "healthy", "service": "picture-compliance-checker"})
        if url.endswith("/v1/picture/jobs"):
            return _Response({"job_id": f"job_{len(calls)}"})
        if "/report" in url:
            return _Response({
                "job_id": url.rsplit("/", 2)[-2],
                "status": "DONE",
                "source": {"uri": "/private/input.png"},
            })
        return _Response({"status": "DONE"})

    monkeypatch.setattr(picture_api_client, "urlopen", fake_urlopen)
    observer = picture_api_client.PictureApiObservation()
    client = picture_api_client.PictureComplianceApiClient(_config())
    client.attach_observer(observer)
    client.check_health()

    with ThreadPoolExecutor(max_workers=4) as executor:
        jobs = list(executor.map(
            lambda index: client.run_frame(
                image_uri=str(tmp_path / f"frame_{index}.png"),
                tenant_id="private-tenant",
                profile="default",
                options={},
            ),
            range(4),
        ))

    snapshot = observer.snapshot()
    assert len(jobs) == 4
    assert len(calls) == 13
    assert snapshot["instrumented"] is True
    assert snapshot["requests"]["health"] == {"attempts": 1, "successes": 1, "failures": 0}
    assert snapshot["requests"]["submit"] == {"attempts": 4, "successes": 4, "failures": 0}
    assert snapshot["requests"]["status_poll"] == {"attempts": 4, "successes": 4, "failures": 0}
    assert snapshot["requests"]["report"] == {"attempts": 4, "successes": 4, "failures": 0}
    assert snapshot["requests"]["total"] == {"attempts": 13, "successes": 13, "failures": 0}
    assert snapshot["logical_jobs"] == {"attempted": 4, "completed": 4, "failed": 0}

    serialized = json.dumps(snapshot, ensure_ascii=False)
    assert "secret-picture-api.example" not in serialized
    assert "private-tenant" not in serialized
    assert "/private/" not in serialized
    assert "payload" not in snapshot


def test_picture_observation_records_failure_and_preserves_exception(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    image = tmp_path / "frame.png"
    image.write_bytes(b"synthetic frame")
    def fake_urlopen(request: object, timeout: int) -> _Response:
        del timeout
        if str(getattr(request, "full_url")).endswith("/api/v1/health"):
            return _Response({"status": "healthy", "service": "picture-compliance-checker"})
        raise URLError("offline")

    monkeypatch.setattr(picture_api_client, "urlopen", fake_urlopen)
    observer = picture_api_client.PictureApiObservation()
    client = picture_api_client.PictureComplianceApiClient(_config())
    client.attach_observer(observer)
    client.check_health()

    with pytest.raises(RuntimeError, match="request failed: offline"):
        client.run_frame(
            image_uri=str(image),
            tenant_id="private-tenant",
            profile="default",
            options={},
        )

    snapshot = observer.snapshot()
    assert snapshot["requests"]["submit"] == {"attempts": 1, "successes": 0, "failures": 1}
    assert snapshot["requests"]["total"] == {"attempts": 2, "successes": 1, "failures": 1}
    assert snapshot["logical_jobs"] == {"attempted": 1, "completed": 0, "failed": 1}


def test_quality_uses_observed_picture_snapshot_but_unknown_without_one() -> None:
    frame = FrameReference(
        frame_id="frame_1",
        frame_index=0,
        pts_ms=0,
        image_uri="/tmp/frame.png",
        metadata={"analysis_selected": True, "picture_api_submitted": True},
    )
    sequence = SequenceBundle("frame_directory", [frame], [250], 1, 250)
    snapshot = picture_api_client.PictureApiObservation()
    snapshot.attach()
    snapshot.record_request_attempt("health")
    snapshot.record_request_success("health")
    snapshot.record_logical_job_attempt()
    snapshot.record_logical_job_completed()

    observed = build_quality_report(
        sequence,
        [],
        [],
        [],
        [],
        [],
        picture_api_observation=snapshot.snapshot(),
    )
    observed_picture = observed["phase0_baseline"]["call_ledger"]["picture"]
    assert observed_picture["observation"]["status"] == "observed"
    assert observed_picture["real_http_requests"]["status"] == "observed"
    assert observed_picture["real_http_requests"]["measurement"]["total"]["attempts"] == 1
    assert observed_picture["logical_jobs"]["status"] == "observed"
    assert observed_picture["logical_jobs"]["measurement"]["completed"] == 1
    assert observed_picture["model_invocations"]["status"] == "unknown"

    unknown = build_quality_report(sequence, [], [], [], [], [])
    unknown_picture = unknown["phase0_baseline"]["call_ledger"]["picture"]
    assert unknown_picture["observation"]["status"] == "unknown"
    assert unknown_picture["real_http_requests"]["status"] == "unknown"
    assert unknown_picture["logical_jobs"]["status"] == "unknown"
