"""Offline child admission, total-budget and lineage contracts (no model calls)."""
from __future__ import annotations

import io
import json
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

import pytest

from picture.api.schemas import JobOptions
from video.application import picture_api_client as api


class Response(io.BytesIO):
    def __init__(self, data):
        super().__init__(json.dumps(data).encode())


def http_error(url, code, retry=".1"):
    return HTTPError(url, code, "synthetic", {"Retry-After": retry}, io.BytesIO(b"busy"))


@pytest.fixture
def setup(monkeypatch, tmp_path):
    clock = SimpleNamespace(now=0., sleeps=[])
    def sleep(seconds):
        clock.sleeps.append(seconds)
        clock.now += seconds
    monkeypatch.setattr(api, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    image = tmp_path / "frame.png"
    image.write_bytes(b"frame bytes")
    client = api.PictureComplianceApiClient(api.PictureApiConfig(base_url="http://picture", task_timeout_seconds=10, poll_interval_seconds=.1))
    observer = api.PictureApiObservation()
    client.attach_observer(observer)
    return client, image, clock, observer


def run(setup, **options):
    client, image, _, _ = setup
    return client.run_frame(image_uri=str(image), tenant_id="tenant", profile="privacy_only", options=options)


def result_for(request):
    if request.method == "POST":
        return Response({"job_id": "picture-1"})
    if request.full_url.endswith("/report"):
        return Response({"job_id": "picture-1", "status": "DONE", "source": {"uri": "frame.png"}})
    return Response({"status": "DONE"})


def test_429_retries_identical_payload_and_counts_real_requests(setup, monkeypatch):
    posts, timeouts = [], []
    def send(request, timeout):
        timeouts.append(timeout)
        if request.method == "POST":
            posts.append(json.loads(request.data))
            if len(posts) == 1:
                raise http_error(request.full_url, 429, "2")
        return result_for(request)
    monkeypatch.setattr(api, "urlopen", send)
    assert run(setup, _runtime_root_task_id="root", _runtime_parent_task_id="video").job_id == "picture-1"
    assert posts[0] == posts[1]
    options = JobOptions.model_validate(posts[0]["options"])
    assert options.root_task_id == "root" and options.parent_task_id == "video"
    assert options.idempotency_key.startswith("video-frame:")
    assert setup[2].sleeps == [2.]
    assert timeouts == [10., 8., 8., 8.]
    snapshot = setup[3].snapshot()
    assert snapshot["requests"]["submit"] == {"attempts": 2, "successes": 1, "failures": 1}
    assert snapshot["logical_jobs"] == {"attempted": 1, "completed": 1, "failed": 0}


@pytest.mark.parametrize("failure", [URLError("lost response"), TimeoutError("lost response"), 503, 409])
def test_ambiguous_or_non_admission_post_never_replayed(setup, monkeypatch, failure):
    calls = []
    def send(request, timeout):
        calls.append(request)
        raise http_error(request.full_url, failure) if isinstance(failure, int) else failure
    monkeypatch.setattr(api, "urlopen", send)
    with pytest.raises(RuntimeError):
        run(setup)
    assert len(calls) == 1 and setup[2].sleeps == []
    assert setup[3].snapshot()["logical_jobs"]["failed"] == 1


def test_transient_poll_and_report_retry_without_resubmitting(setup, monkeypatch):
    calls = {"post": 0, "poll": 0, "report": 0}
    def send(request, timeout):
        kind = "post" if request.method == "POST" else "report" if request.full_url.endswith("/report") else "poll"
        calls[kind] += 1
        if kind == "poll" and calls[kind] == 1:
            raise URLError("transient")
        if kind == "report" and calls[kind] == 1:
            raise http_error(request.full_url, 503)
        return result_for(request)
    monkeypatch.setattr(api, "urlopen", send)
    run(setup)
    assert calls == {"post": 1, "poll": 2, "report": 2}
    assert setup[2].sleeps == [.5, .1]


def test_one_deadline_includes_submit_poll_and_result(setup, monkeypatch):
    timeouts = []
    def send(request, timeout):
        timeouts.append(timeout)
        setup[2].now += 4
        return result_for(request)
    monkeypatch.setattr(api, "urlopen", send)
    with pytest.raises(TimeoutError, match="deadline"):
        run(setup)
    assert timeouts == [10., 6., 2.]
    assert setup[3].snapshot()["logical_jobs"]["completed"] == 0


def test_insufficient_retry_budget_and_six_attempt_cap(setup, monkeypatch):
    calls = []
    retry = ["20"]
    def send(request, timeout):
        calls.append(request)
        raise http_error(request.full_url, 429, retry[0])
    monkeypatch.setattr(api, "urlopen", send)
    with pytest.raises(TimeoutError, match="Insufficient time"):
        run(setup)
    assert len(calls) == 1
    retry[0] = ".1"
    calls.clear()
    with pytest.raises(RuntimeError, match="HTTP 429"):
        run(setup)
    assert len(calls) == 6 and len(setup[2].sleeps) == 5


def test_keys_change_with_content_selection_root_and_frame_path(setup, monkeypatch):
    posts = []
    def send(request, timeout):
        if request.method == "POST":
            posts.append(json.loads(request.data))
        return result_for(request)
    monkeypatch.setattr(api, "urlopen", send)
    base = {"_runtime_root_task_id": "root", "_runtime_parent_task_id": "video", "privacy_operator_ids": ["PII_001"]}
    run(setup, **base)
    run(setup, **base)
    setup[1].write_bytes(b"changed frame")
    run(setup, **base)
    run(setup, **{**base, "privacy_operator_ids": ["PII_006"]})
    run(setup, **{**base, "_runtime_root_task_id": "new-root"})
    other = setup[1].with_name("other.png")
    other.write_bytes(b"changed frame")
    setup[0].run_frame(image_uri=str(other), tenant_id="tenant", profile="privacy_only", options=base)
    keys = [post["options"]["idempotency_key"] for post in posts]
    assert keys[0] == keys[1] and len(set(keys)) == 5
    assert "idempotency_key" not in base


def test_failed_child_is_not_retried(setup, monkeypatch):
    calls = []
    def send(request, timeout):
        calls.append(request)
        return result_for(request) if request.method == "POST" else Response({"status": "FAILED", "error": "synthetic failure"})
    monkeypatch.setattr(api, "urlopen", send)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        run(setup)
    assert len(calls) == 2 and setup[2].sleeps == []


def test_analyze_frames_preserves_lineage_through_submission(setup, monkeypatch):
    from video.application.services import analyze_frames
    from video.domain.models import FrameReference

    submitted = []
    def send(request, timeout):
        if request.full_url.endswith("/health"):
            return Response({"status": "healthy"})
        if request.method == "POST":
            submitted.append(json.loads(request.data)["options"])
        return result_for(request)

    monkeypatch.setattr(api, "urlopen", send)
    client, image, _, _ = setup
    frame = FrameReference(frame_index=0, pts_ms=0, image_uri=str(image))
    for root in ("root-a", "root-a", "root-b"):
        analyze_frames(
            [frame], "tenant", "full", picture_api_config=client.config,
            options={"_runtime_root_task_id": root, "_runtime_parent_task_id": "video-id",
                     "skip_duplicate_frames": False, "platform_task_id": "parent-platform"},
        )
    assert [item["root_task_id"] for item in submitted] == ["root-a", "root-a", "root-b"]
    assert all(item["parent_task_id"] == "video-id" for item in submitted)
    assert all(not any(key.startswith("_runtime_") for key in item) for item in submitted)
    assert all("platform_task_id" not in item for item in submitted)
    assert submitted[0]["idempotency_key"] == submitted[1]["idempotency_key"]
    assert submitted[0]["idempotency_key"] != submitted[2]["idempotency_key"]


def test_translate_only_visual_safety_ids_before_admission(setup, monkeypatch):
    from picture.domain.visual_safety import CHECKS
    from video.domain.operators import CSA_LABELS

    delivered = []

    def send(request, timeout):
        if request.method == "POST":
            delivered.append(json.loads(request.data)["options"])
        return result_for(request)

    monkeypatch.setattr(api, "urlopen", send)
    source = list(CSA_LABELS)
    run(setup, visual_safety_operator_ids=source + ["VSA_001", "unknown"], content_safety_operator_ids=source)
    assert delivered[0]["visual_safety_operator_ids"] == [c.id for c in CHECKS] + ["VSA_001", "unknown"]
    assert delivered[0]["content_safety_operator_ids"] == list(CSA_LABELS)
