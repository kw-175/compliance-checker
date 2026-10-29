import json
from types import SimpleNamespace

import httpx
import pytest

from common import task_client as tc


@pytest.fixture
def clock(monkeypatch):
    now, delays = [0.0], []

    def sleep(seconds):
        delays.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(tc, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
    return now, delays


def run(transport, **kwargs):
    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        return tc.run_remote_task(client, submit_url="http://test/submit", status_url="http://test/status/{task_id}",
            result_url="http://test/result/{task_id}", payload={"idempotency_key": "same", "package_paths": ["a"]},
            **{"timeout_seconds": 30, "poll_interval": .5, **kwargs})


def test_admission_retry_and_polling_use_one_deadline_and_stable_payload(clock):
    requests = []
    replies = [(429, {}, {"Retry-After": "2"}), (200, {"task_id": "a"}, {}),
               (200, {"status": "pending"}, {}), (503, {}, {}),
               (200, {"status": "completed"}, {}), (200, {"evidence": ["甲"]}, {})]

    def transport(request):
        requests.append(request)
        assert all(0 < value <= 30 - clock[0][0] for value in request.extensions["timeout"].values())
        code, body, headers = replies.pop(0)
        return httpx.Response(code, json=body, headers=headers)

    assert run(transport) == {"evidence": ["甲"], "remote_task_id": "a"}
    assert requests[0].content == requests[1].content
    assert clock[1] == [2.0, .5, .5]
    assert len(requests) == 6


def test_ambiguous_submit_transport_failure_is_not_retried(clock):
    calls = []

    def transport(request):
        calls.append(request)
        raise httpx.ReadTimeout("response lost", request=request)

    with pytest.raises(httpx.ReadTimeout):
        run(transport)
    assert len(calls) == 1 and not clock[1]


def test_get_transport_failure_can_retry_without_resubmission(clock):
    methods = []
    statuses = []

    def transport(request):
        methods.append(request.method)
        if request.method == "POST":
            return httpx.Response(200, json={"task_id": "a"})
        if "/status/" in request.url.path:
            statuses.append(1)
            if len(statuses) == 1:
                raise httpx.ReadTimeout("temporary", request=request)
            return httpx.Response(200, json={"status": "completed"})
        return httpx.Response(200, json={"ok": True})

    assert run(transport)["ok"]
    assert methods.count("POST") == 1 and len(statuses) == 2


def test_retry_after_exceeding_deadline_fails_without_another_submit(clock):
    calls = []

    def transport(request):
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": "120"})

    with pytest.raises(TimeoutError):
        run(transport, timeout_seconds=10)
    assert len(calls) == 1 and not clock[1]


@pytest.mark.parametrize("state", ["failed", "cancelled", "interrupted", "unknown"])
def test_terminal_or_invalid_state_never_retries_task(clock, state):
    calls = []

    def transport(request):
        calls.append(request)
        return httpx.Response(200, json={"task_id": "a"} if request.method == "POST" else {"status": state})

    with pytest.raises(RuntimeError):
        run(transport)
    assert len(calls) == 2


def test_attempt_limit_is_finite_even_with_large_budget(clock):
    calls = []

    def transport(request):
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": "0"})

    with pytest.raises(httpx.HTTPStatusError):
        run(transport, timeout_seconds=1000)
    assert len(calls) == 6


def test_polling_cannot_extend_deadline(clock):
    def transport(request):
        return httpx.Response(200, json={"task_id": "a"} if request.method == "POST" else {"status": "pending"})

    with pytest.raises(TimeoutError):
        run(transport, timeout_seconds=1)
    assert clock[0][0] == 1


def test_child_identity_includes_content_parent_and_options():
    key = tc.child_task_key("ocr", "parent", b"abc", {"b": 2, "a": 1})
    assert key == tc.child_task_key("ocr", "parent", b"abc", {"a": 1, "b": 2})
    assert len({key, tc.child_task_key("ocr", "parent2", b"abc", {"b": 2, "a": 1}),
                tc.child_task_key("ocr", "parent", b"xyz", {"b": 2, "a": 1}),
                tc.child_task_key("ocr", "parent", b"abc", {"b": 3, "a": 1})}) == 4


@pytest.mark.parametrize("modality", ["audio", "picture"])
def test_actual_text_bridges_preserve_keys_output_and_parent_metadata(tmp_path, monkeypatch, clock, modality):
    from audio.config.settings import Settings
    from audio.text_api_bridge import AudioTextApiBridgeExecutor
    from picture.providers.text_compliance import _run_text_api

    source = tmp_path / "cleaned_docs.jsonl"
    source.write_text('{"text":"甲"}\n', encoding="utf8")
    posts, clients = [], []
    real_client = httpx.Client

    def transport(request):
        if request.method == "POST":
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"task_id": "remote"})
        if "status" in request.url.path:
            return httpx.Response(200, json={"status": "completed"})
        return httpx.Response(200, json={"legacy_decision": {"documents": []}, "metadata": {"artifact_paths": {}}})

    def client(**kwargs):
        clients.append(1)
        return real_client(transport=httpx.MockTransport(transport), **kwargs)

    monkeypatch.setattr(httpx, "Client", client)
    for _ in range(2):
        if modality == "audio":
            executor = AudioTextApiBridgeExecutor(Settings(_env_file=None, text_api_base_url="http://test"), "parent", tmp_path)
            result = executor._run_text_api(source, "CMP_001", "test", {"privacy_operator_ids": ["PII_006"]})
        else:
            result = _run_text_api(source, profile="privacy_only", base_url="http://test", timeout_seconds=20,
                poll_interval_seconds=.5, parent_task_id="parent", config_overrides={"privacy_operator_ids": ["PII_006"]})
            assert result["text_api_task_id"] == "remote"
        assert result["remote_task_id"] == "remote"
    assert len(clients) == 2  # One connection pool per whole task, not per polling request.
    assert posts[0] == posts[1]
    assert posts[0]["parent_task_id"] == posts[0]["root_task_id"] == "parent"
    assert posts[0]["config_overrides"]["privacy_operator_ids"] == ["PII_006"]
