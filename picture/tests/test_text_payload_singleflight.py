from concurrent.futures import Future, ThreadPoolExecutor
import threading

import pytest

from picture.domain.models import BBox, OCRLayoutResult, OCRTextBlock
from picture.providers import text_compliance as tc


@pytest.fixture(autouse=True)
def isolated_cache(monkeypatch):
    monkeypatch.setattr(tc, "_TEXT_PAYLOAD_CACHE_ENABLED", True)
    monkeypatch.setattr(tc, "_TEXT_PAYLOAD_CACHE_MAX", 512)
    with tc._TEXT_PAYLOAD_CACHE_LOCK:
        tc._TEXT_PAYLOAD_CACHE.clear()
        tc._TEXT_PAYLOAD_INFLIGHT.clear()
    yield
    assert not tc._TEXT_PAYLOAD_INFLIGHT
    tc._TEXT_PAYLOAD_CACHE.clear()


def observe_waiters(monkeypatch, count):
    ready = threading.Event()
    lock = threading.Lock()
    calls = 0

    class ObservedFuture(Future):
        def result(self, timeout=None):
            nonlocal calls
            with lock:
                calls += 1
                if calls == count:
                    ready.set()
            return super().result(timeout=timeout)

    monkeypatch.setattr(tc, "Future", ObservedFuture)
    return ready


def test_eight_frames_share_one_inference_but_map_eight_positions(tmp_path, monkeypatch):
    waiters_ready = observe_waiters(monkeypatch, 7)
    release = threading.Event()
    start = threading.Barrier(8)
    calls = []
    phone = "13900001234"

    def api(*args, **kwargs):
        calls.append(kwargs)
        assert release.wait(5)
        return {"legacy_decision": {"documents": [{"findings": [
            {"finding_type": "privacy", "risk_type": "phone_number", "text": phone, "start": 0, "end": 11, "confidence": .99}
        ]}]}, "metadata": {"source": "test"}}

    monkeypatch.setattr(tc, "_run_text_api", api)

    def frame(i):
        ocr = OCRLayoutResult(full_text=phone,
            text_blocks=[OCRTextBlock(text=phone, bbox=BBox(x=20, y=20 + i * 40, w=110, h=20), confidence=.9)],
            metadata={"image_width": 800, "image_height": 600})
        start.wait(timeout=5)
        return tc.run_text_pipeline_for_ocr(ocr, profile="privacy_only", run_id=f"frame{i}", work_dir=tmp_path / str(i),
                                            text_api_base_url="http://text.test", timeout_seconds=5)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(frame, i) for i in range(8)]
        try:
            assert waiters_ready.wait(5), "seven duplicate requests must wait on the owner"
        finally:
            release.set()
        results = [future.result(timeout=5) for future in futures]
    assert len(calls) == 1
    assert all(len(items) == 1 and items[0].category == "phone_number" for items in results)
    assert len({items[0].region.bbox.y for items in results}) == 8


def test_failure_wakes_every_waiter_and_next_call_retries(monkeypatch):
    waiters_ready = observe_waiters(monkeypatch, 3)
    release = threading.Event()
    start = threading.Barrier(4)
    calls = []

    def fail():
        calls.append(1)
        assert release.wait(5)
        raise RuntimeError("synthetic inference error")

    def run():
        start.wait(timeout=5)
        return tc._shared_text_payload("same", fail, 5)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(run) for _ in range(4)]
        try:
            assert waiters_ready.wait(5)
        finally:
            release.set()
        for future in futures:
            with pytest.raises(RuntimeError, match="synthetic inference error"):
                future.result(timeout=5)
    assert len(calls) == 1
    assert not tc._TEXT_PAYLOAD_CACHE
    result, reused = tc._shared_text_payload("same", lambda: {"ok": True}, 5)
    assert result == {"ok": True} and not reused


def test_waiter_timeout_does_not_cancel_owner():
    entered = threading.Event()
    release = threading.Event()

    def load():
        entered.set()
        assert release.wait(5)
        return {"ok": True}

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(tc._shared_text_payload, "same", load, 5)
        try:
            assert entered.wait(5)
            with pytest.raises(TimeoutError):
                tc._shared_text_payload("same", load, .01)
        finally:
            release.set()
        assert future.result(timeout=5) == ({"ok": True}, False)
    assert tc._shared_text_payload("same", load, 5) == ({"ok": True}, True)


def test_cached_payloads_are_independent_deep_copies():
    source = {"metadata": {"items": ["original"]}}
    first, _ = tc._shared_text_payload("same", lambda: source, 5)
    first["metadata"]["items"].append("changed")
    second, reused = tc._shared_text_payload("same", lambda: pytest.fail("cache miss"), 5)
    assert reused
    assert second == source


def test_different_keys_can_run_concurrently():
    barrier = threading.Barrier(2)

    def load():
        barrier.wait(timeout=5)
        return {"ok": True}

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(tc._shared_text_payload, key, load, 5) for key in ("first", "second")]
        assert all(f.result(timeout=5)[0] == {"ok": True} for f in futures)


def test_cache_key_includes_selection_backend_revision_and_exact_offsets(monkeypatch):
    base = tc._text_payload_cache_key("文本", "privacy_only", {}, backend="http://a")
    variants = [
        tc._text_payload_cache_key(" 文本", "privacy_only", {}, backend="http://a"),
        tc._text_payload_cache_key("文本", "safety_only", {}, backend="http://a"),
        tc._text_payload_cache_key("文本", "privacy_only", {"privacy_operator_ids": ["PII_006"]}, backend="http://a"),
        tc._text_payload_cache_key("文本", "privacy_only", {}, backend="http://b"),
    ]
    monkeypatch.setattr(tc, "_TEXT_PAYLOAD_CACHE_REVISION", "different-model-or-rules")
    variants.append(tc._text_payload_cache_key("文本", "privacy_only", {}, backend="http://a"))
    assert base not in variants


@pytest.mark.parametrize("switch", ["enabled", "capacity"])
def test_cache_disable_also_disables_request_sharing(monkeypatch, switch):
    monkeypatch.setattr(tc, "_TEXT_PAYLOAD_CACHE_ENABLED" if switch == "enabled" else "_TEXT_PAYLOAD_CACHE_MAX", False if switch == "enabled" else 0)
    calls = []
    for _ in range(2):
        tc._shared_text_payload("same", lambda: calls.append(1), 5)
    assert len(calls) == 2
