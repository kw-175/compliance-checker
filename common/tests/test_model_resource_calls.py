"""Real model-call entrypoints, fake transports; no model servers required."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
import threading
import time

import httpx
import pytest

from audio.adapters import qwen_asr_adapter
from common.resource_budget import ResourceBusy, model_permit
from picture.providers.ocr.paddleocr_vl_api import PaddleOCRVLAPIProvider
from text import api_clients
from text.config.settings import Settings
from video.application import clip_moderator


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("COMPLIANCE_RESOURCE_DIR", str(tmp_path / "permits"))
    for group in ("qwen", "asr", "ocr"):
        monkeypatch.setenv(f"COMPLIANCE_RESOURCE_{group.upper()}_CONCURRENCY", "1")
    settings = Settings(_env_file=None, local_compliance_base_url="http://fake/v1",
        local_compliance_model="Qwen", compliance_provider_mode="local")
    return settings, api_clients.resolve_provider_config(settings)


def chat(env, timeout=3):
    settings, provider = env
    return api_clients.post_chat_completion("http://fake/v1/chat/completions", headers={},
        payload={"model": "Qwen"}, timeout=timeout, provider=provider, settings=settings)


class Counter:
    def __init__(self):
        self.active = self.peak = self.calls = 0
        self.lock = threading.Lock()
        self.timeouts = []

    @contextmanager
    def rpc(self, timeout):
        with self.lock:
            self.active += 1
            self.calls += 1
            self.peak = max(self.peak, self.active)
            self.timeouts.append(timeout)
        try:
            time.sleep(.025)
            yield
        finally:
            with self.lock:
                self.active -= 1


def test_text_and_video_clip_share_qwen_permits(env, monkeypatch):
    counter = Counter()
    barrier = threading.Barrier(4)
    def post(url, **kwargs):
        with counter.rpc(kwargs["timeout"]):
            return httpx.Response(200, json={})
    @contextmanager
    def urlopen(request, timeout):
        with counter.rpc(timeout):
            yield SimpleNamespace(read=lambda: b'{"events": []}')
    monkeypatch.setattr(api_clients.httpx, "post", post)
    monkeypatch.setattr(clip_moderator, "urlopen", urlopen)
    def run(index):
        barrier.wait(3)
        if index % 2:
            return clip_moderator._post_json(clip_moderator.ClipModerationConfig(timeout_seconds=3), {})
        return chat(env)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, range(4)))
    assert len(results) == 4 and counter.calls == 4 and counter.peak == 1
    assert all(0 < value <= 3 for value in counter.timeouts)


def test_qwen_timeout_never_calls_transport_and_releases_after_transport_error(env, monkeypatch):
    calls = []
    def post(*args, **kwargs):
        calls.append(kwargs)
        raise httpx.ReadTimeout("synthetic model read timeout")
    monkeypatch.setattr(api_clients.httpx, "post", post)
    with model_permit("qwen", timeout=1):
        with pytest.raises(ResourceBusy):
            chat(env, timeout=.05)
    assert not calls
    for _ in range(2):
        with pytest.raises(httpx.ReadTimeout):
            chat(env)
    assert len(calls) == 2


def test_compatibility_retry_shares_remaining_rpc_budget(env, monkeypatch):
    calls = []
    monkeypatch.setattr(api_clients, "_THINKING_KWARGS_UNSUPPORTED", set())
    def post(*args, **kwargs):
        calls.append(kwargs)
        time.sleep(.015)
        return httpx.Response(400 if len(calls) == 1 else 200, json={})
    monkeypatch.setattr(api_clients.httpx, "post", post)
    assert chat(env).status_code == 200
    assert "chat_template_kwargs" in calls[0]["json"] and "chat_template_kwargs" not in calls[1]["json"]
    assert 0 < calls[1]["timeout"] < calls[0]["timeout"] <= 3


def test_asr_adapter_shared_by_audio_and_inline_video_has_own_budget(env, monkeypatch):
    counter = Counter()
    def post(*args, **kwargs):
        with counter.rpc(kwargs["timeout"]):
            return httpx.Response(200, json={"segments": []}, request=httpx.Request("POST", "http://fake/transcribe"))
    monkeypatch.setattr(httpx, "post", post)
    settings = SimpleNamespace(qwen_asr_endpoint="http://fake/transcribe", qwen_asr_timeout_seconds=3)
    record = SimpleNamespace(source_id="a", normalized_path="/a.wav", duration_seconds=1)
    # Holding Qwen must not block ASR, nor require an audio API task/namespace.
    with model_permit("qwen", timeout=3):
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(lambda _: qwen_asr_adapter.transcribe_endpoint(record, settings), range(2))) == [[], []]
    assert counter.calls == 2 and counter.peak == 1


def test_ocr_layout_and_spotting_calls_share_one_budget(env, monkeypatch, tmp_path):
    counter = Counter()
    class Client:
        def __init__(self, *, timeout):
            self.timeout = timeout
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def post(self, url, *, json):
            with counter.rpc(self.timeout):
                return httpx.Response(200, json={"result": {"layoutParsingResults": []}},
                    request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "Client", Client)
    image = tmp_path / "image.png"
    from PIL import Image
    Image.new("RGB", (32, 32), "white").save(image)
    provider = PaddleOCRVLAPIProvider(timeout_seconds=3)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: provider.analyze(str(image)), range(2)))
    assert len(results) == 2 and counter.calls == 4 and counter.peak == 1
    assert all(0 < value <= 3 for value in counter.timeouts)


def test_sam3_picture_methods_and_video_tracking_share_budget(env, monkeypatch):
    from picture.domain.models import BBox, RegionMask
    from picture.providers.segmentation.sam3_api import SAM3APISegmentationProvider
    from picture.providers.vision.sam3_api import SAM3APIVisionDetector
    from video.application.sam3_video_tracker import Sam3VideoTrackerConfig, enrich_with_sam3_video_tracking
    from video.domain.models import FrameReference, TimeSpan, VideoRiskAnnotation

    monkeypatch.setenv("COMPLIANCE_RESOURCE_SAM3_CONCURRENCY", "1")
    counter = Counter()
    def post(url, **kwargs):
        with counter.rpc(kwargs["timeout"]):
            return httpx.Response(200, json={"detections": [], "regions": [], "tracks": []},
                request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "post", post)
    detector = SAM3APIVisionDetector(timeout_seconds=3)
    segmenter = SAM3APISegmentationProvider(timeout_seconds=3)
    region = RegionMask(bbox=BBox(x=1, y=2, w=3, h=4))
    frame = FrameReference(frame_index=0, pts_ms=0, image_uri="/frame.png", metadata={"duration_ms": 250})
    risk = VideoRiskAnnotation(source_modality="video_object", category="content.graphic_violence",
        span=TimeSpan(start_ms=0, end_ms=250), frame_ids=[frame.frame_id],
        regions=[{"frame_id": frame.frame_id, "bbox": {"x": 10, "y": 10, "w": 20, "h": 12}, "confidence": .9}],
        metadata={"video_role": "object_instance", "instance_label_en": "pistol"})
    calls = [detector.warmup, segmenter.warmup,
        lambda: detector.detect("/image.png", target_types=["face"]),
        lambda: detector.detect_exact_prompts("/image.png", [{"category": "face", "text": "face"}]),
        lambda: detector.detect_with_points("/image.png", [{"category": "face", "point": [1, 2]}]),
        lambda: detector.refine_regions("/image.png", [region]),
        lambda: segmenter.refine("/image.png", [region]),
        lambda: enrich_with_sam3_video_tracking([risk], [frame], Sam3VideoTrackerConfig(timeout_seconds=3))]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda call: call(), calls))
    assert results[-1]["request_count"] == 1
    assert counter.calls == 8 and counter.peak == 1


def test_picture_safety_uses_same_qwen_permit(env, monkeypatch):
    from picture.providers.safety.qwen35_vl import Qwen35VLSafetyModerator

    settings, provider = env
    moderator = Qwen35VLSafetyModerator(timeout_seconds=.05)
    monkeypatch.setattr(moderator, "_get_provider", lambda: provider)
    monkeypatch.setattr(moderator, "_get_text_settings", lambda: settings)
    calls = []
    def post(url, **kwargs):
        calls.append(url)
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]},
            request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "post", post)
    with model_permit("qwen", timeout=1):
        with pytest.raises(ResourceBusy):
            moderator._request_content("http://fake/v1/chat/completions", {}, {})
    assert calls == []
    assert moderator._request_content("http://fake/v1/chat/completions", {}, {}) == "{}"
    assert len(calls) == 1
