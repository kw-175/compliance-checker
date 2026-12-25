from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from ops import qwen3asr_vllm_adapter as asr
from ops import sam3_api


class _FakeProcessor:
    def __init__(self) -> None:
        self.set_image_calls = 0
        self.confidence_threshold = 0.5

    def set_image(self, image, state=None):
        self.set_image_calls += 1
        width, height = image.size
        return {"original_width": width, "original_height": height, "backbone_out": {"feat": object()}}

    def set_confidence_threshold(self, threshold, state=None):
        self.confidence_threshold = threshold
        return state

    def set_text_prompt(self, prompt, state):
        # 与官方实现一致：在 backbone_out 上原地写入语言特征，并在 state 上写结果。
        assert "language_features" not in state["backbone_out"], "cached state leaked prompt keys"
        state["backbone_out"]["language_features"] = prompt
        state["boxes"] = [[1.0, 2.0, 11.0, 12.0]]
        state["scores"] = [0.9]
        return state

    def reset_all_prompts(self, state):
        state["backbone_out"].pop("language_features", None)
        for key in ("boxes", "scores", "masks", "geometric_prompt"):
            state.pop(key, None)


def _patch_sam3(monkeypatch, processor, cache_size=4):
    monkeypatch.setattr(sam3_api, "_get_runtime", lambda: {"processor": processor, "device": "cpu"})
    monkeypatch.setattr(sam3_api, "_inference_context", sam3_api.nullcontext)
    monkeypatch.setattr(sam3_api, "SAM3_IMAGE_STATE_CACHE_SIZE", cache_size)
    monkeypatch.setattr(sam3_api, "_image_state_cache", sam3_api.OrderedDict())
    monkeypatch.setattr(sam3_api, "_image_state_cache_stats", {"hits": 0, "misses": 0})


def _detect_request(image_path):
    return sam3_api.DetectRequest(
        image_path=str(image_path),
        prompts=[sam3_api.PromptModel(category="face", text="face")],
    )


def test_sam3_detect_reuses_cached_image_state(tmp_path, monkeypatch):
    image_path = tmp_path / "a.png"
    Image.new("RGB", (32, 24), "white").save(image_path)
    processor = _FakeProcessor()
    _patch_sam3(monkeypatch, processor)

    first = asyncio.run(sam3_api.detect(_detect_request(image_path)))
    second = asyncio.run(sam3_api.detect(_detect_request(image_path)))

    assert processor.set_image_calls == 1
    assert len(first["detections"]) == len(second["detections"]) == 1
    assert sam3_api._image_state_cache_stats == {"hits": 1, "misses": 1}


def test_sam3_image_state_cache_invalidates_on_file_change_and_evicts(tmp_path, monkeypatch):
    processor = _FakeProcessor()
    _patch_sam3(monkeypatch, processor, cache_size=1)
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    Image.new("RGB", (32, 24), "white").save(a)
    Image.new("RGB", (16, 16), "black").save(b)

    asyncio.run(sam3_api.detect(_detect_request(a)))
    asyncio.run(sam3_api.detect(_detect_request(b)))  # evicts a
    asyncio.run(sam3_api.detect(_detect_request(a)))
    assert processor.set_image_calls == 3

    Image.new("RGB", (40, 30), "white").save(a)  # size changes -> new cache key
    asyncio.run(sam3_api.detect(_detect_request(a)))
    assert processor.set_image_calls == 4


def test_sam3_cache_disabled_calls_set_image_every_time(tmp_path, monkeypatch):
    image_path = tmp_path / "a.png"
    Image.new("RGB", (32, 24), "white").save(image_path)
    processor = _FakeProcessor()
    _patch_sam3(monkeypatch, processor, cache_size=0)

    asyncio.run(sam3_api.detect(_detect_request(image_path)))
    asyncio.run(sam3_api.detect(_detect_request(image_path)))

    assert processor.set_image_calls == 2
    assert len(sam3_api._image_state_cache) == 0


class _FakeAsrModel:
    def __init__(self) -> None:
        self.calls = []

    def transcribe(self, audio, return_time_stamps=False):
        self.calls.append(audio)
        items = audio if isinstance(audio, list) else [audio]
        return [SimpleNamespace(text=f"chunk{index}", language="Chinese", time_stamps=None) for index, _ in enumerate(items)]


def test_asr_chunked_transcription_returns_segment_timestamps(monkeypatch):
    model = _FakeAsrModel()
    monkeypatch.setattr(asr, "load_model", lambda: model)
    monkeypatch.setattr(asr, "SEGMENT_SECONDS", 20.0)
    monkeypatch.setattr(asr, "RETURN_TIME_STAMPS", False)
    chunks = [(np.zeros(16000 * 20, dtype=np.float32), 0.0, 19.6), (np.zeros(16000 * 18, dtype=np.float32), 19.6, 37.4)]
    monkeypatch.setattr(asr, "_split_audio", lambda path, seconds: chunks)
    monkeypatch.setitem(__import__("sys").modules, "qwen_asr.inference.utils", SimpleNamespace(SAMPLE_RATE=16000))

    response = asyncio.run(asr.transcribe(asr.TranscribeRequest(source_id="s1", audio_path="/tmp/x.wav", duration_seconds=37.4)))

    assert len(model.calls) == 1 and len(model.calls[0]) == 2  # one batched call
    segments = response["segments"]
    assert [(item["start_time"], item["end_time"]) for item in segments] == [(0.0, 19.6), (19.6, 37.4)]
    assert [item["text"] for item in segments] == ["chunk0", "chunk1"]
    assert all(item["metadata"]["timestamp_granularity"] == "chunk" for item in segments)


def test_asr_segment_seconds_zero_keeps_whole_audio_behavior(monkeypatch):
    model = _FakeAsrModel()
    monkeypatch.setattr(asr, "load_model", lambda: model)
    monkeypatch.setattr(asr, "SEGMENT_SECONDS", 0.0)

    response = asyncio.run(asr.transcribe(asr.TranscribeRequest(source_id="s1", audio_path="/tmp/x.wav", duration_seconds=12.0)))

    assert model.calls == ["/tmp/x.wav"]
    assert response["segments"][0]["metadata"]["timestamp_granularity"] == "whole_audio"
    assert (response["segments"][0]["start_time"], response["segments"][0]["end_time"]) == (0.0, 12.0)


def test_asr_does_not_silently_lose_segments_in_a_short_batch(monkeypatch):
    model = _FakeAsrModel()
    chunks = [(np.zeros(16000), i, i + 1) for i in range(5)]
    monkeypatch.setattr(asr, "_split_audio", lambda path, seconds: chunks)
    monkeypatch.setitem(__import__("sys").modules, "qwen_asr.inference.utils", SimpleNamespace(SAMPLE_RATE=16000))
    monkeypatch.setattr(model, "transcribe", lambda audio: [SimpleNamespace(text="ok")] * 4)
    request = asr.TranscribeRequest(source_id="s1", audio_path="/tmp/test.wav")
    with pytest.raises(ValueError, match="zip"):
        asr._chunked_segments(model, request)
