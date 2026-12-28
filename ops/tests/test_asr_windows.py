"""Exercise the adapter's PCM cache, silence gating and bounded retries."""

import sys
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest

from ops import qwen3asr_vllm_adapter as adapter


@pytest.fixture
def decode(monkeypatch):
    monkeypatch.setattr(adapter, "_transcripts", OrderedDict())
    monkeypatch.setattr(adapter, "CACHE_SIZE", 2)
    monkeypatch.setattr(adapter, "QUALITY_CHECKS", True)
    monkeypatch.setitem(sys.modules, "qwen_asr.inference.utils", SimpleNamespace(SAMPLE_RATE=16000))
    calls = []

    def run(chunks, answers, source="a"):
        def transcribe(audio):
            calls.append(len(audio))
            return [SimpleNamespace(text=text, language="Chinese") for text in answers.pop(0)]

        monkeypatch.setattr(adapter, "_split_audio", lambda *_: chunks)
        request = adapter.TranscribeRequest(source_id=source, audio_path="same.wav")
        return adapter._chunked_segments(SimpleNamespace(transcribe=transcribe), request)

    return run, calls


def test_cache_rebinds_source_and_offsets_and_never_reuses_a_changed_file(decode):
    run, calls = decode
    wav = np.ones(16000, dtype=np.float32)
    assert not run([(wav, 0, 1)], [["第一段"]])[0]["metadata"]["cache_hit"]
    hit = run([(wav * 0, 0, 1), (wav, 1, 2)], [], source="b")
    assert len(hit) == 1 and hit[0]["metadata"]["cache_hit"]
    assert (hit[0]["source_id"], hit[0]["start_time"], hit[0]["text"]) == ("b", 1, "第一段")
    assert run([(wav * .5, 0, 1)], [["新音频"]])[0]["text"] == "新音频"
    assert calls == [1, 1]


def test_only_the_faulty_window_is_retried_and_empty_audio_is_not_cached(decode):
    run, calls = decode
    wav = np.ones(16000 * 5, dtype=np.float32)
    chunks = [(wav, 0, 5), (wav * .5, 5, 10)]
    results = run(chunks, [["正常", ""], ["重新", "转写"]])
    assert results[1]["text"] == "重新 转写"
    assert results[1]["metadata"]["retry_reason"] == "missing"
    assert calls == [2, 2]
    results = run(chunks, [[""], ["", ""]])
    assert calls == [2, 2, 1, 2]
    assert results[1]["metadata"]["unresolved_asr"] == "missing"
    assert results[1]["metadata"]["confidence_source"] == "unavailable"
    assert results[0]["metadata"]["cache_hit"]


def test_short_batch_must_fail_before_any_incomplete_result_is_cached(decode):
    run, _ = decode
    wav = np.ones(16000, dtype=np.float32)
    chunks = [(wav, 0, 1), (wav * .5, 1, 2)]
    with pytest.raises(ValueError):
        run(chunks, [["a"]])
    assert len(adapter._transcripts) == 0


def test_only_digital_silence_is_skipped(decode):
    run, calls = decode
    silent = np.zeros(16000, dtype=np.float32)
    result = run([(silent, 0, 1)], [])
    assert result[0]["text"] == "" and result[0]["metadata"]["silent_pcm"]
    assert calls == []
    quiet = silent.copy()
    quiet[100] = 1 / 32768
    assert run([(quiet, 0, 1)], [["轻声"]])[0]["text"] == "轻声"


def test_uncertain_phone_is_rechecked_once_and_needs_review(decode):
    run, calls = decode
    result = run([(np.ones(32000), 0, 2)], [["手机号1380013800。"], ["手机号13800138000。"]])
    assert result[0]["metadata"]["unresolved_asr"] == "incomplete_phone"
    assert result[0]["text"] == "手机号13800138000。"
    assert calls == [1, 1] and not adapter._transcripts


def test_ready_preloads_risk_aligner_once_and_reports_failed_load(monkeypatch):
    import asyncio
    from functools import lru_cache

    calls = []

    @lru_cache(maxsize=1)
    def load_aligner():
        calls.append("aligner")
        if len(calls) == 1:
            raise OSError("weights unavailable")
        return object()

    monkeypatch.setattr(adapter, "load_model", lambda: object())
    monkeypatch.setattr(adapter, "_risk_aligner", load_aligner)
    monkeypatch.setattr(adapter, "RISK_ALIGNER", "")
    assert not asyncio.run(adapter.ready())["risk_aligner_loaded"]
    assert not calls
    monkeypatch.setattr(adapter, "RISK_ALIGNER", "/nas/example")
    with pytest.raises(adapter.HTTPException) as failure:
        asyncio.run(adapter.ready())
    assert failure.value.status_code == 503
    assert not asyncio.run(adapter.health())["risk_aligner_loaded"]
    for _ in range(2):
        result = asyncio.run(adapter.ready())
        assert result["risk_aligner"] == "/nas/example" and result["risk_aligner_loaded"]
    assert calls == ["aligner", "aligner"]
