from __future__ import annotations

import hashlib
import os
import re
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

app = FastAPI(title="Qwen3-ASR vLLM Adapter")

MODEL_PATH = os.getenv("QWEN3ASR_MODEL", "/data/kw/compliance-checker/models/Qwen/Qwen3-ASR-0.6B")
GPU_MEMORY_UTILIZATION = float(os.getenv("QWEN3ASR_GPU_MEMORY_UTILIZATION", "0.08"))
MAX_INFERENCE_BATCH_SIZE = int(os.getenv("QWEN3ASR_MAX_INFERENCE_BATCH_SIZE", "8"))
MAX_NEW_TOKENS = int(os.getenv("QWEN3ASR_MAX_NEW_TOKENS", "2048"))
MAX_MODEL_LEN = int(os.getenv("QWEN3ASR_MAX_MODEL_LEN", "4096"))
MAX_NUM_BATCHED_TOKENS = int(os.getenv("QWEN3ASR_MAX_NUM_BATCHED_TOKENS", "2048"))
TENSOR_PARALLEL_SIZE = int(os.getenv("QWEN3ASR_TENSOR_PARALLEL_SIZE", "1"))
ENFORCE_EAGER = os.getenv("QWEN3ASR_ENFORCE_EAGER", "true").lower() in {"1", "true", "yes"}
ENABLE_PREFIX_CACHING = os.getenv("QWEN3ASR_ENABLE_PREFIX_CACHING", "false").lower() in {"1", "true", "yes"}
DEVICE = os.getenv("QWEN3ASR_DEVICE", "cuda")
FORCED_ALIGNER = os.getenv("QWEN3ASR_FORCED_ALIGNER", "").strip() or None
RETURN_TIME_STAMPS = os.getenv("QWEN3ASR_RETURN_TIME_STAMPS", "false").lower() in {"1", "true", "yes"}
# 无强制对齐时，按低能量边界把音频切成约 N 秒的分段并批量转写，得到分段级时间戳；0 表示整段转写。
SEGMENT_SECONDS = max(0.0, float(os.getenv("QWEN3ASR_SEGMENT_SECONDS", "20")))

RISK_ALIGNER = os.getenv("QWEN3ASR_RISK_ALIGNER", "").strip()
QUALITY_CHECKS = os.getenv("QWEN3ASR_QUALITY_CHECKS", "false").lower() in {"1", "true", "yes"}
CACHE_SIZE = max(0, int(os.getenv("QWEN3ASR_CACHE_SEGMENTS", "0")))
# Protected by _infer_lock. Only successful transcription data lives here, never task IDs or policy.
_transcripts: OrderedDict[bytes, tuple[str, str]] = OrderedDict()
_model = None
_lock = Lock()
# vLLM 离线引擎的 generate 不是线程安全的，转写请求在线程池中串行执行。
_infer_lock = Lock()


class TranscribeRequest(BaseModel):
    source_id: str
    audio_path: str
    duration_seconds: float = 0.0
    sample_rate: int = 0
    channels: int = 0
    codec: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


def load_model():
    global _model
    if _model is not None:
        return _model

    with _lock:
        if _model is not None:
            return _model
        if DEVICE.strip().lower() == "cpu":
            raise RuntimeError("Qwen3-ASR vLLM backend requires a CUDA device; use the transformers backend for CPU ASR.")
        from qwen_asr import Qwen3ASRModel

        _model = Qwen3ASRModel.LLM(
            model=MODEL_PATH,
            forced_aligner=FORCED_ALIGNER,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            max_inference_batch_size=MAX_INFERENCE_BATCH_SIZE,
            max_new_tokens=MAX_NEW_TOKENS,
            max_model_len=MAX_MODEL_LEN,
            max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
            tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            enforce_eager=ENFORCE_EAGER,
            enable_prefix_caching=ENABLE_PREFIX_CACHING,
        )
        return _model


def _risk_alignment_status() -> dict[str, Any]:
    return {
        "risk_alignment": bool(RISK_ALIGNER),
        "risk_aligner": RISK_ALIGNER or None,
        "risk_aligner_loaded": _risk_aligner.cache_info().currsize > 0,
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "healthy",
        "service": "qwen3-asr-vllm-adapter",
        "model": MODEL_PATH,
        "device": DEVICE,
        "loaded": _model is not None,
        "backend": "vllm",
        "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
        "max_inference_batch_size": MAX_INFERENCE_BATCH_SIZE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "max_model_len": MAX_MODEL_LEN,
        "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
        "tensor_parallel_size": TENSOR_PARALLEL_SIZE,
        "enforce_eager": ENFORCE_EAGER,
        "enable_prefix_caching": ENABLE_PREFIX_CACHING,
        "forced_aligner": FORCED_ALIGNER,
        "return_time_stamps": RETURN_TIME_STAMPS,
        "segment_seconds": SEGMENT_SECONDS,
        **_risk_alignment_status(),
        "cache_segments": CACHE_SIZE,
        "quality_checks": QUALITY_CHECKS,
    }


def _load_ready_models() -> None:
    load_model()
    if RISK_ALIGNER and not _risk_aligner.cache_info().currsize:
        # Share the same model and GPU lock as /align, including during concurrent probes.
        with _infer_lock:
            _risk_aligner()


@app.get("/ready")
async def ready() -> dict[str, Any]:
    try:
        await run_in_threadpool(_load_ready_models)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "status": "ready",
        "service": "qwen3-asr-vllm-adapter",
        "model": MODEL_PATH,
        "backend": "vllm",
        "loaded": True,
        **_risk_alignment_status(),
        "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
        "max_inference_batch_size": MAX_INFERENCE_BATCH_SIZE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "max_model_len": MAX_MODEL_LEN,
        "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
        "tensor_parallel_size": TENSOR_PARALLEL_SIZE,
        "enforce_eager": ENFORCE_EAGER,
        "enable_prefix_caching": ENABLE_PREFIX_CACHING,
    }


def _float_or_default(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _alignment_items(result: Any) -> list[Any]:
    time_stamps = getattr(result, "time_stamps", None)
    if time_stamps is None and isinstance(result, dict):
        time_stamps = result.get("time_stamps") or result.get("timestamps")
    if time_stamps is None:
        return []
    items = getattr(time_stamps, "items", None)
    if items is None and isinstance(time_stamps, dict):
        items = time_stamps.get("items")
    if not isinstance(items, list):
        return []
    return items


def _item_text(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("text", "") or "").strip()
    return str(getattr(item, "text", "") or "").strip()


def _item_bounds(item: Any, default_start: float, default_end: float) -> tuple[float, float]:
    if isinstance(item, dict):
        start = item.get("start_time", item.get("start", default_start))
        end = item.get("end_time", item.get("end", default_end))
    else:
        start = getattr(item, "start_time", getattr(item, "start", default_start))
        end = getattr(item, "end_time", getattr(item, "end", default_end))
    return _float_or_default(start, default_start), _float_or_default(end, default_end)


def _segment_metadata(timestamp_granularity: str) -> dict[str, Any]:
    return {
        "asr_backend": "qwen3-asr-vllm",
        "confidence_source": "unavailable",
        "timestamp_granularity": timestamp_granularity,
        "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
        "max_inference_batch_size": MAX_INFERENCE_BATCH_SIZE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "max_model_len": MAX_MODEL_LEN,
    }


def _split_audio(audio_path: str, segment_seconds: float) -> list[tuple[Any, float, float]]:
    """Return [(wav, start_sec, end_sec)] chunks split at low-energy boundaries."""
    from qwen_asr.inference.utils import SAMPLE_RATE, normalize_audio_input, split_audio_into_chunks

    wav = normalize_audio_input(audio_path)
    total_sec = len(wav) / float(SAMPLE_RATE)
    parts = split_audio_into_chunks(
        wav=wav,
        sr=SAMPLE_RATE,
        max_chunk_sec=segment_seconds,
        search_expand_sec=min(5.0, segment_seconds / 4.0),
    )
    chunks: list[tuple[Any, float, float]] = []
    for index, (chunk, offset) in enumerate(parts):
        end = parts[index + 1][1] if index + 1 < len(parts) else total_sec
        chunks.append((chunk, float(offset), float(end)))
    return chunks


def _quality_issue(wav, rate: int, text: str) -> str:
    import numpy as np

    if not text:
        return "missing"
    compact = re.sub(r"[\W_]+", "", text)
    if re.search(r"(.{2,24})\1{5,}", compact):
        return "repetition"
    # A short, explicitly labelled mainland mobile number is worth another
    # decode. Do not treat a cut at the end of a window as a missing digit.
    if re.search(r"手机号(?:码)?[是为：:\s]*[1幺一][0-9零〇幺一二两三四五六七八九]{8,9}[。；！？]", text):
        return "incomplete_phone"
    # Count active frames rather than penalizing a short utterance surrounded by pauses.
    frame = rate // 50
    frames = wav[:len(wav) // frame * frame].reshape(-1, frame)
    active = np.count_nonzero(np.max(np.abs(frames), axis=1) > 0.01) / 50
    if active >= 6 and len(compact) < active * 0.5:
        return "sparse"
    return ""


def _retry_chunk(model, wav, rate: int) -> str:
    """Retry just the suspect window, splitting near a quiet midpoint."""
    import numpy as np

    parts = [wav]
    if len(wav) >= 4 * rate:
        frame = rate // 50
        middle = len(wav) // 2
        region = wav[middle - rate:middle + rate].reshape(-1, frame)
        split = middle - rate + int(np.argmin(np.mean(region ** 2, axis=1))) * frame
        parts = [wav[:split], wav[split:]]
    results = model.transcribe(audio=[(part, rate) for part in parts])
    texts = []
    for part, result in zip(parts, results or [], strict=True):
        text = str(result.text or "").strip()
        if np.any(part) and _quality_issue(part, rate, text):
            return ""
        texts.append(text)
    return " ".join(texts).strip()


def _chunked_segments(model: Any, request: TranscribeRequest) -> list[dict[str, Any]]:
    import numpy as np
    from qwen_asr.inference.utils import SAMPLE_RATE

    chunks = _split_audio(request.audio_path, SEGMENT_SECONDS)
    active = []
    pending = {}
    decoded = {}
    for index, (wav, start, end) in enumerate(chunks):
        if QUALITY_CHECKS and not np.any(wav):
            continue
        # This cache belongs to one immutable model/decoder instance. Hash the actual
        # PCM sent to it so a replaced file or different cut cannot hit a stale entry.
        key = hashlib.sha256(wav.tobytes()).digest() if CACHE_SIZE else index
        active.append((key, wav, start, end))
        if key in _transcripts:
            _transcripts.move_to_end(key)
            decoded[key] = (*_transcripts[key], {"cache_hit": True})
        else:
            pending[key] = wav
    if chunks and not active:
        # Distinguish a verified silent source from a decoder that failed to return data.
        return [{
            "source_id": request.source_id, "start_time": 0.0, "end_time": chunks[-1][2],
            "text": "", "confidence": 0.0, "engine_name": "qwen3-asr-vllm",
            "metadata": {**_segment_metadata("chunk"), "silent_pcm": True},
        }]
    if pending:
        results = model.transcribe(audio=[(wav, SAMPLE_RATE) for wav in pending.values()])
        pairs = list(zip(pending.items(), results or [], strict=True))
        for (key, wav), result in pairs:
            text = str(getattr(result, "text", "") or "").strip()
            language = str(getattr(result, "language", "") or "")
            extra = {"cache_hit": False}
            issue = _quality_issue(wav, SAMPLE_RATE, text) if QUALITY_CHECKS else ""
            if issue:
                extra["retry_reason"] = issue
                try:
                    revised = _retry_chunk(model, wav, SAMPLE_RATE)
                except Exception:
                    revised = ""
                if issue == "incomplete_phone":
                    # Competing identifiers require human confirmation even if the second looks complete.
                    extra["unresolved_asr"] = issue
                    if re.search(r"手机号码?[是为：:\s]*[1幺一][0-9零〇幺一二两三四五六七八九]{10}(?!\d)", revised):
                        text = revised
                elif revised and not _quality_issue(wav, SAMPLE_RATE, revised):
                    text = revised
                else:
                    extra["unresolved_asr"] = issue
            decoded[key] = (text, language, extra)
            if CACHE_SIZE and text and not issue:
                _transcripts[key] = (text, language)
                if len(_transcripts) > CACHE_SIZE:
                    _transcripts.popitem(last=False)

    segments = []
    for key, _, start_time, end_time in active:
        text, language, extra = decoded[key]
        if not text and not extra.get("unresolved_asr"):
            continue
        segments.append({
            "source_id": request.source_id,
            "start_time": round(start_time, 3),
            "end_time": round(end_time, 3),
            "text": text,
            "confidence": 0.0,
            "engine_name": "qwen3-asr-vllm",
            "language": language,
            "metadata": {**_segment_metadata("chunk"), "segment_seconds": SEGMENT_SECONDS, **extra},
        })
    return segments


class AlignmentWindow(BaseModel):
    unit_id: str
    start_time: float = Field(ge=0, allow_inf_nan=False)
    end_time: float = Field(gt=0, allow_inf_nan=False)
    text: str = Field(min_length=1, max_length=2048)
    language: str = "Chinese"


class AlignmentRequest(BaseModel):
    audio_path: str
    windows: list[AlignmentWindow] = Field(min_length=1, max_length=4)


@lru_cache(maxsize=1)
def _risk_aligner():
    if not RISK_ALIGNER or not Path(RISK_ALIGNER).is_dir():
        raise HTTPException(status_code=503, detail="Risk aligner unavailable")
    import torch
    from qwen_asr import Qwen3ForcedAligner

    return Qwen3ForcedAligner.from_pretrained(
        RISK_ALIGNER, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True,
    )


@app.post("/align")
def align(request: AlignmentRequest) -> dict[str, Any]:
    """Align only selected, already-transcribed windows on the same ASR device."""
    import soundfile as sf

    if not RISK_ALIGNER:
        raise HTTPException(status_code=503, detail="Risk aligner disabled")
    audio = []
    with sf.SoundFile(request.audio_path) as source:
        rate = source.samplerate
        for window in request.windows:
            if not 0 < window.end_time - window.start_time <= 30:
                raise HTTPException(status_code=422, detail="Invalid alignment window")
            if window.end_time > source.frames / rate + 0.01:
                raise HTTPException(status_code=422, detail="Window exceeds source duration")
            source.seek(round(window.start_time * rate))
            samples = source.read(round((window.end_time - window.start_time) * rate), dtype="float32")
            if samples.ndim > 1:
                samples = samples.mean(axis=1)
            audio.append((samples, rate))
    with _infer_lock:
        results = _risk_aligner().align(
            audio=audio, text=[item.text for item in request.windows],
            language=[item.language or "Chinese" for item in request.windows],
        )
    return {"windows": [
        {"unit_id": window.unit_id, "words": [
            {"text": word.text, "start": word.start_time, "end": word.end_time}
            for word in result
        ]}
        for window, result in zip(request.windows, results, strict=True)
    ]}


@app.post("/transcribe")
async def transcribe(request: TranscribeRequest) -> dict[str, Any]:
    # 同步 GPU 推理放进线程池，避免阻塞事件循环（/health 等请求在转写期间仍可响应）。
    return await run_in_threadpool(_transcribe_sync, request)


def _transcribe_sync(request: TranscribeRequest) -> dict[str, Any]:
    model = load_model()
    use_time_stamps = bool(RETURN_TIME_STAMPS and FORCED_ALIGNER)
    with _infer_lock:
        if SEGMENT_SECONDS > 0 and not use_time_stamps:
            return {
                "provider": "qwen_asr",
                "model": MODEL_PATH,
                "backend": "vllm",
                "segments": _chunked_segments(model, request),
            }
        results = model.transcribe(audio=request.audio_path, return_time_stamps=use_time_stamps)

    segments = []
    if results:
        result = results[0]
        text = str(getattr(result, "text", "") or "").strip()
        language = str(getattr(result, "language", "") or "")
        for item in _alignment_items(result):
            item_text = _item_text(item)
            if not item_text:
                continue
            start_time, end_time = _item_bounds(item, 0.0, request.duration_seconds)
            segments.append(
                {
                    "source_id": request.source_id,
                    "start_time": start_time,
                    "end_time": end_time,
                    "text": item_text,
                    "confidence": 0.0,
                    "engine_name": "qwen3-asr-vllm",
                    "language": language,
                    "metadata": _segment_metadata("forced_alignment"),
                }
            )
        if text and not segments:
            segments.append(
                {
                    "source_id": request.source_id,
                    "start_time": 0.0,
                    "end_time": request.duration_seconds,
                    "text": text,
                    "confidence": 0.0,
                    "engine_name": "qwen3-asr-vllm",
                    "language": language,
                    "metadata": _segment_metadata("whole_audio"),
                }
            )

    return {
        "provider": "qwen_asr",
        "model": MODEL_PATH,
        "backend": "vllm",
        "segments": segments,
    }
