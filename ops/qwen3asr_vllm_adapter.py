from __future__ import annotations

import os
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
    }


@app.get("/ready")
async def ready() -> dict[str, Any]:
    try:
        load_model()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "status": "ready",
        "service": "qwen3-asr-vllm-adapter",
        "model": MODEL_PATH,
        "backend": "vllm",
        "loaded": True,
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


def _chunked_segments(model: Any, request: TranscribeRequest) -> list[dict[str, Any]]:
    from qwen_asr.inference.utils import SAMPLE_RATE

    chunks = _split_audio(request.audio_path, SEGMENT_SECONDS)
    results = model.transcribe(audio=[(chunk, SAMPLE_RATE) for chunk, _, _ in chunks])
    segments = []
    for (_, start_time, end_time), result in zip(chunks, results or [], strict=True):
        text = str(getattr(result, "text", "") or "").strip()
        if not text:
            continue
        segments.append(
            {
                "source_id": request.source_id,
                "start_time": round(start_time, 3),
                "end_time": round(end_time, 3),
                "text": text,
                "confidence": 0.9,
                "engine_name": "qwen3-asr-vllm",
                "language": str(getattr(result, "language", "") or ""),
                "metadata": {**_segment_metadata("chunk"), "segment_seconds": SEGMENT_SECONDS},
            }
        )
    return segments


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
                    "confidence": 0.9,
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
                    "confidence": 0.9,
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
