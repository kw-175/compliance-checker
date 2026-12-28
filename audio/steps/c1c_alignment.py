"""Refine only ASR windows containing evidence. Keep character offsets in the original transcript."""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Any

import httpx

from audio.config.settings import Settings
from audio.models.schemas import ASRSegment, NormalizedAudioRecord
from common.resource_budget import model_permit

logger = logging.getLogger(__name__)


def run(segments: list[ASRSegment]) -> list[ASRSegment]:
    # Retain the ASR cuts until evidence is available from the text service.
    return [segment.model_copy() for segment in segments]


def word_spans(segment: dict, words: list[dict]) -> list[dict]:
    """Match the entire token sequence in order, including repeated words and digits."""
    text = segment["text"]
    offsets = [i for i, char in enumerate(text) if char.isalnum() or char == "'"]
    expected = "".join(text[i] for i in offsets)
    base = segment["start_time"]
    cursor = 0
    previous = 0.0
    spans = []
    for word in words:
        token = str(word["text"])
        start, end = float(word["start"]), float(word["end"])
        if not token or not expected.startswith(token, cursor):
            return []
        if not (math.isfinite(end) and previous <= start <= end <= segment["end_time"] - base + 0.1):
            return []
        stop = cursor + len(token)
        spans.append({
            "text_start": segment["text_start"] + offsets[cursor],
            "text_end": segment["text_start"] + offsets[stop - 1] + 1,
            "start_time": round(base + start, 3),
            "end_time": min(round(base + end, 3), segment["end_time"]),
        })
        cursor = stop
        previous = start
    return spans if cursor == len(expected) else []


def refine(
    documents: list[dict], normalized: list[NormalizedAudioRecord],
    governance: dict[str, list[dict[str, Any]]], settings: Settings,
) -> None:
    if not settings.audio_risk_alignment_enabled or not settings.qwen_asr_endpoint:
        return
    ranges = defaultdict(list)
    for event in governance["evidence"]:
        ranges[event["doc_id"]].append(event.get("primary_span") or {})
    for plan in governance["redaction_plan"]:
        ranges[plan["doc_id"]].extend(plan.get("redaction_targets") or [])
    paths = {record.source_id: record.normalized_path for record in normalized}
    url = settings.qwen_asr_endpoint.rsplit("/", 1)[0] + "/align"
    for document in documents:
        source = document["source_id"]
        targets = ranges.get(source, [])
        selected = [
            segment for segment in document["segments"]
            if segment["metadata"].get("timestamp_granularity") == "chunk"
            and segment["text"].strip() and 0 < segment["end_time"] - segment["start_time"] <= 30
            and any(
                isinstance(span.get("start"), int) and isinstance(span.get("end"), int)
                and span["end"] > segment["text_start"] and span["start"] < segment["text_end"]
                for span in targets
            )
        ]
        for index in range(0, len(selected), 4):
            batch = selected[index:index + 4]
            windows = [
                {key: segment[key] for key in ("unit_id", "start_time", "end_time", "text", "language")}
                for segment in batch
            ]
            try:
                with model_permit("asr", timeout=settings.qwen_asr_timeout_seconds) as permit:
                    response = httpx.post(
                        url, json={"audio_path": paths[source], "windows": windows}, timeout=permit.remaining(),
                    )
                    response.raise_for_status()
                rows = response.json()["windows"]
                if [row["unit_id"] for row in rows] != [segment["unit_id"] for segment in batch]:
                    raise ValueError("Unexpected alignment IDs")
                for segment, row in zip(batch, rows, strict=True):
                    segment["word_spans"] = word_spans(segment, row["words"])
            except (httpx.HTTPError, ValueError, KeyError, TypeError, TimeoutError, OSError) as exc:
                logger.warning("Keeping estimated timestamps for %s (%s)", source, type(exc).__name__)
                break


def aligned_times(segments: list[dict], start: int, end: int) -> tuple[float, float] | None:
    """Use a measured interval only if every intersected chunk has matching tokens."""
    matched = []
    for segment in segments:
        words = [
            word for word in segment.get("word_spans", [])
            if word["text_end"] > start and word["text_start"] < end
        ]
        if not words:
            return None
        matched.extend(words)
    if not matched or matched[-1]["end_time"] <= matched[0]["start_time"]:
        return None
    return matched[0]["start_time"], matched[-1]["end_time"]
