"""Scene windows and clip windows for video compliance analysis."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops

from video.domain.models import FrameReference

_MIN_CHANGED_PIXELS = 4


def frame_digest(frame: FrameReference) -> str:
    """Identify the materialized sample. Never use a reduced thumbnail as proof of equality."""
    try:
        return hashlib.sha256(Path(frame.image_uri).read_bytes()).hexdigest()
    except OSError:
        return ""


def _pixel_change(left: FrameReference, right: FrameReference) -> Image.Image | None:
    try:
        with Image.open(left.image_uri) as a, Image.open(right.image_uri) as b:
            if a.size != b.size:
                return None
            difference = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
    except OSError:
        return None
    red, green, blue = difference.split()
    return ImageChops.lighter(ImageChops.lighter(red, green), blue)


def only_codec_noise(left: FrameReference, right: FrameReference) -> bool:
    """Guard thumbnail similarity against a changed glyph or small code."""
    peak = _pixel_change(left, right)
    return peak is not None and sum(peak.histogram()[25:]) < _MIN_CHANGED_PIXELS


def _local_change(left: FrameReference, right: FrameReference) -> bool:
    """Find localized edits on mostly stationary frames that a global mean dilutes."""
    if not left.metadata["frame_sha256"] or not right.metadata["frame_sha256"]:
        return True
    if left.metadata["frame_sha256"] == right.metadata["frame_sha256"]:
        return False
    peak = _pixel_change(left, right)
    if peak is None:
        return True
    # Ignore isolated codec speckles. Large moving regions remain on the
    # regular visual-change and periodic sampling paths.
    strong = peak.point([0] * 40 + [255] * 216)
    bounds = strong.getbbox()
    if not bounds:
        return False
    x1, y1, x2, y2 = bounds
    return ((x2 - x1) * (y2 - y1) <= peak.width * peak.height * 0.55
            and strong.histogram()[255] >= _MIN_CHANGED_PIXELS)


def frame_change_scores(frames: list[FrameReference]) -> list[float]:
    """Share adjacent-frame differences between scene detection and sampling."""
    if len(frames) < 2:
        return [0.0] * len(frames)
    previous = _thumbnail_vector(Path(frames[0].image_uri))
    scores = [0.0]
    for frame in frames[1:]:
        current = _thumbnail_vector(Path(frame.image_uri))
        scores.append(_mean_abs_diff(previous, current))
        previous = current
    return scores


def detect_scene_windows(
    frames: list[FrameReference],
    change_threshold: float = 0.18,
    min_scene_duration_ms: int = 1000,
    *,
    change_scores: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Build lightweight scene windows from sampled frame visual differences."""
    if not frames:
        return []
    if len(frames) == 1:
        return [_scene_record(0, frames, 0, 0.0, "single_frame")]

    scores = frame_change_scores(frames) if change_scores is None else change_scores
    boundaries = [0]
    last_boundary_ms = frames[0].pts_ms
    for index in range(1, len(frames)):
        score = scores[index]
        elapsed = frames[index].pts_ms - last_boundary_ms
        if score >= change_threshold and elapsed >= min_scene_duration_ms:
            boundaries.append(index)
            last_boundary_ms = frames[index].pts_ms
    if boundaries[-1] != len(frames):
        boundaries.append(len(frames))

    scenes: list[dict[str, Any]] = []
    for scene_index, start_index in enumerate(boundaries[:-1]):
        end_exclusive = boundaries[scene_index + 1]
        end_index = max(start_index, end_exclusive - 1)
        reason = "scene_change" if scene_index > 0 else "start"
        scenes.append(_scene_record(scene_index, frames, start_index, scores[start_index], reason, end_index=end_index))
    return scenes


def build_clip_windows(
    frames: list[FrameReference],
    scene_windows: list[dict[str, Any]] | None = None,
    max_window_ms: int = 5000,
    overlap_ms: int = 1000,
) -> list[dict[str, Any]]:
    """Split scenes into bounded clip windows for short temporal moderation."""
    if not frames:
        return []
    frame_by_id = {frame.frame_id: frame for frame in frames}
    sources = scene_windows or [_scene_record(0, frames, 0, 0.0, "all_frames", end_index=len(frames) - 1)]
    windows: list[dict[str, Any]] = []
    for scene in sources:
        scene_frame_ids = [item for item in scene.get("frame_ids", []) if item in frame_by_id]
        if not scene_frame_ids:
            continue
        scene_frames = [frame_by_id[frame_id] for frame_id in scene_frame_ids]
        scene_start = int(scene.get("start_ms", scene_frames[0].pts_ms) or 0)
        scene_end = int(scene.get("end_ms", _frame_end_ms(scene_frames[-1])) or 0)
        step = max(1, max_window_ms - max(0, overlap_ms))
        cursor = scene_start
        while cursor < scene_end:
            window_end = min(scene_end, cursor + max_window_ms)
            window_frames = [
                frame for frame in scene_frames
                if frame.pts_ms < window_end and _frame_end_ms(frame) > cursor
            ]
            if window_frames:
                windows.append({
                    "window_id": f"clip_{len(windows) + 1:04d}",
                    "scene_id": scene.get("scene_id", ""),
                    "start_ms": cursor,
                    "end_ms": window_end,
                    "frame_ids": [frame.frame_id for frame in window_frames],
                    "frame_count": len(window_frames),
                    "source": "scene_window",
                })
            if window_end >= scene_end:
                break
            cursor += step
    return windows


def select_evenly_spaced_frames(frames: list[FrameReference], max_frames: int) -> list[FrameReference]:
    """Select a bounded set of representative frames without changing order."""
    if max_frames <= 0 or len(frames) <= max_frames:
        return list(frames)
    if max_frames == 1:
        return [frames[len(frames) // 2]]
    indexes = [
        round(index * (len(frames) - 1) / (max_frames - 1))
        for index in range(max_frames)
    ]
    selected: list[FrameReference] = []
    seen: set[int] = set()
    for index in indexes:
        if index in seen:
            continue
        seen.add(index)
        selected.append(frames[index])
    return selected


def build_adaptive_analysis_plan(
    frames: list[FrameReference],
    scene_windows: list[dict[str, Any]] | None = None,
    *,
    enabled: bool = True,
    target_fps: float = 1.0,
    max_gap_ms: int = 1000,
    scene_keyframes: int = 3,
    change_threshold: float = 0.12,
    local_change_enabled: bool = True,
    change_scores: list[float] | None = None,
) -> tuple[list[FrameReference], dict[str, Any]]:
    """Select frames for heavyweight picture analysis while retaining timeline coverage.

    All sampled frames remain available for clip moderation, tracking, and rendering.
    Frames omitted from heavyweight analysis explicitly reference a prior selected
    frame so the existing temporal aggregation path can expand cached results.
    """
    if not frames:
        return [], _analysis_plan_report([], [], enabled, target_fps, max_gap_ms, {})

    for frame in frames:
        frame.metadata["frame_sha256"] = frame_digest(frame)
        for key in (
            "analysis_selected",
            "analysis_reasons",
            "picture_api_submitted",
            "cached_from_frame_id",
            "cache_reason",
            "cache_distance",
        ):
            frame.metadata.pop(key, None)

    if not enabled:
        for frame in frames:
            frame.metadata["analysis_selected"] = True
            frame.metadata["analysis_reasons"] = ["adaptive_sampling_disabled"]
        return list(frames), _analysis_plan_report(
            frames,
            frames,
            enabled,
            target_fps,
            max_gap_ms,
            {frame.frame_id: {"adaptive_sampling_disabled"} for frame in frames},
        )

    reasons: dict[str, set[str]] = {}

    def _select(frame: FrameReference, reason: str) -> None:
        reasons.setdefault(frame.frame_id, set()).add(reason)

    _select(frames[0], "timeline_start")
    _select(frames[-1], "timeline_end")

    interval_ms = 0
    if target_fps > 0:
        interval_ms = max(1, int(round(1000.0 / target_fps)))
    if max_gap_ms > 0:
        interval_ms = min(interval_ms, max_gap_ms) if interval_ms else max_gap_ms
    if interval_ms > 0:
        last_pts = frames[0].pts_ms
        for previous, frame in zip(frames, frames[1:]):
            # On a variable-rate timeline the next sample may overshoot the
            # maximum allowed gap. Take the preceding sample while still in range.
            if max_gap_ms > 0 and frame.pts_ms - last_pts > max_gap_ms and previous.pts_ms > last_pts:
                _select(previous, "gap_coverage")
                last_pts = previous.pts_ms
            if frame.pts_ms - last_pts >= interval_ms:
                _select(frame, "periodic_coverage")
                last_pts = frame.pts_ms

    frame_by_id = {frame.frame_id: frame for frame in frames}
    for scene in scene_windows or []:
        scene_frames = [
            frame_by_id[frame_id]
            for frame_id in scene.get("frame_ids", [])
            if frame_id in frame_by_id
        ]
        for frame in select_evenly_spaced_frames(scene_frames, max(1, scene_keyframes)):
            _select(frame, "scene_keyframe")

    if change_threshold > 0 and len(frames) > 1:
        scores = frame_change_scores(frames) if change_scores is None else change_scores
        for index in range(1, len(frames)):
            if scores[index] >= change_threshold:
                _select(frames[index], "visual_change")

    if local_change_enabled:
        for left, right in zip(frames, frames[1:]):
            if right.frame_id not in reasons and _local_change(left, right):
                _select(right, "local_change")

    selected = [frame for frame in frames if frame.frame_id in reasons]
    selected_ids = {frame.frame_id for frame in selected}
    previous_selected = selected[0]
    for frame in frames:
        if frame.frame_id in selected_ids:
            frame.metadata["analysis_selected"] = True
            frame.metadata["analysis_reasons"] = sorted(reasons[frame.frame_id])
            previous_selected = frame
            continue
        frame.metadata["analysis_selected"] = False
        frame.metadata["cached_from_frame_id"] = previous_selected.frame_id
        frame.metadata["cache_reason"] = "adaptive_sampling"

    return selected, _analysis_plan_report(frames, selected, enabled, target_fps, max_gap_ms, reasons)


def _analysis_plan_report(
    frames: list[FrameReference],
    selected: list[FrameReference],
    enabled: bool,
    target_fps: float,
    max_gap_ms: int,
    reasons: dict[str, set[str]],
) -> dict[str, Any]:
    gaps = [
        right.pts_ms - left.pts_ms
        for left, right in zip(selected, selected[1:])
    ]
    reason_counts = Counter(
        reason
        for frame_reasons in reasons.values()
        for reason in frame_reasons
    )
    sampled_count = len(frames)
    selected_count = len(selected)
    return {
        "enabled": enabled,
        "target_fps": target_fps,
        "configured_max_gap_ms": max_gap_ms,
        "sampled_frame_count": sampled_count,
        "planned_analysis_frame_count": selected_count,
        "avoided_picture_api_calls_before_duplicate_cache": max(0, sampled_count - selected_count),
        "planned_reduction_ratio": round(1.0 - selected_count / max(1, sampled_count), 4),
        "max_observed_analysis_gap_ms": max(gaps, default=0),
        "selection_reasons": dict(reason_counts),
    }


def _scene_record(
    scene_index: int,
    frames: list[FrameReference],
    start_index: int,
    change_score: float,
    reason: str,
    end_index: int | None = None,
) -> dict[str, Any]:
    end_index = len(frames) - 1 if end_index is None else end_index
    start_frame = frames[start_index]
    end_frame = frames[end_index]
    return {
        "scene_id": f"scene_{scene_index + 1:04d}",
        "start_ms": start_frame.pts_ms,
        "end_ms": _frame_end_ms(end_frame),
        "start_frame_id": start_frame.frame_id,
        "end_frame_id": end_frame.frame_id,
        "frame_ids": [frame.frame_id for frame in frames[start_index:end_index + 1]],
        "frame_count": max(0, end_index - start_index + 1),
        "change_score": round(float(change_score), 6),
        "boundary_reason": reason,
    }


def _frame_end_ms(frame: FrameReference) -> int:
    return frame.pts_ms + max(1, int(frame.metadata.get("duration_ms", 0) or 0))


def _thumbnail_vector(path: Path, size: int = 32) -> list[int]:
    try:
        with Image.open(path) as image:
            return list(image.convert("L").resize((size, size)).tobytes())
    except Exception:
        return []


def _mean_abs_diff(left: list[int], right: list[int]) -> float:
    if not left or not right:
        return 0.0
    total = min(len(left), len(right))
    return sum(abs(left[index] - right[index]) for index in range(total)) / (255.0 * total)
