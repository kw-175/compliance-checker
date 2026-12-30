"""Reusable service helpers for the video compliance pipeline."""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from audio.config.settings import get_settings as get_audio_settings
from audio.models.schemas import Decision as AudioDecision
from audio.models.schemas import RenderStrategy
from audio.pipeline import AudioCompliancePipeline
from audio.text_api_bridge import AudioTextApiBridgeExecutor
from audio.steps import load_jsonl, run_command
from picture.domain.enums import DecisionType as PictureDecisionType
from picture.domain.enums import RedactionMode
from picture.domain.enums import RouteType
from picture.domain.models import BBox, PictureFinding, PictureJob, RedactionOperation, RegionMask
from picture.providers.redaction.opencv_redactor import OpenCVRedactor
from video.application.media_observation import MediaObservation
from video.application.picture_api_client import PictureApiConfig, PictureComplianceApiClient
from video.application.scene_sampling import frame_digest, only_codec_noise
from video.domain.enums import VideoDecisionType, VideoRouteType
from video.domain.models import FrameReference, TimeSpan, VideoActionPlan, VideoFinding, VideoPolicyResult, VideoSegment

logger = logging.getLogger(__name__)

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_ANIMATED_SUFFIXES = {".gif", ".webp", ".png"}
_VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}


@dataclass
class SequenceBundle:
    """Materialized frame sequence used by the video pipeline."""

    source_kind: str
    frames: list[FrameReference]
    frame_durations_ms: list[int]
    total_input_frames: int
    total_duration_ms: int
    source_path: str = ""
    fps: float = 0.0
    has_native_audio: bool = False
    media_info: dict[str, object] = field(default_factory=dict)


def write_json(record: object, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        if hasattr(record, "model_dump_json"):
            handle.write(record.model_dump_json(indent=2))
        else:
            json.dump(record, handle, indent=2, ensure_ascii=False)


def write_jsonl(records: list[object], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for record in records:
            if hasattr(record, "model_dump_json"):
                handle.write(record.model_dump_json() + "\n")
            else:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def prepare_input_source(input_path: str, output_dir: Path) -> str:
    source = Path(input_path)
    if not source.exists():
        raise FileNotFoundError(f"Input path not found: {source}")
    if source.is_dir():
        return str(source.resolve())

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / source.name
    shutil.copy2(source, destination)
    return str(destination.resolve())


def load_sequence(
    input_path: str,
    output_dir: Path,
    frame_stride: int = 1,
    sample_fps: float = 0.0,
    max_frames: int = 0,
    default_frame_duration_ms: int = 250,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    observer: MediaObservation | None = None,
) -> SequenceBundle:
    source = Path(input_path)
    if source.is_dir():
        if observer is not None:
            observer.set_source_kind("frame_directory")
            _mark_non_container_media_operations(observer)
        return _load_from_directory(source, output_dir, max(1, frame_stride), max(0, max_frames), max(1, default_frame_duration_ms))
    if source.suffix.lower() in _VIDEO_SUFFIXES:
        if observer is not None:
            observer.set_source_kind("video_container")
        return _load_from_video_container(
            source,
            output_dir,
            max(1, frame_stride),
            max(0.0, sample_fps),
            max(0, max_frames),
            max(1, default_frame_duration_ms),
            ffmpeg_bin,
            ffprobe_bin,
            observer,
        )
    if observer is not None:
        observer.set_source_kind("animated_image")
        _mark_non_container_media_operations(observer)
    return _load_from_animated_image(source, output_dir, max(1, frame_stride), max(0, max_frames), max(1, default_frame_duration_ms))


def _mark_non_container_media_operations(observer: MediaObservation) -> None:
    for operation in ("probe", "frame_decode", "native_audio_extract"):
        observer.mark_not_applicable(operation, "source_kind_not_video_container")


def _load_from_directory(source: Path, output_dir: Path, frame_stride: int, max_frames: int, default_frame_duration_ms: int) -> SequenceBundle:
    candidates = [path for path in sorted(source.iterdir()) if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES]
    if not candidates:
        raise ValueError(f"No image frames found in directory: {source}")
    if max_frames:
        frame_stride = max(frame_stride, math.ceil(len(candidates) / max_frames))

    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    selected: list[tuple[int, Path]] = []
    for index, path in enumerate(candidates):
        if index % frame_stride != 0:
            continue
        selected.append((index, path))

    frame_refs: list[FrameReference] = []
    durations: list[int] = []
    for sampled_index, (source_index, path) in enumerate(selected):
        destination = frames_dir / f"{source.stem}_frame_{sampled_index:05d}.png"
        with Image.open(path) as image:
            image.convert("RGB").save(destination)
        next_source_index = selected[sampled_index + 1][0] if sampled_index + 1 < len(selected) else len(candidates)
        duration_ms = max(1, next_source_index - source_index) * default_frame_duration_ms
        pts_ms = source_index * default_frame_duration_ms
        frame_refs.append(FrameReference(frame_index=sampled_index, pts_ms=pts_ms, image_uri=str(destination.resolve()), metadata={"source_index": source_index, "duration_ms": duration_ms, "source_path": str(path.resolve())}))
        durations.append(duration_ms)

    return SequenceBundle("frame_directory", frame_refs, durations, len(candidates), len(candidates) * default_frame_duration_ms, str(source.resolve()))


def _load_from_animated_image(source: Path, output_dir: Path, frame_stride: int, max_frames: int, default_frame_duration_ms: int) -> SequenceBundle:
    if source.suffix.lower() not in _ANIMATED_SUFFIXES:
        raise ValueError(
            f"Unsupported video source '{source.suffix}'. Current runtime supports animated GIF/WebP/APNG, frame directories, or FFmpeg-backed video containers."
        )

    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    frame_refs: list[FrameReference] = []
    frame_durations: list[int] = []
    pts_ms = 0
    total_frames = 0
    pending_duration = 0

    with Image.open(source) as image:
        n_frames = getattr(image, "n_frames", 1)
        if max_frames:
            frame_stride = max(frame_stride, math.ceil(n_frames / max_frames))
        for source_index in range(n_frames):
            image.seek(source_index)
            frame = image.convert("RGB")
            duration_ms = max(1, int(image.info.get("duration") or default_frame_duration_ms))
            pending_duration += duration_ms
            total_frames += 1
            if source_index % frame_stride != 0:
                continue
            output_path = frames_dir / f"{source.stem}_frame_{len(frame_refs):05d}.png"
            frame.save(output_path)
            frame_refs.append(FrameReference(frame_index=len(frame_refs), pts_ms=pts_ms, image_uri=str(output_path.resolve()), metadata={"source_index": source_index, "duration_ms": pending_duration}))
            frame_durations.append(pending_duration)
            pts_ms += pending_duration
            pending_duration = 0

    if pending_duration and frame_durations:
        frame_durations[-1] += pending_duration
        frame_refs[-1].metadata["duration_ms"] = frame_durations[-1]
    if not frame_refs:
        raise ValueError(f"No frames were sampled from source: {source}")

    return SequenceBundle("animated_image", frame_refs, frame_durations, total_frames, sum(frame_durations), str(source.resolve()))


def _load_from_video_container(
    source: Path,
    output_dir: Path,
    frame_stride: int,
    sample_fps: float,
    max_frames: int,
    default_frame_duration_ms: int,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    observer: MediaObservation | None = None,
) -> SequenceBundle:
    metadata = probe_media(source, ffprobe_bin=ffprobe_bin, observer=observer)
    if not metadata:
        raise RuntimeError("FFmpeg/ffprobe metadata probing failed. Install FFmpeg and ensure ffprobe is available in PATH.")
    fps = float(metadata.get("fps", 0.0) or 0.0)
    if sample_fps > 0 and fps > 0:
        frame_stride = max(frame_stride, int(round(fps / sample_fps)))
    input_frame_count = int(metadata.get("frame_count", 0) or 0)
    if input_frame_count <= 0 and fps > 0:
        input_frame_count = int(round((int(metadata.get("duration_ms", 0) or 0) / 1000.0) * fps))
    if max_frames and input_frame_count > 0:
        # Increase the stride instead of asking FFmpeg for only the first N frames.
        # This preserves full-timeline coverage for long videos.
        frame_stride = max(frame_stride, math.ceil(input_frame_count / max_frames))

    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    pattern = frames_dir / f"{source.stem}_frame_%05d.png"
    if observer is not None:
        observer.record_attempt("frame_decode")
    try:
        result = run_command([
            ffmpeg_bin,
            "-y",
            "-i",
            str(source),
            "-vf",
            f"select=not(mod(n\\,{frame_stride})),showinfo",
            "-vsync",
            "vfr",
            str(pattern),
        ], timeout=600)
    except Exception:
        if observer is not None:
            observer.record_failure("frame_decode", "exception")
        raise
    if result is None:
        if observer is not None:
            observer.record_failure("frame_decode", "command_returned_none")
        raise RuntimeError("FFmpeg frame extraction failed. Install FFmpeg or verify the input container is readable.")

    try:
        extracted = sorted(frames_dir.glob(f"{source.stem}_frame_*.png"))
    except Exception:
        if observer is not None:
            observer.record_failure("frame_decode", "extracted_frame_scan_failed")
        raise
    if not extracted:
        if observer is not None:
            observer.record_failure("frame_decode", "no_extracted_frames")
        raise RuntimeError(f"No frames were extracted from video source: {source}")
    if observer is not None:
        observer.record_success("frame_decode")

    total_duration_ms = int(metadata.get("duration_ms", 0) or 0)
    sampled_frame_duration_ms = max(1, int(round((1000.0 / fps) * frame_stride))) if fps > 0 else default_frame_duration_ms

    frame_refs: list[FrameReference] = []
    durations: list[int] = []
    # Read presentation times from the same FFmpeg pass as the PNGs. A
    # partial log cannot be zipped onto files: one dropped entry shifts all masks.
    native = _decoded_timeline(getattr(result, "stderr", "") or "", len(extracted), total_duration_ms)
    if native:
        timestamps, ticks, time_base = native
    else:
        timestamps = [index * sampled_frame_duration_ms for index in range(len(extracted))]
    end_ms = total_duration_ms or timestamps[-1] + sampled_frame_duration_ms
    for index, path in enumerate(extracted):
        pts_ms = timestamps[index]
        next_ms = timestamps[index + 1] if index + 1 < len(timestamps) else end_ms
        duration_ms = max(1, next_ms - pts_ms)
        info = {
            "source_index": index * frame_stride, "duration_ms": duration_ms,
            "source_path": str(source.resolve()), "sample_frame_stride": frame_stride, "sample_fps": sample_fps,
            "timing_source": "ffmpeg_pts" if native else "estimated_fps",
        }
        if native:
            info.update(pts=ticks[index], time_base=time_base)
        frame_refs.append(FrameReference(frame_index=index, pts_ms=pts_ms, image_uri=str(path.resolve()), metadata=info))
        durations.append(duration_ms)

    return SequenceBundle(
        "video_container",
        frame_refs,
        durations,
        int(metadata.get("frame_count", len(extracted)) or len(extracted)),
        total_duration_ms or sum(durations),
        str(source.resolve()),
        fps,
        bool(metadata.get("has_audio", False)),
        media_info=metadata,
    )


def _decoded_timeline(log: str, count: int, duration_ms: int) -> tuple[list[int], list[int], str] | None:
    bases = re.findall(r"\[Parsed_showinfo_[^\]]+\]\s+config in time_base:\s*(\d+)/(\d+)", log)
    rows = re.findall(r"\[Parsed_showinfo_[^\]]+\]\s+n:\s*(\d+)\s+pts:\s*(-?\d+)", log)
    if len(bases) != 1 or len(rows) != count or not rows:
        return None
    numerator, denominator = map(int, bases[0])
    if not numerator or not denominator or any(int(row[0]) != index for index, row in enumerate(rows)):
        return None
    ticks = [int(row[1]) for row in rows]
    times = [round((tick - ticks[0]) * numerator * 1000 / denominator) for tick in ticks]
    if any(a >= b for a, b in zip(times, times[1:])) or (duration_ms > 0 and times[-1] >= duration_ms):
        return None
    return times, ticks, f"{numerator}/{denominator}"


def _parse_fraction(raw: str | None) -> float:
    if not raw:
        return 0.0
    text = str(raw)
    if "/" in text:
        left, right = text.split("/", 1)
        try:
            numerator = float(left)
            denominator = float(right)
            return numerator / denominator if denominator else 0.0
        except ValueError:
            return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def probe_media(
    path: Path,
    ffprobe_bin: str = "ffprobe",
    observer: MediaObservation | None = None,
) -> dict[str, object]:
    if observer is not None:
        observer.record_attempt("probe")
    try:
        result = run_command([ffprobe_bin, "-v", "error", "-show_streams", "-show_format", "-print_format", "json", str(path)], timeout=120)
    except Exception:
        if observer is not None:
            observer.record_failure("probe", "exception")
        raise
    if result is None:
        if observer is not None:
            observer.record_failure("probe", "command_returned_none")
        return {}
    try:
        payload = json.loads(result.stdout)
    except Exception:
        logger.warning("ffprobe output parse failed for %s", path)
        if observer is not None:
            observer.record_failure("probe", "json_parse_failed")
        return {}
    if not isinstance(payload, dict):
        logger.warning("ffprobe output was not a JSON object for %s", path)
        if observer is not None:
            observer.record_failure("probe", "json_not_object")
        return {}
    if observer is not None:
        observer.record_success("probe")

    streams = payload.get("streams", [])
    video_stream = next((stream for stream in streams if stream.get("codec_type") == "video"), {})
    audio_stream = next((stream for stream in streams if stream.get("codec_type") == "audio"), {})
    fmt = payload.get("format", {})
    duration_raw = fmt.get("duration") or video_stream.get("duration") or 0.0
    try:
        duration_ms = int(round(float(duration_raw) * 1000))
    except Exception:
        duration_ms = 0
    try:
        frame_count = int(video_stream.get("nb_frames") or 0)
    except Exception:
        frame_count = 0
    return {
        "fps": _parse_fraction(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate")),
        "duration_ms": duration_ms,
        "frame_count": frame_count,
        "width": int(video_stream.get("width", 0) or 0),
        "height": int(video_stream.get("height", 0) or 0),
        "has_audio": bool(audio_stream),
        "video_codec": str(video_stream.get("codec_name", "")),
        "audio_codec": str(audio_stream.get("codec_name", "")),
    }


def extract_audio_track(
    video_path: str,
    output_dir: Path,
    ffmpeg_bin: str = "ffmpeg",
    observer: MediaObservation | None = None,
) -> str | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    target_path = output_dir / (Path(video_path).stem + "_audio.wav")
    if observer is not None:
        observer.record_attempt("native_audio_extract")
    try:
        result = run_command([
            ffmpeg_bin,
            "-y",
            "-i",
            video_path,
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(target_path),
        ], timeout=600)
    except Exception:
        if observer is not None:
            observer.record_failure("native_audio_extract", "exception")
        raise
    if result is None or not target_path.exists():
        if observer is not None:
            observer.record_failure(
                "native_audio_extract",
                "command_returned_none" if result is None else "output_missing",
            )
        logger.warning("Native audio extraction failed for %s", video_path)
        return None
    if observer is not None:
        observer.record_success("native_audio_extract")
    return str(target_path.resolve())


def is_silent_native_audio(path: str) -> bool:
    """Skip ASR only for a complete, nonempty, all-zero PCM16 extraction."""
    try:
        with wave.open(path, "rb") as stream:
            if stream.getsampwidth() != 2 or stream.getnchannels() != 1 or stream.getcomptype() != "NONE":
                return False
            remaining = stream.getnframes()
            if remaining <= 0:
                return False
            while remaining:
                count = min(remaining, 32768)
                block = stream.readframes(count)
                if len(block) != count * 2 or block.strip(b"\0"):
                    return False
                remaining -= count
            return True
    except (OSError, EOFError, wave.Error):
        return False


def analyze_frames(
    frames: list[FrameReference],
    tenant_id: str,
    profile: str,
    options: dict[str, object] | None = None,
    max_workers: int = 1,
    picture_api_config: PictureApiConfig | None = None,
    analysis_frames: list[FrameReference] | None = None,
    observer: object | None = None,
) -> list[PictureJob]:
    options = dict(options or {})
    frame_options = {
        "route_hint": str(options.get("route_hint", "auto")),
        "redaction_mode_text": str(options.get("redaction_mode_text", "black_box")),
        "redaction_mode_face": str(options.get("redaction_mode_face", "gaussian_blur")),
    }
    for key in (
        "_runtime_root_task_id",
        "_runtime_parent_task_id",
        "enable_total_compliance",
        "enable_text_privacy_detection",
        "enable_text_content_detection",
        "enable_visual_safety_detection",
        "enable_visual_sensitive_object_detection",
        "disable_ocr",
        "disable_visual_safety",
        "disable_visual_sensitive_objects",
        "ordinary_dataset_enabled",
        "restricted_dataset_enabled",
        "privacy_operator_ids",
        "privacy_target_types",
        "content_safety_operator_ids",
        "content_safety_target_labels",
        "visual_safety_operator_ids",
        "visual_safety_target_labels",
        "visual_sensitive_object_operator_ids",
        "visual_sensitive_object_types",
        "picture_mode",
        "ocr_image_block",
    ):
        if key in options:
            frame_options[key] = options[key]
    candidate_frames = list(analysis_frames) if analysis_frames is not None else list(frames)
    if not candidate_frames:
        return []
    workers = max(1, min(max_workers, len(candidate_frames)))
    client = PictureComplianceApiClient(picture_api_config)
    if observer is not None:
        _attach_picture_api_observer(client, observer)
    client.check_health()
    skip_duplicates = bool(options.get("skip_duplicate_frames", True))
    threshold = options.get("frame_difference_threshold")
    diff_threshold = 0.02 if threshold is None or threshold == "" else float(threshold)
    submission_frames = _select_submission_frames(candidate_frames, diff_threshold) if skip_duplicates else candidate_frames
    for frame in submission_frames:
        frame.metadata["picture_api_submitted"] = True
    if len(submission_frames) < len(frames):
        logger.info(
            "Video frame planning/cache reduced picture API calls from %s sampled frames to %s submissions",
            len(frames),
            len(submission_frames),
        )

    def _run(frame: FrameReference) -> PictureJob:
        return client.run_frame(
            image_uri=frame.image_uri,
            tenant_id=tenant_id,
            profile=profile,
            options=frame_options,
        )

    if workers == 1:
        unique_results = [_run(frame) for frame in submission_frames]
        return _expand_cached_frame_results(frames, submission_frames, unique_results)

    workers = max(1, min(workers, len(submission_frames)))
    results: list[PictureJob | None] = [None] * len(submission_frames)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {executor.submit(_run, frame): index for index, frame in enumerate(submission_frames)}
        for future in as_completed(future_map):
            results[future_map[future]] = future.result()
    unique_results = [result for result in results if result is not None]
    return _expand_cached_frame_results(frames, submission_frames, unique_results)


def _attach_picture_api_observer(client: object, observer: object) -> None:
    """Bind observation only when a client explicitly exposes an attach capability."""
    attach = getattr(client, "attach_observer", None)
    if not callable(attach):
        attach = getattr(client, "attach", None)
    mark_uninstrumented = getattr(observer, "mark_uninstrumented", None)
    if not callable(attach):
        if callable(mark_uninstrumented):
            mark_uninstrumented("Picture API client does not expose an observer attach method")
        return
    try:
        attached = attach(observer)
    except Exception as exc:
        if callable(mark_uninstrumented):
            mark_uninstrumented(f"Picture API observer attach failed: {type(exc).__name__}")
        return
    if attached is False and callable(mark_uninstrumented):
        mark_uninstrumented("Picture API client declined observer attachment")


def _select_submission_frames(frames: list[FrameReference], difference_threshold: float) -> list[FrameReference]:
    selected: list[FrameReference] = []
    first_by_digest: dict[str, FrameReference] = {}
    last_hash: tuple[int, ...] | None = None
    for frame in frames:
        digest = frame.metadata.get("frame_sha256") or frame_digest(frame)
        frame.metadata["frame_sha256"] = digest
        if digest and digest in first_by_digest:
            source = first_by_digest[digest]
            frame.metadata.update(cached_from_frame_id=source.frame_id, cache_reason="exact_frame_hash",
                                  analysis_hash=source.metadata.get("analysis_hash", ""))
            continue

        current_hash = _average_hash(Path(frame.image_uri))
        if current_hash is not None:
            frame.metadata["analysis_hash"] = _hash_to_hex(current_hash)
        if difference_threshold > 0 and last_hash is not None and current_hash is not None:
            distance = _hash_distance(last_hash, current_hash)
            # A thumbnail collision can still hide a changed phone number or QR code.
            if distance <= difference_threshold and only_codec_noise(selected[-1], frame):
                frame.metadata.update(cached_from_frame_id=selected[-1].frame_id,
                                      cache_reason="similar_previous_frame", cache_distance=distance)
                continue
        selected.append(frame)
        last_hash = current_hash
        if digest:
            first_by_digest[digest] = frame
    return selected


def _average_hash(path: Path, size: int = 8) -> tuple[int, ...] | None:
    try:
        with Image.open(path) as image:
            pixels = image.convert("L").resize((size, size)).tobytes()
    except Exception:
        return None
    avg = sum(pixels) / max(len(pixels), 1)
    return tuple(1 if pixel >= avg else 0 for pixel in pixels)


def _hash_distance(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    total = min(len(left), len(right))
    if total <= 0:
        return 1.0
    return sum(1 for a, b in zip(left, right) if a != b) / total


def _hash_to_hex(value: tuple[int, ...]) -> str:
    bits = "".join("1" if item else "0" for item in value)
    if not bits:
        return ""
    return f"{int(bits, 2):0{max(1, len(bits) // 4)}x}"


def _expand_cached_frame_results(
    all_frames: list[FrameReference],
    submitted_frames: list[FrameReference],
    submitted_results: list[PictureJob],
) -> list[PictureJob]:
    result_by_frame_id = {
        frame.frame_id: result
        for frame, result in zip(submitted_frames, submitted_results)
    }
    frame_by_id = {frame.frame_id: frame for frame in all_frames}

    def _resolve(frame: FrameReference) -> FrameReference:
        current = frame
        visited: set[str] = set()
        while current.frame_id not in result_by_frame_id:
            source_id = current.metadata.get("cached_from_frame_id")
            if source_id not in frame_by_id or source_id in visited:
                raise RuntimeError(f"Missing picture evidence for sampled frame {frame.frame_index}")
            visited.add(source_id)
            current = frame_by_id[source_id]
        return current

    expanded: list[PictureJob] = []
    for frame in all_frames:
        source = _resolve(frame)
        frame.metadata["evidence_frame_id"] = source.frame_id
        digest = frame.metadata.get("frame_sha256")
        frame.metadata["picture_evidence_exact"] = (
            source is frame or bool(digest and digest == source.metadata.get("frame_sha256"))
        )
        expanded.append(result_by_frame_id[source.frame_id])
    return expanded


_VIDEO_ROUTES = {
    RouteType.UNIFIED: VideoRouteType.UNIFIED,
    RouteType.DOCUMENT: VideoRouteType.SCREENCAST,
    RouteType.NATURAL: VideoRouteType.NATURAL,
    RouteType.MIXED: VideoRouteType.MIXED,
}


def derive_segments(frames: list[FrameReference], frame_jobs: list[PictureJob]) -> list[VideoSegment]:
    if not frames or not frame_jobs:
        return []
    segments: list[VideoSegment] = []
    current_route = _VIDEO_ROUTES.get(frame_jobs[0].route or RouteType.MIXED, VideoRouteType.MIXED)
    current_ids = [frames[0].frame_id]
    start_ms = frames[0].pts_ms
    end_ms = frames[0].pts_ms + int(frames[0].metadata.get("duration_ms", 0))
    for frame, frame_job in zip(frames[1:], frame_jobs[1:]):
        route = _VIDEO_ROUTES.get(frame_job.route or RouteType.MIXED, VideoRouteType.MIXED)
        frame_end_ms = frame.pts_ms + int(frame.metadata.get("duration_ms", 0))
        if route == current_route:
            current_ids.append(frame.frame_id)
            end_ms = frame_end_ms
            continue
        segments.append(VideoSegment(span=TimeSpan(start_ms=start_ms, end_ms=end_ms), route=current_route, frame_ids=list(current_ids)))
        current_route = route
        current_ids = [frame.frame_id]
        start_ms = frame.pts_ms
        end_ms = frame_end_ms
    segments.append(VideoSegment(span=TimeSpan(start_ms=start_ms, end_ms=end_ms), route=current_route, frame_ids=list(current_ids)))
    return segments


def build_video_findings(frames: list[FrameReference], frame_jobs: list[PictureJob], iou_threshold: float = 0.4, gap_tolerance_ms: int = 1000) -> list[VideoFinding]:
    aggregated: list[VideoFinding] = []
    for frame, frame_job in zip(frames, frame_jobs):
        frame_start = frame.pts_ms
        frame_end = frame.pts_ms + int(frame.metadata.get("duration_ms", 0))
        if frame_job.moderation_result and not frame_job.moderation_result.is_safe:
            for reason_code in frame_job.moderation_result.reason_codes:
                _merge_video_finding(aggregated, VideoFinding(span=TimeSpan(start_ms=frame_start, end_ms=frame_end), frame_id=frame.frame_id, source_modality="safety", moderation=frame_job.moderation_result, reason_code=reason_code), iou_threshold, gap_tolerance_ms)
        for picture_finding in frame_job.findings:
            _merge_video_finding(aggregated, VideoFinding(span=TimeSpan(start_ms=frame_start, end_ms=frame_end), frame_id=frame.frame_id, source_modality="picture", picture_finding=picture_finding, reason_code=picture_finding.reason_code), iou_threshold, gap_tolerance_ms)
    return aggregated


def _merge_video_finding(aggregated: list[VideoFinding], candidate: VideoFinding, iou_threshold: float, gap_tolerance_ms: int) -> None:
    for existing in reversed(aggregated):
        if not _same_finding_signature(existing, candidate):
            continue
        if candidate.span.start_ms - existing.span.end_ms > gap_tolerance_ms:
            continue
        if not _regions_compatible(existing.picture_finding, candidate.picture_finding, iou_threshold):
            continue
        existing.span.end_ms = max(existing.span.end_ms, candidate.span.end_ms)
        return
    aggregated.append(candidate)


def _same_finding_signature(left: VideoFinding, right: VideoFinding) -> bool:
    if left.source_modality != right.source_modality:
        return False
    if left.source_modality == "safety":
        return left.reason_code == right.reason_code
    if left.picture_finding is None or right.picture_finding is None:
        return False
    if left.picture_finding.finding_type != right.picture_finding.finding_type:
        return False
    if left.picture_finding.category != right.picture_finding.category:
        return False
    if left.picture_finding.category == "face":
        # An unlocalized review interval cannot inherit a neighbor's box.
        if (left.picture_finding.region is None) != (right.picture_finding.region is None):
            return False
    return (left.picture_finding.text_span or "") == (right.picture_finding.text_span or "")


def _regions_compatible(left: PictureFinding | None, right: PictureFinding | None, iou_threshold: float) -> bool:
    if left is None or right is None or left.region is None or right.region is None:
        return True
    return _compute_iou(left.region.bbox, right.region.bbox) >= iou_threshold


def _compute_iou(left_bbox, right_bbox) -> float:  # type: ignore[no-untyped-def]
    x1 = max(left_bbox.x, right_bbox.x)
    y1 = max(left_bbox.y, right_bbox.y)
    x2 = min(left_bbox.x + left_bbox.w, right_bbox.x + right_bbox.w)
    y2 = min(left_bbox.y + left_bbox.h, right_bbox.y + right_bbox.h)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    intersection = (x2 - x1) * (y2 - y1)
    union = left_bbox.w * left_bbox.h + right_bbox.w * right_bbox.h - intersection
    return intersection / union if union else 0.0


def resolve_video_route(frame_jobs: list[PictureJob]) -> VideoRouteType:
    if not frame_jobs:
        return VideoRouteType.MIXED
    return Counter(_VIDEO_ROUTES.get(job.route or RouteType.MIXED, VideoRouteType.MIXED) for job in frame_jobs).most_common(1)[0][0]


def aggregate_policy(frame_jobs: list[PictureJob], profile: str, audio_decision: AudioDecision | None = None) -> VideoPolicyResult:
    decision = VideoDecisionType.PASS_RAW
    reason_codes: list[str] = []
    for frame_job in frame_jobs:
        if frame_job.policy_result is None:
            continue
        reason_codes.extend(frame_job.policy_result.reason_codes)
        if frame_job.policy_result.decision == PictureDecisionType.DROP:
            decision = VideoDecisionType.DROP
        elif frame_job.policy_result.decision == PictureDecisionType.REVIEW:
            reason_codes.append("PICTURE_REVIEW")
            if decision != VideoDecisionType.DROP:
                decision = VideoDecisionType.REVIEW
        elif frame_job.policy_result.decision == PictureDecisionType.PASS_REDACTED and decision == VideoDecisionType.PASS_RAW:
            decision = VideoDecisionType.PASS_REDACTED
    if audio_decision in {AudioDecision.REJECT, AudioDecision.QUARANTINE}:
        decision = VideoDecisionType.DROP
        reason_codes.append(f"AUDIO_{audio_decision.value.upper()}")
    elif audio_decision == AudioDecision.REVIEW:
        if decision != VideoDecisionType.DROP:
            decision = VideoDecisionType.REVIEW
        reason_codes.append("AUDIO_REVIEW")
    deduped: list[str] = []
    seen: set[str] = set()
    for code in reason_codes:
        if code not in seen:
            seen.add(code)
            deduped.append(code)
    return VideoPolicyResult(decision=decision, reason_codes=deduped, profile=profile)


def render_sequence_outputs(
    sequence: SequenceBundle,
    frame_jobs: list[PictureJob],
    output_dir: Path,
    decision: VideoDecisionType,
    render_preview: bool = True,
    ffmpeg_bin: str = "ffmpeg",
    audio_path: str | None = None,
    action_plan: VideoActionPlan | None = None,
) -> tuple[str | None, str | None]:
    if decision == VideoDecisionType.DROP:
        return None, None
    compliant_dir = output_dir / "rendered" / "compliant_frames"
    preview_dir = output_dir / "rendered" / "preview_frames"
    compliant_dir.mkdir(parents=True, exist_ok=True)
    if render_preview:
        preview_dir.mkdir(parents=True, exist_ok=True)
    compliant_paths: list[str] = []
    preview_paths: list[str] = []
    rendered: dict[tuple, str] = {}
    for frame, frame_job in zip(sequence.frames, frame_jobs):
        frame_path = Path(frame.image_uri)
        operations = []
        if action_plan and action_plan.operations:
            operations = _frame_redaction_operations(frame_path, frame, action_plan)
        source = preview = frame.image_uri
        applied = [op for op in frame_job.redaction_operations if op.applied]
        if frame.metadata.get("picture_evidence_exact", True):
            if frame_job.compliant_image_uri:
                source = _resolve_artifact_path(frame_job.compliant_image_uri)
            if frame_job.overlay_image_uri:
                preview = _resolve_artifact_path(frame_job.overlay_image_uri)
        elif applied:
            # A propagated face box can be blurred on the current pixels. An
            # audited OCR polygon or mask belongs only to its measured image.
            if all(op.metadata.get("source_category") == "face" and not op.region.mask_path for op in applied):
                operations = [op.model_copy(deep=True) for op in applied] + operations
            elif frame_job.compliant_image_uri:
                source = preview = _resolve_artifact_path(frame_job.compliant_image_uri)

        compliant_ops = operations
        text_actions = [op for op in frame_job.redaction_operations if op.metadata.get("ocr_contract")]
        if source != frame.image_uri and text_actions and all(
            op.applied and op.metadata.get("execution_status") == "applied" for op in text_actions
        ):
            # Picture has already applied the exact text polygon. Do not widen
            # it to a padded tracking rectangle a second time.
            compliant_ops = [op for op in operations if op.metadata.get("modality") != "ocr_text"]
        compliant_paths.append(_render_frame(source, compliant_dir / frame_path.name, compliant_ops, rendered))
        if render_preview:
            preview_paths.append(_render_frame(preview, preview_dir / frame_path.name, operations, rendered))
    if sequence.source_kind == "video_container":
        compliant_video = output_dir / "compliant_video.mp4"
        if compose_video_container(compliant_paths, sequence.frame_durations_ms, compliant_video, ffmpeg_bin, audio_path):
            preview_video: str | None = None
            if render_preview:
                preview_path = output_dir / "preview.mp4"
                if compose_video_container(preview_paths, sequence.frame_durations_ms, preview_path, ffmpeg_bin, None):
                    preview_video = str(preview_path.resolve())
            return str(compliant_video.resolve()), preview_video
        logger.warning("Falling back to GIF rendering because MP4 composition failed")
    compliant_animation = output_dir / "compliant_video.gif"
    compose_gif(compliant_paths, sequence.frame_durations_ms, compliant_animation)
    preview_animation: str | None = None
    if render_preview:
        preview_animation_path = output_dir / "preview.gif"
        compose_gif(preview_paths, sequence.frame_durations_ms, preview_animation_path)
        preview_animation = str(preview_animation_path.resolve())
    return str(compliant_animation.resolve()), preview_animation


def compose_video_container(frame_paths: list[str], durations_ms: list[int], output_path: Path, ffmpeg_bin: str = "ffmpeg", audio_path: str | None = None) -> bool:
    if not frame_paths or len(frame_paths) != len(durations_ms):
        return False
    concat_path = output_path.parent / (output_path.stem + "_concat.txt")
    concat_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for frame_path, duration_ms in zip(frame_paths, durations_ms):
        escaped = str(Path(frame_path).resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
        lines.append("option framerate 1000")
        lines.append(f"duration {max(1, duration_ms) / 1000.0:.6f}")
    concat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    command = [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_path)]
    if audio_path and Path(audio_path).exists():
        command.extend(["-i", audio_path])
    # PNG input normally quantizes times to 1/25s. Keep millisecond PTS and
    # assign the final packet's duration explicitly instead of appending a frame.
    last_duration = max(1, durations_ms[-1])
    command.extend([
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-fps_mode", "vfr", "-enc_time_base:v", "1:1000", "-video_track_timescale", "1000", "-bf", "0",
        "-bsf:v", f"setts=duration='if(eq(N,{len(frame_paths)-1}),{last_duration},DURATION)'",
    ])
    if audio_path and Path(audio_path).exists():
        command.extend(["-c:a", "aac", "-t", f"{sum(durations_ms) / 1000.0:.6f}"])
    else:
        command.append("-an")
    command.append(str(output_path))
    result = run_command(command, timeout=600)
    return result is not None and output_path.exists()


def _resolve_artifact_path(uri: str) -> str:
    return uri.replace("local://", "") if uri.startswith("local://") else uri


def _render_frame(source: str, target: Path, operations: list[RedactionOperation], rendered: dict[tuple, str]) -> str:
    if not operations:
        return source
    # Rendering only depends on input pixels, ordered regions and their modes.
    key = (source, tuple((op.mode, op.region.model_dump_json()) for op in operations))
    if key not in rendered:
        rendered[key] = OpenCVRedactor().redact(source, operations, str(target))
    return rendered[key]


def _frame_redaction_operations(image_path: Path, frame: FrameReference, action_plan: VideoActionPlan) -> list[RedactionOperation]:
    width, height = _image_size(image_path)
    if width <= 0 or height <= 0:
        return []
    operations: list[RedactionOperation] = []
    for plan_op in action_plan.operations:
        if plan_op.modality == "audio" or plan_op.operation == "mute":
            continue
        mode = _redaction_mode(plan_op.operation)
        metadata = plan_op.metadata if isinstance(plan_op.metadata, dict) else {}
        for point in _points_for_frame(frame, metadata):
            bbox = _bbox_from_point(point, width, height)
            if bbox is None:
                continue
            operations.append(
                RedactionOperation(
                    finding_id=plan_op.risk_id,
                    region=RegionMask(
                        bbox=bbox,
                        confidence=float(point.get("confidence", 1.0) or 1.0),
                        mask_path=str(point.get("mask_path") or ""),
                    ),
                    mode=mode,
                    metadata={
                        "video_operation_id": plan_op.operation_id,
                        "modality": plan_op.modality,
                        "track_id": plan_op.track_id or "",
                        "pts_ms": int(point.get("pts_ms", frame.pts_ms) or frame.pts_ms),
                        "source": str(point.get("source") or "track_redaction"),
                    },
                )
            )
        if not metadata.get("redaction_series"):
            for region in plan_op.regions:
                if str(region.get("frame_id") or "") != frame.frame_id:
                    continue
                bbox = _bbox_from_point(region, width, height)
                if bbox is None:
                    continue
                operations.append(
                    RedactionOperation(
                        finding_id=plan_op.risk_id,
                        region=RegionMask(
                            bbox=bbox,
                            confidence=float(region.get("confidence", 1.0) or 1.0),
                            mask_path=str(region.get("mask_path") or ""),
                        ),
                        mode=mode,
                        metadata={"video_operation_id": plan_op.operation_id, "modality": plan_op.modality,
                                  "track_id": plan_op.track_id or "", "source": "operation_region"},
                    )
                )
    return operations


def _points_for_frame(frame: FrameReference, metadata: dict[str, object]) -> list[dict[str, object]]:
    points = metadata.get("redaction_series")
    if not isinstance(points, list):
        return []
    frame_start = frame.pts_ms
    frame_end = frame.pts_ms + _frame_duration_ms(frame)
    matched: list[dict[str, object]] = []
    for item in points:
        if not isinstance(item, dict):
            continue
        item_frame_id = str(item.get("frame_id") or "")
        if item_frame_id and item_frame_id == frame.frame_id:
            matched.append(item)
            continue
        pts = _int_value(item.get("pts_ms"), -1)
        if not item_frame_id and frame_start <= pts < frame_end:
            matched.append(item)
    return matched


def _bbox_from_point(point: dict[str, object], width: int, height: int) -> BBox | None:
    raw = point.get("bbox") if isinstance(point.get("bbox"), dict) else point
    if not isinstance(raw, dict):
        return None
    x = _float_value(raw.get("x"), _float_value(raw.get("left"), 0.0))
    y = _float_value(raw.get("y"), _float_value(raw.get("top"), 0.0))
    w = _float_value(raw.get("w"), 0.0)
    h = _float_value(raw.get("h"), 0.0)
    if w <= 0 and "x2" in raw:
        w = _float_value(raw.get("x2"), 0.0) - x
    if h <= 0 and "y2" in raw:
        h = _float_value(raw.get("y2"), 0.0) - y
    normalized = max(abs(x), abs(y), abs(w), abs(h)) <= 1.5
    if normalized:
        x, y, w, h = x * width, y * height, w * width, h * height
    x, y, w, h = _expand_bbox(x, y, w, h, width, height)
    if w <= 1 or h <= 1:
        return None
    return BBox(x=x, y=y, w=w, h=h)


def _expand_bbox(x: float, y: float, w: float, h: float, image_width: int, image_height: int) -> tuple[float, float, float, float]:
    pad_x = max(2.0, w * 0.08)
    pad_y = max(2.0, h * 0.08)
    x1 = max(0.0, x - pad_x)
    y1 = max(0.0, y - pad_y)
    x2 = min(float(image_width), x + w + pad_x)
    y2 = min(float(image_height), y + h + pad_y)
    return x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)


def _redaction_mode(operation: str) -> RedactionMode:
    value = str(operation or "").strip().lower()
    if value == "gaussian_blur":
        return RedactionMode.GAUSSIAN_BLUR
    if value == "pixelate":
        return RedactionMode.PIXELATE
    if value == "solid_fill":
        return RedactionMode.SOLID_FILL
    return RedactionMode.BLACK_BOX


def _image_size(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as image:
            return image.size
    except Exception:
        logger.warning("Cannot read frame size for redaction: %s", path)
        return 0, 0


def _frame_duration_ms(frame: FrameReference) -> int:
    return max(1, _int_value(frame.metadata.get("duration_ms"), 1))


def _int_value(value: object, default: int = 0) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _float_value(value: object, default: float = 0.0) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def compose_gif(frame_paths: list[str], durations_ms: list[int], output_path: Path) -> None:
    if not frame_paths:
        raise ValueError("No frames available for GIF rendering")
    images = [Image.open(path).convert("RGB") for path in frame_paths]
    first, rest = images[0], images[1:]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    first.save(output_path, save_all=True, append_images=rest, duration=durations_ms, loop=0, optimize=False)
    for image in images:
        image.close()


def resolve_sidecar_audio(input_path: str, options: dict[str, object] | None, enabled: bool = True, sidecar_extensions: list[str] | None = None) -> str | None:
    options = options or {}
    explicit = options.get("sidecar_audio_path")
    if explicit:
        explicit_path = Path(str(explicit))
        if explicit_path.exists():
            return str(explicit_path.resolve())
    if not enabled:
        return None
    source = Path(input_path)
    if source.is_dir():
        for extension in sidecar_extensions or []:
            candidate = source / f"audio{extension}"
            if candidate.exists():
                return str(candidate.resolve())
        return None
    for extension in sidecar_extensions or []:
        candidate = source.with_suffix(extension)
        if candidate.exists():
            return str(candidate.resolve())
    return None


def run_audio_sidecar(audio_path: str, work_dir: Path, config_overrides: dict[str, object] | None = None) -> tuple[AudioDecision | None, Path, str | None]:
    base_settings = get_audio_settings()
    overrides = {
        key: value
        for key, value in dict(config_overrides or {}).items()
        if hasattr(base_settings, key)
    }
    overrides["work_dir"] = work_dir
    settings = base_settings.model_copy(update=overrides)
    route = str(getattr(settings, "audio_execution_route", "") or "").strip().lower()
    if route == "api":
        run_id = Path(audio_path).stem + "_audio_bridge"
        output_dir = work_dir / run_id
        executor = AudioTextApiBridgeExecutor(settings=settings, run_id=run_id, output_dir=output_dir)
        report = executor.execute(
            [audio_path],
            operator_id=str(dict(config_overrides or {}).get("operator_id") or "CMP_008"),
            dataset_name=str(dict(config_overrides or {}).get("dataset_name") or Path(audio_path).stem),
            config_overrides=dict(config_overrides or {}),
        )
        decision_value = str(report.get("decision") or report.get("conclusion") or "").lower()
        if decision_value in {"reject", "failed", "non_compliant"}:
            decision = AudioDecision.REJECT
        elif decision_value in {"review", "quarantine"}:
            decision = AudioDecision.REVIEW
        else:
            decision = AudioDecision.ALLOW
        pipeline_output_dir = output_dir
    else:
        pipeline = AudioCompliancePipeline(settings=settings)
        decision_model = pipeline.execute([audio_path])
        decision = decision_model.overall_decision
        pipeline_output_dir = pipeline.output_dir
    redacted_audio_path = None
    manifest_path = pipeline_output_dir / "redacted_audio_manifest.jsonl"
    if not manifest_path.exists():
        manifest_path = pipeline_output_dir / "31_redacted_audio_manifest.jsonl"
    if manifest_path.exists():
        records = load_jsonl(manifest_path)
        # The local renderer records a copy fallback when FFmpeg fails.
        if records and records[0].get("render_strategy") != RenderStrategy.COPY.value:
            redacted_audio_path = records[0].get("redacted_audio_path")
    return decision, pipeline_output_dir, redacted_audio_path
