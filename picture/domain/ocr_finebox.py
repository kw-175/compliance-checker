"""细框是派生执行几何，原始 OCR 实例及语义结论始终不变。"""
from __future__ import annotations
import math
from typing import Any
from picture.domain.models import BBox, Polygon, RegionMask
from picture.domain.ocr_instances import _points, geometry_hash, locked_region_matches

CONTRACT = "ocr_ctc_execution_v1"
MODEL_REVISION = "PP-OCRv5_mobile_rec:566b9512b34e34a9f0db54d87b51fa5a0b9ed2cf1ab7e49728cc0b8b5a64f414:word-box-v1"


def polygon_region(points: list, confidence: float = 0.0) -> RegionMask:
    values = _points(points)
    if values is None:
        raise ValueError("invalid_finebox_polygon")
    xs, ys = [p[0] for p in values], [p[1] for p in values]
    return RegionMask(bbox=BBox(x=min(xs), y=min(ys), w=max(xs)-min(xs), h=max(ys)-min(ys)),
                      polygon=Polygon(points=values), confidence=confidence)


def within_original(points: list, original: list) -> bool:
    """凸四边形内点校验，不修剪、扩框或估算坐标。"""
    outer, inner = _points(original), _points(points)
    if outer is None or inner is None or len(outer) != 4:
        return False
    for p in inner:
        signs = []
        for a, b in zip(outer, outer[1:]+outer[:1]):
            signs.append((b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0]))
        if min(signs) < -1e-3 and max(signs) > 1e-3:
            return False
    return True


def execution_region_matches(region: RegionMask | None, metadata: dict[str, Any], width=None, height=None) -> bool:
    if not metadata.get("ocr_finebox_execution"):
        return locked_region_matches(region, metadata, width, height)
    if metadata.get("ocr_finebox_contract") != CONTRACT or metadata.get("ocr_finebox_status") != "accepted":
        return False
    if region is None or region.polygon is None or region.mask_path:
        return False
    points = _points(region.polygon.points)
    original = metadata.get("ocr_original_polygon")
    if points is None or geometry_hash(points) != metadata.get("ocr_finebox_region_hash"):
        return False
    if geometry_hash(original) != metadata.get("ocr_geometry_hash") or not within_original(points, original):
        return False
    if points not in metadata.get("ocr_finebox_polygons", []):
        return False
    if any(x < 0 or y < 0 or (width is not None and x > width) or (height is not None and y > height) for x,y in points):
        return False
    return polygon_region(points).bbox == region.bbox


def select_words(raw_text: str, words: list[dict], hits: list[dict]) -> list[dict]:
    """按完整序列及明确 offset 对齐，不把同词默认映射到第一处。"""
    if not words or "".join(str(w.get("text", "")) for w in words) != raw_text:
        raise ValueError("recognizer_word_sequence_mismatch")
    cursor, aligned = 0, []
    for word in words:
        text = word["text"]
        if not text:
            raise ValueError("empty_word")
        aligned.append({**word, "start":cursor, "end":cursor+len(text)})
        cursor += len(text)
    selected = []
    for hit in hits:
        start, end = hit.get("start"), hit.get("end")
        if not isinstance(start, int) or isinstance(start, bool) or not isinstance(end, int) or isinstance(end, bool):
            raise ValueError("invalid_hit_offsets")
        if start < 0 or end <= start or end > len(raw_text) or raw_text[start:end] != hit.get("text"):
            raise ValueError("hit_text_offset_mismatch")
        pieces = [w for w in aligned if w["start"] >= start and w["end"] <= end]
        if not pieces or pieces[0]["start"] != start or pieces[-1]["end"] != end or "".join(w["text"] for w in pieces) != hit["text"]:
            raise ValueError("partial_recognizer_group")
        for word in pieces:
            if word not in selected:
                selected.append(word)
    if not selected:
        raise ValueError("no_exact_hit_words")
    return selected
