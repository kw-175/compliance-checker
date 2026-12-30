"""仅对最终批准脱敏的 OCR 实例细化；失败回退原框，不重判文字语义。"""
from __future__ import annotations
from collections import OrderedDict
from copy import deepcopy
import base64
import hashlib
import json
import math
from pathlib import Path
import threading
import time
import httpx
from picture.domain.ocr_finebox import CONTRACT, MODEL_REVISION, polygon_region, select_words, within_original
from picture.domain.ocr_instances import CONTRACT as ORIGINAL_CONTRACT, _points, locked_region_matches

_cache: OrderedDict[str, dict] = OrderedDict()
_cache_lock = threading.Lock()


def rpc_recognize(socket_path: str, png: bytes, timeout: float) -> dict:
    transport = httpx.HTTPTransport(uds=socket_path, retries=0)
    with httpx.Client(transport=transport, timeout=timeout, trust_env=False) as client:
        response = client.post("http://finebox/recognize", json={"image_png":base64.b64encode(png).decode(), "model_revision":MODEL_REVISION})
        response.raise_for_status()
        return response.json()


def _crop(image, original):
    import cv2
    import numpy as np
    points = np.array(original, dtype=np.float32)
    if len(points) != 4 or not cv2.isContourConvex(points) or abs(cv2.contourArea(points)) < 4:
        raise ValueError("unsupported_original_polygon")
    width = round(max(np.linalg.norm(points[1]-points[0]), np.linalg.norm(points[2]-points[3])))
    height = round(max(np.linalg.norm(points[3]-points[0]), np.linalg.norm(points[2]-points[1])))
    if width < 2 or height < 2 or width > 4096 or height > 512 or height > width*1.5:
        raise ValueError("unsupported_crop_dimensions")
    rect = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]], np.float32)
    forward = cv2.getPerspectiveTransform(points, rect)
    inverse = cv2.getPerspectiveTransform(rect, points)
    if not np.isfinite(inverse).all() or abs(np.linalg.det(forward)) < 1e-12:
        raise ValueError("invalid_crop_transform")
    crop = cv2.warpPerspective(image, forward, (width,height))
    ok, encoded = cv2.imencode(".png", crop)
    if not ok:
        raise ValueError("crop_encoding_failed")
    return encoded.tobytes(), forward, inverse, width, height


def _project(response, raw_text, hits, original, inverse, width, height):
    import cv2
    import numpy as np
    score = float(response.get("score", 0))
    if response.get("model_revision") != MODEL_REVISION:
        raise ValueError("model_revision_mismatch")
    if response.get("text") != raw_text or not math.isfinite(score) or score < .8:
        raise ValueError("recognizer_text_or_score_mismatch")
    if response.get("crop_width") != width or response.get("crop_height") != height:
        raise ValueError("crop_coordinate_space_mismatch")
    selected = select_words(raw_text, response.get("words") or [], hits)
    polygons = []
    for word in selected:
        points = _points(word.get("polygon"))
        if points is None or any(x < 0 or y < 0 or x > width-1+1e-4 or y > height-1+1e-4 for x,y in points):
            raise ValueError("invalid_crop_word_polygon")
        mapped = cv2.perspectiveTransform(np.array(points,np.float64)[None,:,:],inverse)[0].tolist()
        if not within_original(mapped, original):
            raise ValueError("finebox_outside_original")
        polygon_region(mapped)
        if mapped not in polygons:
            polygons.append(mapped)
    return polygons


def _check_phone_edges(png, raw, hits, response):
    """Reject a word box if a digit-sized contour straddles its boundary.

    The recognizer can no longer read the number once most strokes are
    hidden. Keep the original measured polygon as the conservative fallback.
    """
    phone_hits = [hit for hit in hits if hit.get("category") == "phone_number"]
    if not phone_hits:
        return
    import cv2
    import numpy as np

    selected = select_words(raw, response["words"], phone_hits)
    gray = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("unreadable_phone_crop")
    height, width = gray.shape
    # Examine only the outside edges of each selected run, so internal
    # boundaries of adjacent CTC pieces do not cause false rejections.
    covered = np.zeros(width, dtype=bool)
    for word in selected:
        xs = [point[0] for point in word["polygon"]]
        covered[round(min(xs)):round(max(xs)) + 1] = True
    edges = cv2.Canny(gray, 50, 120)
    _, _, stats, _ = cv2.connectedComponentsWithStats(edges)
    for x, _, w, h, _ in stats[1:]:
        if h < height * .35 or w < 3:
            continue
        columns = covered[x:x+w]
        if columns.any() and not columns.all():
            raise ValueError("phone_glyph_clipped")


def _verified_digits(response, number, width, height):
    return (response.get("model_revision") == MODEL_REVISION
            and response.get("text") == number
            and response.get("crop_width") == width and response.get("crop_height") == height
            and .90 <= float(response.get("score", 0)) <= 1)


def _nested_phone(number, original, groups, image, recognize):
    """A layout box may span two lines that spotting measured separately."""
    candidates = {}
    for group in groups.values():
        for item in group:
            meta = item.metadata
            if (item.category != "phone_number" or meta.get("ocr_raw_text") != number
                    or not meta.get("ocr_redaction_approved")
                    or not locked_region_matches(item.region, meta)):
                continue
            points = meta["ocr_original_polygon"]
            if len(points) == 4 and within_original(points, original):
                candidates[meta["ocr_geometry_hash"]] = points
    if len(candidates) != 1:
        return None
    points = next(iter(candidates.values()))
    crop, _, _, width, height = _crop(image, points)
    if _verified_digits(recognize(crop), number, width, height):
        return deepcopy(points)
    return None


def _recover_phone_suffix(png, raw, hits, response, original, inverse, width, height, recognize,
                          groups, image):
    """Recover a terminal contact number only across an observed blank separator.

    Offsets and the original OCR polygon remain immutable. A second independent
    crop read must match every digit. Ambiguity keeps the original fallback.
    """
    if len(hits) != 1 or hits[0].get("category") != "phone_number":
        return None, None
    hit = hits[0]
    number = hit["text"]
    observed = response.get("text") or ""
    score = float(response.get("score", 0))
    if (not number.isdecimal() or not 7 <= len(number) <= 11 or raw == number
            or hit["end"] != len(raw) or hit["start"] != len(raw) - len(number)
            or not raw.endswith(number)
            or response.get("model_revision") != MODEL_REVISION
            or not math.isfinite(score) or not 0 <= score <= 1
            or response.get("crop_width") != width or response.get("crop_height") != height):
        return None, None

    def label(text):
        return "".join(text.split()).replace("：", ":")

    prefix = label(raw[:-len(number)])
    if not any(ch.isalpha() for ch in prefix) or any(ch.isdecimal() for ch in prefix):
        return None, None
    if label(observed) == prefix:
        # The combined crop recognized just the label. An independently
        # approved, contained numeric instance needs its own exact re-read.
        nested = _nested_phone(number, original, groups, image, recognize)
        return nested, "verified_nested_phone"
    if score < .8 or not observed.endswith(number) or label(observed[:-len(number)]) != prefix:
        return None, None
    selected = select_words(observed, response["words"], [
        {"start": len(observed) - len(number), "end": len(observed), "text": number}
    ])
    points = [_points(word.get("polygon")) for word in selected]
    if any(not poly or any(not (0 <= x <= width - 1 and 0 <= y <= height - 1) for x, y in poly)
           for poly in points):
        return None, None

    import cv2
    import numpy as np

    crop = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 120)
    # Look immediately before the measured number, never split through a
    # connected stroke or extrapolate character positions from text length.
    start = min(x for poly in points for x, _ in poly)
    ink = (edges > 0).any(axis=0)
    runs = np.flatnonzero(np.diff(np.r_[0, ~ink, 0])).reshape(-1, 2)
    gaps = [(left, right) for left, right in runs
            if left > 0 and right - left >= 2 and left <= start and start - height / 2 <= right < width]
    if not gaps:
        return None, None
    left, right = gaps[-1]
    cut = int((left + right) // 2)
    ok, encoded = cv2.imencode(".png", crop[:, cut:])
    if not ok:
        return None, None
    check = recognize(encoded.tobytes())
    if not _verified_digits(check, number, width - cut, height):
        return None, None

    # Map the cut onto the two original edges in homogeneous coordinates.
    # Exact endpoints avoid float32 drift beyond the locked quadrilateral.
    def edge(a, b, y):
        z = inverse[2, 1] * y + inverse[2, 2]
        t = cut * (z + inverse[2, 0] * (width - 1)) / ((width - 1) * (z + inverse[2, 0] * cut))
        return [float(v + (w - v) * t) for v, w in zip(a, b)]

    a, b, c, d = original
    polygon = [edge(a, b, 0), list(b), list(c), edge(d, c, height - 1)]
    if not within_original(polygon, original):
        return None, None
    polygon_region(polygon)
    return polygon, "verified_phone_suffix"


def refine_findings(image_path, findings, *, socket_path, timeout_seconds=5.0, max_instances=8, audit_path=None, recognize=None):
    started = time.monotonic()
    groups = {}
    for item in findings:
        meta = item.metadata or {}
        if meta.get("ocr_contract") == ORIGINAL_CONTRACT and meta.get("ocr_redaction_approved"):
            groups.setdefault(meta["ocr_instance_id"], []).append(item)
    summary = {"eligible_instances":len(groups), "accepted_instances":0, "fallback_instances":0, "model_revision":MODEL_REVISION, "instances":[]}
    if not groups:
        summary["elapsed_seconds"] = time.monotonic()-started
        return summary
    image, image_hash = None, None
    for index, (instance_id, members) in enumerate(groups.items()):
        meta = members[0].metadata
        record = {"instance_id":instance_id, "status":"fallback", "reason":"", "polygons":[]}
        try:
            raw = meta["ocr_raw_text"]
            hits = []
            for member in members:
                if member.metadata.get("ocr_raw_text") != raw or member.metadata.get("ocr_geometry_hash") != meta["ocr_geometry_hash"]:
                    raise ValueError("instance_evidence_mismatch")
                if not locked_region_matches(member.region, member.metadata):
                    raise ValueError("original_geometry_contract_changed")
                for hit in member.metadata.get("ocr_hit_fragments") or []:
                    if hit not in hits:
                        hits.append(hit)
            if any(h.get("start") == 0 and h.get("end") == len(raw) and h.get("text") == raw for h in hits):
                record.update(status="whole_instance", reason="whole_instance_already_selected")
            else:
                if index >= max_instances:
                    raise ValueError("instance_budget_exhausted")
                remaining = timeout_seconds-(time.monotonic()-started)
                if remaining <= 0:
                    raise TimeoutError("image_finebox_budget_exhausted")
                if image is None:
                    import cv2
                    image = cv2.imread(str(image_path))
                    if image is None:
                        raise ValueError("cannot_read_image")
                    image_hash = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
                png, forward, inverse, width, height = _crop(image, meta["ocr_original_polygon"])
                key = hashlib.sha256(json.dumps([image_hash,meta["ocr_geometry_hash"],MODEL_REVISION,width,height]).encode()).hexdigest()
                with _cache_lock:
                    response = deepcopy(_cache.get(key))
                    if response is not None:
                        _cache.move_to_end(key)
                record["cache_hit"] = response is not None
                def read_crop(data):
                    remaining = timeout_seconds - (time.monotonic() - started)
                    if remaining <= 0:
                        raise TimeoutError("image_finebox_budget_exhausted")
                    return (recognize or rpc_recognize)(socket_path, data, remaining)

                if response is None:
                    response = read_crop(png)
                original = meta["ocr_original_polygon"]
                try:
                    polygons = _project(response, raw, hits, original, inverse, width, height)
                    _check_phone_edges(png, raw, hits, response)
                    member_polygons = [_project(response, raw, m.metadata["ocr_hit_fragments"],
                                                original, inverse, width, height) for m in members]
                except ValueError as exc:
                    if str(exc) not in {"phone_glyph_clipped", "recognizer_text_or_score_mismatch",
                                        "finebox_outside_original"} or len(members) != 1:
                        raise
                    strip, method = _recover_phone_suffix(
                        png, raw, hits, response, original, inverse, width, height, read_crop, groups, image,
                    )
                    if strip is None:
                        raise
                    polygons = [strip]
                    member_polygons = [polygons]
                    record["refinement"] = method
                with _cache_lock:
                    _cache[key] = deepcopy(response)
                    _cache.move_to_end(key)
                    while len(_cache) > 128:
                        _cache.popitem(last=False)
                record.update(status="accepted", polygons=polygons, raw_response=response,
                              crop_to_image=inverse.tolist(), image_to_crop=forward.tolist(), crop_width=width, crop_height=height)
                for member, selected in zip(members,member_polygons):
                    member.metadata["ocr_finebox_polygons"] = selected
                summary["accepted_instances"] += 1
        except Exception as exc:
            record["reason"] = type(exc).__name__+": "+str(exc)
            summary["fallback_instances"] += 1
        for member in members:
            member.metadata.update(ocr_finebox_contract=CONTRACT, ocr_finebox_status=record["status"],
                                   ocr_finebox_reason=record["reason"], ocr_finebox_model_revision=MODEL_REVISION,
                                   ocr_finebox_unpadded=True)
            member.metadata.pop("ocr_finebox_refinement", None)
            if "refinement" in record:
                member.metadata["ocr_finebox_refinement"] = record["refinement"]
            if record["status"] != "accepted":
                member.metadata.pop("ocr_finebox_polygons", None)
        summary["instances"].append(record)
    summary["elapsed_seconds"] = time.monotonic()-started
    if audit_path:
        path = Path(audit_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    return summary
