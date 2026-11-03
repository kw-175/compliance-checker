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
                if response is None:
                    remaining = timeout_seconds-(time.monotonic()-started)
                    if remaining <= 0:
                        raise TimeoutError("image_finebox_budget_exhausted")
                    response = (recognize or rpc_recognize)(socket_path,png,remaining)
                # 合并实例内命中，只做一次识别；各 finding 仍按自己的 offset 选择区域。
                polygons = _project(response,raw,hits,meta["ocr_original_polygon"],inverse,width,height)
                member_polygons = [_project(response,raw,m.metadata["ocr_hit_fragments"],meta["ocr_original_polygon"],inverse,width,height) for m in members]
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
            if record["status"] != "accepted":
                member.metadata.pop("ocr_finebox_polygons", None)
        summary["instances"].append(record)
    summary["elapsed_seconds"] = time.monotonic()-started
    if audit_path:
        path = Path(audit_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    return summary
