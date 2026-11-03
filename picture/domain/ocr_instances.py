"""Measured OCR instances and exact text-to-instance projection.

Logical text offsets are not geometry. Only an original OCR instance may supply
an automatic image region; no character-width, virtual-line or fuzzy-box fallback
is performed here. This module has no model, network or cross-image cache state.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from typing import Any

from picture.domain.enums import FindingType
from picture.domain.models import BBox, OCRLayoutResult, PictureFinding, Polygon, RegionMask

CONTRACT = "ocr_original_instances_v1"


def geometry_hash(points: list | tuple) -> str:
    return hashlib.sha256(json.dumps(points, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _points(value: Any) -> list[list[float]] | None:
    if isinstance(value, dict):
        value = value.get("points")
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    result = []
    try:
        for point in value:
            if len(point) != 2 or isinstance(point[0], bool) or isinstance(point[1], bool):
                return None
            x, y = float(point[0]), float(point[1])
            if not math.isfinite(x) or not math.isfinite(y):
                return None
            result.append([x, y])
    except (TypeError, ValueError):
        return None
    area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(result, result[1:] + result[:1]))) / 2
    if area <= 0:
        return None
    return result


def measured_region(unit: dict[str, Any]) -> RegionMask | None:
    points = _points(unit.get("polygon"))
    if points is None or unit.get("geometry_error"):
        return None
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return RegionMask(bbox=BBox(x=min(xs), y=min(ys), w=max(xs)-min(xs), h=max(ys)-min(ys)),
                      polygon=Polygon(points=deepcopy(points)), mask_path=None,
                      confidence=float(unit.get("confidence") or 0.0))


def instance_index(ocr: OCRLayoutResult, *, include_offsets: bool = False) -> dict[str, Any]:
    """Build the exact text package and the measured identity of every text unit.

    Spotting instances are primary. Layout-only text remains in the text package,
    explicitly without geometry, so missing spotting cannot turn risk into allow.
    A legacy original single-line text block may keep its measured box/polygon;
    an image/layout block or a split multiline block is never a measured line.
    """
    metadata = ocr.metadata or {}
    raw_instances = metadata.get("text_instances")
    units: list[dict[str, Any]] = []
    if isinstance(raw_instances, list):
        for index, item in enumerate(raw_instances):
            if not isinstance(item, dict) or not isinstance(item.get("text"), str) or not item["text"].strip():
                continue
            source = str(item.get("source") or "")
            polygon = _points(item.get("polygon"))
            # A model-returned rectangle is measured geometry, not an estimated substring.
            if polygon is None and item.get("polygon") is None and isinstance(item.get("bbox"), dict):
                b = item["bbox"]
                try:
                    x,y,w,h = (float(b[k]) for k in ("x","y","w","h"))
                    if w > 0 and h > 0:
                        polygon = _points([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
                except (KeyError, TypeError, ValueError):
                    pass
            measured = polygon is not None and source not in {"paddleocr_spotting_layout_item", "virtual_line", "weighted_estimate"}
            units.append({"text": item["text"], "polygon": polygon if measured else None,
                          "confidence": item.get("confidence"), "model_confidence_present": item.get("model_confidence_present", item.get("confidence") is not None),
                          "source": source or "ocr_spotting", "source_unit_id": str(item.get("unit_id") or f"spot_{index:06d}"),
                          "reading_order": item.get("reading_order", index), "page_index": item.get("page_index", 0),
                          "ocr_block_index": None, "geometry_error": None if measured else "missing_measured_polygon"})
    covered = Counter(unit["text"] for unit in units)
    for index, block in enumerate(ocr.text_blocks):
        lines = [line for line in block.text.splitlines() if line.strip()]
        for line_index, text in enumerate(lines):
            if covered[text] > 0:
                covered[text] -= 1
                continue
            info = block.metadata or {}
            # Never assign the layout block's geometry to a constituent text line.
            measured = len(lines) == 1 and str(info.get("region_type") or info.get("block_label") or "").lower() not in {"image", "table", "figure", "spotting"}
            polygon = _points(block.polygon.points) if measured and block.polygon else None
            if measured and polygon is None and block.polygon is None:
                b = block.bbox
                if b.w > 0 and b.h > 0:
                    polygon = _points([[b.x,b.y],[b.x+b.w,b.y],[b.x+b.w,b.y+b.h],[b.x,b.y+b.h]])
            units.append({"text": text, "polygon": polygon, "confidence": block.confidence,
                          "source": "ocr_original_single_line" if polygon else "ocr_layout_context_only",
                          "source_unit_id": f"ocr_block_{index+1:04d}" if len(lines)==1 else f"ocr_block_{index+1:04d}_line_{line_index+1:04d}",
                          "ocr_block_index": index, "reading_order": len(units), "page_index": 0,
                          "geometry_error": None if polygon else "layout_text_has_no_measured_instance"})
    cursor = 0
    spans, offsets, parts = [], [], []
    image_id = str(metadata.get("image_sha256") or metadata.get("image_id") or "")
    for index, unit in enumerate(units):
        if parts:
            parts.append("\n")
            if include_offsets:
                offsets.append({"index":cursor,"virtual":True,"char":"\n"})
            cursor += 1
        text = unit["text"]
        points = unit["polygon"]
        if points:
            width, height = metadata.get("image_width"), metadata.get("image_height")
            if any(x < 0 or y < 0 or (width and x > float(width)) or (height and y > float(height)) for x,y in points):
                unit["geometry_error"] = "polygon_out_of_image"
        identity = hashlib.sha256(json.dumps([image_id,index,unit["source_unit_id"],text,points],ensure_ascii=False,separators=(",", ":")).encode()).hexdigest()[:24]
        region = measured_region(unit)
        record = {**unit, "instance_id": f"ocr_{identity}", "block_id": unit["source_unit_id"],
                  "start": cursor, "end": cursor+len(text),
                  "bbox": region.bbox.model_dump(mode="json") if region else None,
                  "polygon": {"points":deepcopy(points)} if points else None,
                  "geometry_hash": geometry_hash(points) if points else None,
                  "unit_kind":"ocr_instance" if region else "ocr_unlocalized_text",
                  "source_text_start":0,"source_text_end":len(text),
                  "source_visible_start":0,"source_visible_end":len(text)}
        spans.append(record)
        if include_offsets:
            offsets.extend({"index":cursor+j,"virtual":False,"instance_id":record["instance_id"],"block_id":record["block_id"],
                            "ocr_block_index":record["ocr_block_index"],"local_char_index":j,"char":char} for j,char in enumerate(text))
        cursor += len(text);parts.append(text)
    return {"text":"".join(parts),"block_spans":spans,"offset_map":offsets,"schema":CONTRACT}


def resolve_instances(ocr: OCRLayoutResult, text: str, start: int | None = None, end: int | None = None) -> dict[str, Any]:
    index = instance_index(ocr)
    canonical = index["text"]
    if start is not None:
        end = end if end is not None else start + len(text)
        if start < 0 or end <= start or end > len(canonical):
            return {"status":"unresolved","reason":"invalid_text_offsets","targets":[]}
        actual = canonical[start:end]
        # Canonical newlines between instances are explicitly virtual, not guessed characters.
        if text and actual.strip() != text.strip() and actual.replace("\n", "") != text:
            return {"status":"unresolved","reason":"text_offset_mismatch","targets":[]}
    else:
        if not text:
            return {"status":"unresolved","reason":"missing_text_span","targets":[]}
        positions=[];position=canonical.find(text)
        while position >= 0:
            positions.append(position);position=canonical.find(text,position+1)
        if len(positions)!=1:
            return {"status":"unresolved","reason":"ambiguous_text" if positions else "text_not_found","targets":[]}
        start=positions[0];end=start+len(text)
    targets=[]
    for unit in index["block_spans"]:
        left,right=max(start,unit["start"]),min(end,unit["end"])
        if left>=right:
            continue
        local_start,local_end=left-unit["start"],right-unit["start"]
        matched=unit["text"][local_start:local_end]
        if not matched.strip():
            continue
        targets.append({"unit":unit,"matched_text":matched,"local_start":local_start,"local_end":local_end})
    return {"status":"resolved" if targets and all(measured_region(t["unit"]) for t in targets) else "unresolved",
            "reason":"" if targets and all(measured_region(t["unit"]) for t in targets) else "missing_measured_instance",
            "targets":targets,"start":start,"end":end}


def final_action(finding: PictureFinding) -> str:
    metadata = finding.metadata or {}
    item = metadata.get("text_pipeline_finding") or {}
    # Final artifact fields take precedence over legacy hints.
    action = str(item.get("final_privacy_action") or item.get("final_action") or item.get("privacy_action") or
                 item.get("action") or metadata.get("privacy_action") or "").lower()
    if item.get("is_false_positive") is True or item.get("is_pii") is False or action in {"allow","retain","keep","pass","pass_raw","none","p0","p1"}:
        return "allow"
    # Content P2 means restricted use, not permission to mask an image region.
    if action == "p2" and finding.finding_type == FindingType.TEXT_CONTENT:
        return "review"
    if action in {"mask","redact","anonymize","generalize","replace","p2"}:
        return "redact"
    if action in {"drop","reject","block","p4","p5"}:
        return "block"
    if action in {"manual_review","review","restricted_review","drop_or_manual_review","p3"}:
        return "review"
    if action:
        return "unknown"
    if item.get("ocr_from_final_decision"):
        return "unknown"
    # A legacy positive finding is the text engine's semantic result, not an OCR guess.
    return "redact" if finding.finding_type == FindingType.TEXT_PII else "review"


def bind_findings(findings: list[PictureFinding], ocr: OCRLayoutResult) -> list[PictureFinding]:
    result=[]
    for finding in findings:
        if (finding.metadata or {}).get("ocr_contract") == CONTRACT:
            result.append(finding);continue
        action=final_action(finding)
        if action=="allow":
            continue
        metadata=dict(finding.metadata or {})
        semantic_review = bool((metadata.get("text_pipeline_finding") or {}).get("final_semantic_review_required") or
                               (metadata.get("text_pipeline_finding") or {}).get("requires_manual_review"))
        resolution=resolve_instances(ocr,finding.text_span or "",metadata.get("char_start"),metadata.get("char_end"))
        targets=resolution["targets"] or [None]
        for target in targets:
            unit=target["unit"] if target else None
            region=measured_region(unit) if unit else None
            approved=bool(region is not None and resolution["status"]=="resolved" and action=="redact" and not semantic_review)
            local_hit={"text":target["matched_text"],"start":target["local_start"],"end":target["local_end"],
                       "category":finding.category,"reason":finding.explanation} if target else None
            trace={"ocr_contract":CONTRACT,"ocr_action":action,"ocr_redaction_approved":approved,
                   "source_modality":"image_ocr","ocr_resolution_status":resolution["status"],"ocr_resolution_reason":resolution["reason"],
                   "ocr_instance_id":unit["instance_id"] if unit else None,"ocr_unit_ids":[unit["instance_id"]] if unit else [],
                   "ocr_unit_texts":[unit["text"]] if unit else [],"ocr_raw_text":unit["text"] if unit else "",
                   "ocr_original_polygon":deepcopy(unit["polygon"]["points"]) if unit and unit.get("polygon") else None,
                   "ocr_geometry_hash":unit["geometry_hash"] if unit else None,
                   "ocr_hit_fragments":[local_hit] if local_hit else [],"redaction_granularity":"ocr_instance",
                   "ocr_geometry_locked":bool(region),"ocr_region_source":unit["source"] if unit else "unlocalized",
                   "region_source":unit["source"] if unit else "unlocalized","ocr_region_quality":"measured" if region else "unknown",
                   "region_missing":region is None,"requires_manual_region_review":resolution["status"]!="resolved" or action in {"review","unknown"},
                   "ocr_parent_finding_id":finding.finding_id,
                   "ocr_semantic_review_required": semantic_review,
                   "ocr_image_width": (ocr.metadata or {}).get("image_width"),
                   "ocr_image_height": (ocr.metadata or {}).get("image_height")}
            suffix=unit["instance_id"] if unit else "unresolved"
            result.append(finding.model_copy(deep=True,update={"finding_id":f"{finding.finding_id}_{suffix}","region":region,"metadata":{**metadata,**trace}}))
    return result


def locked_region_matches(region: RegionMask | None, metadata: dict[str, Any], width: int | None = None, height: int | None = None) -> bool:
    """Validate without repairing or silently substituting a different region."""
    if region is None or region.polygon is None or region.mask_path:
        return False
    points=_points(region.polygon.points)
    if points is None or points != metadata.get("ocr_original_polygon") or geometry_hash(points)!=metadata.get("ocr_geometry_hash"):
        return False
    if any(x<0 or y<0 or (width is not None and x>width) or (height is not None and y>height) for x,y in points):
        return False
    xs,ys=[p[0] for p in points],[p[1] for p in points]
    return [region.bbox.x,region.bbox.y,region.bbox.w,region.bbox.h]==[min(xs),min(ys),max(xs)-min(xs),max(ys)-min(ys)]
