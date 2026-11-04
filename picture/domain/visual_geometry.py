"""Pixel-level identity of accepted visual masks; no semantic inference or OCR."""
from __future__ import annotations
import hashlib
import math
from pathlib import Path
from PIL import Image
from picture.domain.visual_safety import CONTRACT


def image_digest(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measure(region, width: int, height: int) -> dict:
    values = [region.bbox.x, region.bbox.y, region.bbox.w, region.bbox.h]
    if not all(math.isfinite(value) for value in values) or values[2] <= 0 or values[3] <= 0:
        return {"valid":False, "reason":"invalid_bbox"}
    if not region.mask_path:
        return {"valid":False, "reason":"missing_mask"}
    try:
        with Image.open(region.mask_path) as source:
            if source.size != (width,height):
                return {"valid":False,"reason":"mask_size_mismatch"}
            mask=source.convert('L').point(lambda value:255 if value else 0)
        bounds=mask.getbbox()
        if bounds is None:
            return {"valid":False,"reason":"empty_mask"}
        actual=[bounds[0],bounds[1],bounds[2]-bounds[0],bounds[3]-bounds[1]]
        if values != actual:
            return {"valid":False,"reason":"bbox_mask_mismatch"}
        return {"valid":True,"bbox":actual,"mask_digest":hashlib.sha256(f'{width}x{height}:'.encode()+mask.tobytes()).hexdigest(),
                "mask_area":mask.histogram()[255]}
    except (OSError,ValueError,TypeError):
        return {"valid":False,"reason":"unreadable_mask"}


def approved_execution(region, metadata: dict, width: int, height: int, source_digest: str) -> bool:
    if metadata.get('visual_safety_contract') != CONTRACT or metadata.get('visual_redaction_approved') is not True:
        return False
    geometry=measure(region,width,height)
    review=metadata.get('visual_region_review') or {}
    return (geometry.get('valid') is True
        and geometry['mask_digest']==metadata.get('visual_mask_digest')==review.get('mask_digest')
        and source_digest==metadata.get('visual_source_image_digest')==review.get('source_image_digest')
        and review.get('scope')=='candidate_mask' and review.get('accepted') is True)
