"""Pixel identity of reviewed visual masks and bounded pre-review hole repair."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from picture.domain.models import RegionMask
from picture.domain.visual_safety import CONTRACT


def image_digest(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _geometry(mask: Image.Image, bounds: tuple[int, int, int, int]) -> dict:
    width, height = mask.size
    x1, y1, x2, y2 = bounds
    digest = hashlib.sha256(f'{width}x{height}:'.encode() + mask.tobytes()).hexdigest()
    return {"valid": True, "bbox": [x1, y1, x2 - x1, y2 - y1],
            "mask_digest": digest, "mask_area": mask.histogram()[255]}


def measured_mask(region: RegionMask, width: int, height: int) -> tuple[Image.Image | None, dict]:
    values = [region.bbox.x, region.bbox.y, region.bbox.w, region.bbox.h]
    if not all(math.isfinite(value) for value in values) or values[2] <= 0 or values[3] <= 0:
        return None, {"valid": False, "reason": "invalid_bbox"}
    if not region.mask_path:
        return None, {"valid": False, "reason": "missing_mask"}
    try:
        with Image.open(region.mask_path) as source:
            if source.size != (width, height):
                return None, {"valid": False, "reason": "mask_size_mismatch"}
            mask = source.convert('L').point(lambda value: 255 if value else 0)
        bounds = mask.getbbox()
        if bounds is None:
            return None, {"valid": False, "reason": "empty_mask"}
        geometry = _geometry(mask, bounds)
        if values != geometry["bbox"]:
            return None, {"valid": False, "reason": "bbox_mask_mismatch"}
        return mask, geometry
    except (OSError, ValueError, TypeError):
        return None, {"valid": False, "reason": "unreadable_mask"}


def measure(region, width: int, height: int) -> dict:
    return measured_mask(region, width, height)[1]


def prepare_candidate_mask(
    region: RegionMask, size: tuple[int, int], check_ids: list[str], directory: Path,
) -> tuple[RegionMask, dict]:
    """Produce a candidate for review. Never change the SAM mask or a reviewed mask."""
    mask, geometry = measured_mask(region, *size)
    if mask is None or not {"VSA_002", "VSA_003", "VSA_007"}.intersection(check_ids):
        return region, geometry

    import numpy as np
    from scipy import ndimage

    # Work in the measured bounds. Background connected to the exterior is
    # never filled, including gaps at the image border and between objects.
    x, y, w, h = geometry["bbox"]
    bounds = (x, y, x + w, y + h)
    pixels = np.asarray(mask.crop(bounds), dtype=bool)
    holes = ndimage.binary_fill_holes(pixels) & ~pixels
    count = int(holes.sum())
    if not count:
        return region, geometry
    area = geometry["mask_area"]
    geometry["enclosed_hole_pixels"] = count
    if "VSA_002" in check_ids:
        # A large enclosed area may be intentional background. Don't guess.
        if count > area * .02:
            geometry["requires_hole_review"] = True
            return region, geometry
    else:
        # Work in fractions of object area, not pixel counts. A pinhole
        # must be small both individually (2% linear scale squared) and
        # in aggregate (0.1%) so larger openings retain their topology.
        labels, _ = ndimage.label(holes)
        holes &= np.bincount(labels.ravel())[labels] <= area * .02 ** 2
        count = int(holes.sum())
        if not count or count > area * .001:
            return region, geometry

    mask.paste(255, bounds, Image.fromarray(holes))
    cleaned = _geometry(mask, bounds)
    cleaned.update(raw_mask_digest=geometry["mask_digest"], filled_hole_pixels=count,
                   enclosed_hole_pixels=geometry["enclosed_hole_pixels"])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (cleaned["mask_digest"] + ".png")
    # Concurrent targets may produce the same mask. Publish only complete files.
    with NamedTemporaryFile(dir=directory, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        mask.save(temporary, format="PNG")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return region.model_copy(update={"mask_path": str(path)}), cleaned


def approved_execution(region, metadata: dict, width: int, height: int, source_digest: str) -> bool:
    if metadata.get('visual_safety_contract') != CONTRACT or metadata.get('visual_redaction_approved') is not True:
        return False
    geometry=measure(region,width,height)
    review=metadata.get('visual_region_review') or {}
    return (geometry.get('valid') is True
        and geometry['mask_digest']==metadata.get('visual_mask_digest')==review.get('mask_digest')
        and source_digest==metadata.get('visual_source_image_digest')==review.get('source_image_digest')
        and review.get('scope')=='candidate_mask' and review.get('accepted') is True)
