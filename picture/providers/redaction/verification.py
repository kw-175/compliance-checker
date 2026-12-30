"""Verify saved visual masks and machine-readable identifiers without logging values."""

from __future__ import annotations

import time
from typing import Any

from picture.domain.enums import RedactionMode
from picture.domain.visual_geometry import measured_mask
from picture.domain.visual_safety import CONTRACT as VISUAL_CONTRACT
from picture.providers.ocr.finebox import MODEL_REVISION, _crop, rpc_recognize


def _canonical(value: str) -> str:
    return "".join(ch.casefold() for ch in value if ch.isalnum())


def _verify_visual_masks(path: str, operations: list, result: dict[str, Any]) -> None:
    """Check the actual saved pixels against the exact pre-approved mask."""
    from PIL import Image, ImageChops

    visual = [op for op in operations if op.metadata.get("visual_safety_contract") == VISUAL_CONTRACT]
    if not visual:
        return
    try:
        with Image.open(path) as source:
            image = source.convert("RGB")
    except (OSError, ValueError):
        result["unverified"].extend(op.finding_id for op in visual)
        return
    for op in visual:
        mask, geometry = measured_mask(op.region, *image.size)
        review = op.metadata.get("visual_region_review") or {}
        color = None
        if op.mode == RedactionMode.BLACK_BOX:
            color = (0, 0, 0)
        elif op.mode == RedactionMode.SOLID_FILL:
            color = op.metadata.get("render_fill_rgb")
        if (mask is None or not op.applied or not color or not review.get("accepted")
                or op.metadata.get("execution_status") != "applied"
                or geometry["mask_digest"] != review.get("mask_digest")
                or geometry["mask_digest"] != op.metadata.get("visual_mask_digest")):
            result["unverified"].append(op.finding_id)
            continue
        bounds = mask.getbbox()
        actual = image.crop(bounds)
        expected = Image.new("RGB", actual.size, tuple(color))
        actual.paste(expected, mask=ImageChops.invert(mask.crop(bounds)))
        if ImageChops.difference(actual, expected).getbbox():
            result["residual"].append(op.finding_id)
        result["checked"] += 1


def verify_render(
    path: str, findings: list, operations: list, *, socket_path: str, max_instances: int, timeout: float,
) -> dict[str, Any]:
    result = {"checked": 0, "residual": [], "unverified": []}
    _verify_visual_masks(path, operations, result)
    codes = set()
    instances = {}
    applied = set()
    for op in operations:
        if not op.applied:
            continue
        applied.add(op.finding_id)
        applied.update(op.metadata.get("source_finding_ids", []))
        category = op.metadata.get("source_category")
        if category in {"qr_code", "barcode"}:
            codes.add(category)
    for finding in findings:
        meta = finding.metadata
        if not socket_path or finding.finding_id not in applied or not meta.get("ocr_redaction_approved"):
            continue
        instance = meta.get("ocr_instance_id")
        if not instance or not meta.get("ocr_original_polygon"):
            result["unverified"].append(instance or finding.finding_id)
            continue
        polygon, hits = instances.setdefault(instance, (meta["ocr_original_polygon"], set()))
        for hit in meta.get("ocr_hit_fragments", []):
            value = _canonical(hit["text"])
            if value:
                hits.add(value)

    if not codes and not instances:
        return result
    try:
        import cv2

        image = cv2.imread(str(path))
        if image is None:
            raise ValueError("Cannot open rendered image")
    except (ImportError, OSError, ValueError):
        result["unverified"].extend(sorted(codes))
        result["unverified"].extend(instances)
        return result

    for category in sorted(codes):
        try:
            from picture.providers.vision.privacy_specialists import OpenCVBarcodeDetector, OpenCVQRCodeDetector

            detector = OpenCVQRCodeDetector() if category == "qr_code" else OpenCVBarcodeDetector()
            if detector.has_readable_code(image):
                result["residual"].append(category)
            result["checked"] += 1
        except Exception:
            result["unverified"].append(category)

    deadline = time.monotonic() + timeout
    for index, (instance, (polygon, hits)) in enumerate(instances.items()):
        if not hits or index >= max_instances or time.monotonic() >= deadline:
            result["unverified"].append(instance)
            continue
        try:
            png, _, _, width, height = _crop(image, polygon)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("OCR verification budget exhausted")
            reply = rpc_recognize(socket_path, png, remaining)
            if (reply.get("model_revision") != MODEL_REVISION or reply.get("crop_width") != width
                    or reply.get("crop_height") != height or not isinstance(reply.get("text"), str)):
                raise ValueError("Unverified crop response")
            observed = _canonical(reply["text"])
            if any(value in observed for value in hits):
                result["residual"].append(instance)
            result["checked"] += 1
        except Exception:
            result["unverified"].append(instance)
    return result
