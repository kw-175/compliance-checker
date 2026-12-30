"""Check rendered pixels for residual machine-readable identifiers, without logging values."""

from __future__ import annotations

import time
from typing import Any

from picture.providers.ocr.finebox import MODEL_REVISION, _crop, rpc_recognize


def _canonical(value: str) -> str:
    return "".join(ch.casefold() for ch in value if ch.isalnum())


def verify_render(
    path: str, findings: list, operations: list, *, socket_path: str, max_instances: int, timeout: float,
) -> dict[str, Any]:
    result = {"checked": 0, "residual": [], "unverified": []}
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
