"""Read-only platform views of OCR execution regions, not new semantic findings.

The domain job remains the risk/evidence ledger. A display item represents one
physical operation; shared operations retain all source findings in metadata.
No geometry is inferred, joined, padded or written back into that ledger.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from typing import Any

from picture.domain.models import PictureFinding, RedactionOperation
from picture.domain.ocr_finebox import execution_region_matches
from picture.domain.ocr_instances import CONTRACT, locked_region_matches


@dataclass
class PictureResultProjection:
    findings: list[PictureFinding]
    redaction_operations: list[RedactionOperation]


def _is_ocr(item: PictureFinding | RedactionOperation) -> bool:
    return item.metadata.get("ocr_contract") == CONTRACT


def _source_summary(finding: PictureFinding) -> dict[str, Any]:
    """Keep each semantic result, including secondary hits of a shared action."""
    return {
        **{key: getattr(finding, key) for key in (
            "finding_id", "category", "label", "score", "text_span", "reason_code", "explanation",
            "provider", "provider_version", "threshold_used",
        )},
        "finding_type": finding.finding_type.value,
        "region": finding.region.model_dump(mode="json") if finding.region else None,
        "ocr_action": finding.metadata.get("ocr_action"),
        "ocr_hit_fragments": deepcopy(finding.metadata.get("ocr_hit_fragments", [])),
        "ocr_original_polygon": deepcopy(finding.metadata.get("ocr_original_polygon")),
    }


def _valid_operation(operation: RedactionOperation, sources: list[PictureFinding]) -> bool:
    meta = operation.metadata
    if not sources or meta.get("ocr_redaction_approved") is not True:
        return False
    for source in sources:
        evidence = source.metadata
        if (evidence.get("ocr_redaction_approved") is not True
                or evidence.get("ocr_action") != "redact"
                or evidence.get("ocr_semantic_review_required")
                or evidence.get("ocr_geometry_hash") != meta.get("ocr_geometry_hash")
                or evidence.get("ocr_instance_id") != meta.get("ocr_instance_id")
                or not locked_region_matches(source.region, evidence)):
            return False
    try:
        return execution_region_matches(operation.region, meta,
            sources[0].metadata.get("ocr_image_width"), sources[0].metadata.get("ocr_image_height"))
    except (TypeError, ValueError):
        return False


def _clear_legacy_geometry(metadata: dict[str, Any]) -> None:
    # Existing consumers also inspect these aliases. Never let a stale mask or
    # coarse polygon override the authoritative polygon in the wire region.
    aliases = ("mask_path", "mask_uri", "polygons", "evidence_regions", "mask_area",
               "mask_area_ratio", "mask_bbox_fill_ratio", "mask_quality_score")
    original = {key: metadata.pop(key) for key in aliases if key in metadata}
    if original:
        metadata["ocr_original_region_metadata"] = original


def _state(operation: RedactionOperation, valid: bool) -> str:
    status = str(operation.metadata.get("execution_status") or "not_applied")
    if status == "applied" and operation.applied:
        return "applied" if valid else "invalid_evidence"
    return "not_applied" if status == "applied" else status


def _operation_sources(
    operation: RedactionOperation, ocr: dict[str, PictureFinding],
) -> list[PictureFinding]:
    ids = [operation.finding_id]
    aliases = operation.metadata.get("source_finding_ids")
    if isinstance(aliases, list):
        ids.extend(value for value in aliases if isinstance(value, str))
    sources = [ocr[value] for value in dict.fromkeys(ids) if value in ocr]
    sources.sort(key=lambda item: item.metadata.get("ocr_action") == "allow")
    return sources


def count_public_redaction_operations(
    findings: list[PictureFinding], operations: list[RedactionOperation],
) -> int:
    """Polling must not clone full audit metadata or generate all display views."""
    ocr = {item.finding_id: item for item in findings if _is_ocr(item)}
    return sum(
        not _is_ocr(operation) or (
            operation.applied and operation.metadata.get("execution_status") == "applied"
            and _valid_operation(operation, _operation_sources(operation, ocr))
        )
        for operation in operations
    )


def project_picture_result(
    findings: list[PictureFinding], operations: list[RedactionOperation],
) -> PictureResultProjection:
    """Use executed geometry in existing fields without mutating domain objects.

    A split action gets deterministic view IDs; its public operation uses the
    same ID so existing platform adapters need no alias or polygon-list support.
    Deduplicated actions stay deduplicated, rather than manufacturing executions
    for every source risk. Risk counts/policy continue to use the original job.
    """
    ocr = {item.finding_id: item for item in findings if _is_ocr(item)}
    # Non-OCR behavior is deliberately unchanged.
    if not ocr and not any(_is_ocr(operation) for operation in operations):
        return PictureResultProjection(findings, operations)

    relationships: dict[int, list[PictureFinding]] = {}
    owned: dict[str, list[int]] = {}
    covered: set[str] = set()
    for index, operation in enumerate(operations):
        if not _is_ocr(operation):
            continue
        sources = _operation_sources(operation, ocr)
        if not sources:
            continue
        relationships[index] = sources
        owned.setdefault(sources[0].finding_id, []).append(index)
        covered.update(item.finding_id for item in sources)

    projected_operations = [operation.model_copy(deep=True) for operation in operations]
    views: dict[str, list[PictureFinding]] = {}
    reserved_ids = {item.finding_id for item in findings}
    for index, operation in enumerate(operations):
        if not _is_ocr(operation):
            continue
        sources = relationships.get(index, [])
        valid = _valid_operation(operation, sources)
        state = _state(operation, valid)
        public_operation = projected_operations[index]
        # Planned operations have applied=True by legacy default; that is not
        # execution evidence. Preserve the source flags, but do not advertise it.
        public_operation.metadata["ocr_source_applied"] = operation.applied
        public_operation.metadata["ocr_source_execution_status"] = operation.metadata.get("execution_status")
        public_operation.applied = state == "applied"
        public_operation.metadata["execution_status"] = state
        if not sources or all(item.metadata.get("ocr_action") == "allow" for item in sources):
            continue
        primary = next((item for item in sources if item.metadata.get("ocr_action") != "allow"), sources[0])
        if len(owned[primary.finding_id]) == 1:
            view_id = primary.finding_id
        else:
            identity = json.dumps({"source": primary.finding_id,
                "region": operation.region.model_dump(mode="json"), "mode": operation.mode.value},
                sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            digest = hashlib.sha256(identity.encode()).hexdigest()
            view_id = f"{primary.finding_id}__ocr_region_{digest[:16]}"
            # Do not collide with caller-supplied finding IDs or other views.
            suffix = 0
            while view_id in reserved_ids:
                suffix += 1
                view_id = f"{primary.finding_id}__ocr_region_{digest}_{suffix}"
        reserved_ids.add(view_id)
        public_operation.finding_id = view_id
        public_operation.metadata["ocr_source_finding_ids"] = [item.finding_id for item in sources]
        view = primary.model_copy(deep=True)
        view.finding_id = view_id
        meta = view.metadata
        _clear_legacy_geometry(meta)
        meta.update({
            "ocr_result_projection": "execution_region_v1",
            "ocr_source_finding_ids": [item.finding_id for item in sources],
            "ocr_source_findings": [_source_summary(item) for item in sources],
            "ocr_execution_status": state,
            "ocr_source_operations": [operation.model_dump(mode="json")],
            "ocr_processing_regions": [operation.region.model_dump(mode="json")] if state == "applied" else [],
            "redaction_granularity": "ocr_fragment" if state == "applied" and operation.metadata.get("ocr_finebox_execution") else "ocr_instance",
        })
        if state == "applied":
            view.region = operation.region.model_copy(deep=True)
        elif not locked_region_matches(primary.region, primary.metadata):
            view.region = None
            meta.update(localization_status="unlocalized", requires_manual_region_review=True)
        fragments = [hit for item in sources for hit in item.metadata.get("ocr_hit_fragments", [])]
        meta["ocr_hit_fragments"] = list({json.dumps(hit, sort_keys=True, ensure_ascii=False): deepcopy(hit) for hit in fragments}.values())
        texts = list(dict.fromkeys(item.text_span for item in sources if item.text_span))
        reasons = list(dict.fromkeys(item.explanation for item in sources if item.explanation))
        view.text_span = "；".join(texts) or primary.text_span
        view.explanation = "；".join(reasons) or primary.explanation
        # Do not erase review requirements from a secondary semantic finding.
        meta["review_required"] = any(bool(item.metadata.get("review_required") or item.metadata.get("requires_manual_region_review")
            or item.metadata.get("ocr_semantic_review_required")) for item in sources) or state != "applied"
        views.setdefault(primary.finding_id, []).append(view)

    projected_findings: list[PictureFinding] = []
    for finding in findings:
        if not _is_ocr(finding):
            projected_findings.append(finding)
        elif finding.finding_id in views:
            projected_findings.extend(views[finding.finding_id])
        elif finding.finding_id not in covered and finding.metadata.get("ocr_action") != "allow":
            view = finding.model_copy(deep=True)
            _clear_legacy_geometry(view.metadata)
            view.metadata.update(ocr_execution_status="not_applied", ocr_processing_regions=[])
            view.metadata["review_required"] = bool(view.metadata.get("review_required")
                or view.metadata.get("requires_manual_region_review")
                or view.metadata.get("ocr_semantic_review_required")
                or view.metadata.get("ocr_redaction_approved"))
            projected_findings.append(view)
    # The deployed platform treats any matching operation as redacted, ignoring
    # applied. Publish successful OCR actions only; attempted/planned/failed
    # actions remain in the domain ledger and the view's audit metadata above.
    visible_operations = [public for source, public in zip(operations, projected_operations)
                          if not _is_ocr(source) or public.applied]
    return PictureResultProjection(projected_findings, visible_operations)
