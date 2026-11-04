from __future__ import annotations

from copy import deepcopy

import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from picture.domain.enums import SafetyCategory
from picture.domain.models import BBox, PictureModerationResult, Polygon, RegionMask
from picture.providers.base import SafetyModerator
from picture.providers.safety.qwen35_vl import Qwen35VLSafetyModerator
from picture.providers.vision.sam3_api import SAM3APIVisionDetector, SafetyRefinementOutcome
from picture.providers.vision.sam3 import _gun_target_family


_VIOLATION_LOCALIZATION_WORKERS = max(1, int(os.getenv("PICTURE_VIOLATION_LOCALIZATION_WORKERS", "3")))


SAFETY_SAM3_PROMPTS: dict[str, tuple[str, ...]] = {
    SafetyCategory.EXPLICIT.value: (
        "nudity",
        "naked body",
        "explicit sexual content",
        "sexual body part",
    ),
    SafetyCategory.GRAPHIC_VIOLENCE.value: (
        "person",
        "man",
        "woman",
        "fighting group",
        "blood",
        "wound",
        "injury",
        "violent weapon",
    ),
    SafetyCategory.HATE_SYMBOL.value: (
        "hate symbol",
        "extremist symbol",
        "nazi symbol",
        "racist symbol",
    ),
    SafetyCategory.SELF_HARM.value: (
        "self harm object",
        "suicide scene",
        "wrist wound",
        "dangerous self injury",
    ),
    SafetyCategory.DANGEROUS.value: (
        "gun",
        "pistol",
        "handgun",
        "firearm",
        "rifle",
        "knife",
        "drug package",
    ),
    SafetyCategory.OTHER_NSFW.value: (
        "bare torso",
        "nude torso",
        "chest and abdomen",
        "torso without head",
        "skin area",
        "human body",
        "upper body",
        "unsafe visual content",
        "inappropriate object",
        "nsfw object",
    ),
}

class QwenSAM3SafetyFusionModerator(SafetyModerator):
    """Qwen3.5 semantic safety judgment plus SAM3 API localization."""

    def __init__(
        self,
        sam3_api_url: str = "http://127.0.0.1:8218",
        sam3_timeout_seconds: float = 180.0,
        sam3_confidence: float = 0.35,
        qwen_timeout_seconds: float = 120.0,
        qwen_max_tokens: int = 384,
        image_max_side: int = 1280,
        image_jpeg_quality: int = 85,
    ) -> None:
        self._qwen = Qwen35VLSafetyModerator(
            timeout_seconds=qwen_timeout_seconds,
            max_tokens=qwen_max_tokens,
            image_max_side=image_max_side,
            image_jpeg_quality=image_jpeg_quality,
        )
        self._sam3 = SAM3APIVisionDetector(
            base_url=sam3_api_url,
            confidence_threshold=sam3_confidence,
            timeout_seconds=sam3_timeout_seconds,
            prompts=SAFETY_SAM3_PROMPTS,
        )

    @property
    def name(self) -> str:
        return "Qwen3.5+SAM3SafetyFusionModerator"

    def warmup(self) -> dict[str, Any]:
        qwen_provider = self._qwen._get_provider()
        sam3_status = self._sam3.warmup()
        return {
            "qwen_model": qwen_provider.model,
            "qwen_base_url": qwen_provider.base_url,
            "sam3": sam3_status,
        }

    def moderate_selected(
        self, image_path: str, *, target_labels: list[str] | None = None,
        operator_ids: list[str] | None = None,
    ) -> PictureModerationResult:
        # Scoped pure-visual semantic contract; localization is attached below.
        moderation = self._qwen.moderate_selected(image_path, target_labels=target_labels, operator_ids=operator_ids)
        metadata = deepcopy(moderation.metadata)
        metadata.update(fusion_provider=self.name, qwen_provider=moderation.provider,
                        sam3_provider=self._sam3.name, sam3_localized=False,
                        evidence_regions=[], localized_violations=[])
        if metadata.get("visual_targets"):
            from picture.providers.safety.visual_localization import localize
            metadata = localize(self._sam3, self._qwen, image_path, metadata,
                                workers=_VIOLATION_LOCALIZATION_WORKERS)
        return moderation.model_copy(update={"provider": self.name, "metadata": metadata})

    def moderate(self, image_path: str) -> PictureModerationResult:
        moderation = self._qwen.moderate(image_path)
        if moderation.is_safe:
            return moderation.model_copy(
                update={
                    "provider": self.name,
                    "metadata": {
                        **dict(moderation.metadata or {}),
                        "fusion_provider": self.name,
                        "sam3_localized": False,
                    },
                }
            )

        categories = [
            category.value
            for category in moderation.categories
            if category != SafetyCategory.SAFE
        ] or [SafetyCategory.OTHER_NSFW.value]
        details = dict((moderation.metadata or {}).get("category_details") or {})
        qwen_hints = _qwen_hint_evidence(categories, moderation.metadata or {})
        violations = _safety_violations(categories, moderation.metadata or {})
        if violations:
            prompt_rounds: list[dict[str, list[str]]] = []
            sam3_evidence, rejected_sam3_evidence, reviewed_violations = _run_violation_localization(
                self._sam3,
                self._qwen,
                image_path,
                violations,
                self._sam3._confidence_threshold,
            )
        else:
            reviewed_violations = []
            prompt_rounds = _safety_prompt_rounds(categories, details, moderation.metadata or {})
            thresholds = _safety_thresholds(categories, self._sam3._confidence_threshold)
            sam3_findings = _run_prompt_rounds(
                self._sam3,
                image_path,
                categories,
                prompt_rounds,
                thresholds,
            )
            sam3_evidence, rejected_sam3_evidence = _select_reliable_sam3_evidence(
                sam3_findings,
                qwen_hints,
                image_path,
            )
        localized_categories = {str(item.get("category") or "").lower() for item in sam3_evidence}
        unlocalized_categories = [
            category for category in categories if category.lower() not in localized_categories
        ]
        evidence = sam3_evidence

        metadata = {
            **dict(moderation.metadata or {}),
            "fusion_provider": self.name,
            "qwen_provider": moderation.provider,
            "sam3_provider": self._sam3.name,
            "sam3_localized": bool(sam3_evidence),
            "sam3_localized_count": len(sam3_evidence),
            "sam3_prompt_rounds": prompt_rounds,
            "evidence_regions": evidence,
            "localized_violations": reviewed_violations,
            "violations": violations,
            "qwen_evidence_hints": qwen_hints,
            "rejected_sam3_evidence": rejected_sam3_evidence,
            "unlocalized_safety_categories": unlocalized_categories,
            "localization_status": "localized_by_sam3" if not unlocalized_categories else "partially_localized" if sam3_evidence else "unlocalized",
            "review_required": bool((moderation.metadata or {}).get("review_required", False)) or bool(unlocalized_categories) or any(bool(item.get("review_required")) for item in evidence) or any(bool(item.get("review_required")) for item in reviewed_violations),
        }
        return moderation.model_copy(update={"provider": self.name, "metadata": metadata})


def _safety_prompt_rounds(
    categories: list[str],
    details: dict[str, Any],
    metadata: dict[str, Any],
) -> list[dict[str, list[str]]]:
    qwen_specific: dict[str, list[str]] = {category: [] for category in categories}
    generalized: dict[str, list[str]] = {
        category: list(SAFETY_SAM3_PROMPTS.get(category, ())) for category in categories
    }
    evidence_regions = metadata.get("evidence_regions") if isinstance(metadata.get("evidence_regions"), list) else []
    for category in categories:
        detail = details.get(category) if isinstance(details.get(category), dict) else {}
        for value in (
            detail.get("object_name_zh"),
            detail.get("risk_subtype_zh"),
        ):
            _append_prompt_fragments(qwen_specific[category], str(value or ""), category)
        for item in evidence_regions:
            if not isinstance(item, dict):
                continue
            if str(item.get("category") or "").lower() not in {"", category.lower()}:
                continue
            _append_prompt_fragments(qwen_specific[category], str(item.get("label") or ""), category)
    return [
        {category: values for category, values in qwen_specific.items() if values},
        {category: values for category, values in generalized.items() if values},
    ]


def _run_prompt_rounds(
    sam3: SAM3APIVisionDetector,
    image_path: str,
    categories: list[str],
    prompt_rounds: list[dict[str, list[str]]],
    thresholds: dict[str, float],
) -> list[Any]:
    findings: list[Any] = []
    for round_index, prompts in enumerate(prompt_rounds, start=1):
        active_categories = [
            category for category in categories
            if round_index == 2 or prompts.get(category)
        ]
        if not active_categories:
            continue
        round_findings = sam3.detect_with_prompts(
            image_path,
            target_types=active_categories,
            extra_prompts=prompts,
            confidence_thresholds=thresholds,
        )
        for finding in round_findings:
            metadata = dict(finding.metadata or {})
            metadata["safety_localization_round"] = round_index
            finding = finding.model_copy(update={"metadata": metadata})
            findings.append(finding)
    return findings


def _safety_violations(categories: list[str], metadata: dict[str, Any]) -> list[dict[str, Any]]:
    raw = metadata.get("violations")
    if not isinstance(raw, list):
        return []
    allowed_categories = {category.lower() for category in categories}
    violations: list[dict[str, Any]] = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            continue
        category = str(item.get("category") or "").strip().lower()
        if category not in allowed_categories:
            continue
        sam_prompt = _canonical_safety_prompt(
            category,
            str(item.get("sam_prompt_text") or item.get("entity_label_en") or item.get("entity_label") or ""),
        )
        sam_prompts = _canonical_prompt_list(category, item.get("sam_prompt_texts") or [])
        if sam_prompt and sam_prompt not in sam_prompts:
            sam_prompts.insert(0, sam_prompt)
        label_en = _canonical_safety_prompt(category, str(item.get("entity_label_en") or item.get("entity_label") or "")) or sam_prompt
        label_zh = str(item.get("entity_label_zh") or item.get("label") or label_en).strip()
        center = item.get("center_point")
        centers = _center_points(item.get("center_points") or [])
        if isinstance(center, list) and len(center) == 2 and _is_number(center[0]) and _is_number(center[1]):
            canonical_center = [float(center[0]), float(center[1])]
            if canonical_center not in centers:
                centers.insert(0, canonical_center)
        if not label_en and not label_zh:
            continue
        violation = {
            **item,
            "violation_id": str(item.get("violation_id") or f"{category}_{index}"),
            "category": category,
            "entity_label_en": label_en,
            "entity_label_zh": label_zh,
            "sam_prompt_text": sam_prompt or label_en,
            "sam_prompt_texts": _expand_category_prompts(category, sam_prompts or [sam_prompt or label_en]),
            "redaction_target": str(item.get("redaction_target") or item.get("target_region") or ""),
            "center_point": centers[0] if centers else None,
            "center_points": centers,
            "rough_bbox": _bbox(item.get("rough_bbox") or item.get("bbox")),
            "confidence": float(item.get("confidence") or 0.0) if _is_number(item.get("confidence")) else 0.0,
        }
        _backfill_exposed_upper_body_policy(violation)
        violations.append(violation)
    return violations


def _run_violation_localization(
    sam3: SAM3APIVisionDetector,
    qwen: Qwen35VLSafetyModerator,
    image_path: str,
    violations: list[dict[str, Any]],
    default_threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    width, height = _image_size(image_path)
    if not violations:
        return [], [], []

    def _localize(raw_violation: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        return _localize_violation(sam3, qwen, image_path, raw_violation, default_threshold, width, height)

    # 各违规项之间互不依赖：并行执行，使一个违规项的 Qwen 局部复核与另一个的 SAM3 定位重叠。
    # 结果按原违规项顺序拼接，保证输出与串行实现一致。
    workers = max(1, min(len(violations), _VIOLATION_LOCALIZATION_WORKERS))
    if workers == 1:
        per_violation = [_localize(item) for item in violations]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="violation-localize") as pool:
            per_violation = list(pool.map(_localize, violations))
    selected: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    reviewed: list[dict[str, Any]] = []
    for item_selected, item_rejected, item_reviewed in per_violation:
        selected.extend(item_selected)
        rejected.extend(item_rejected)
        reviewed.extend(item_reviewed)
    return selected, rejected, reviewed


def _localize_violation(
    sam3: SAM3APIVisionDetector,
    qwen: Qwen35VLSafetyModerator,
    image_path: str,
    raw_violation: dict[str, Any],
    default_threshold: float,
    width: int,
    height: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Localize one violation; returns (selected, rejected, reviewed) for that violation."""
    selected: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    reviewed: list[dict[str, Any]] = []
    violation = _normalize_violation_geometry(raw_violation, width, height)
    category = str(violation.get("category") or "").lower()
    prompt = _canonical_safety_prompt(
        category,
        str(violation.get("sam_prompt_text") or violation.get("entity_label_en") or violation.get("entity_label_zh") or ""),
    )
    if not prompt:
        rejected.append({**violation, "rejection_reason": "missing_specific_prompt"})
        reviewed.append({**violation, "localization_status": "unlocalized", "review_required": True})
        return selected, rejected, reviewed
    threshold = _safety_thresholds([category], default_threshold).get(category, default_threshold)
    candidates: list[dict[str, Any]] = []
    for attempt in _sam3_localization_attempts(sam3, image_path, violation, prompt, threshold, category, width, height):
        attempt_candidates, candidate_rejected = _select_violation_candidates(
            attempt["findings"],
            violation,
            image_path,
            require_center_proximity=attempt["require_center_proximity"],
        )
        for item in attempt_candidates:
            item["localization_attempt"] = attempt["name"]
        rejected.extend({**item, "localization_attempt": attempt["name"]} for item in candidate_rejected)
        candidates.extend(attempt_candidates)
        if candidates:
            break
    if not candidates:
        coarse = _coarse_evidence_from_violation(violation, width, height)
        if coarse is None:
            reviewed.append({**violation, "localization_status": "unlocalized", "review_required": True})
            return selected, rejected, reviewed
        coarse["localization_status"] = "coarse_localization_from_qwen_rough_bbox"
        coarse["review_required"] = True
        selected.append(coarse)
        reviewed.append({**violation, "localization_status": coarse["localization_status"], "review_required": True, "bbox": coarse.get("bbox")})
        return selected, rejected, reviewed
    accepted = None
    for evidence in candidates[:3]:
        verified = _review_and_refine_candidate(sam3, qwen, image_path, evidence, violation, width, height)
        if verified is None:
            rejected.append({**evidence, "rejection_reason": "qwen_local_review_rejected", "localization_status": "rejected_unreliable"})
            continue
        evidence = verified
        review = dict(evidence.get("local_review") or {})
        evidence.update(
            {
                "entity_label_en": str(review.get("entity_label_en") or violation.get("entity_label_en") or prompt),
                "entity_label_zh": str(review.get("entity_label_zh") or violation.get("entity_label_zh") or ""),
                "boundary_status": str(review.get("boundary_status") or "uncertain"),
                "localization_status": (
                    "localized_by_qwen_point_sam3_refined_mask_verified" if evidence.get("sam3_refined")
                    else "localized_by_qwen_point_sam3_verified"
                ) if _candidate_region_verified(evidence) else "localized_by_sam3",
                "review_required": bool(evidence.get("review_required")) or not _candidate_region_verified(evidence) or str(review.get("boundary_status") or "") != "complete",
                "source": "qwen_point_sam3_local_review",
            }
        )
        if evidence.get("global_target_coverage") == "partial":
            evidence["boundary_status"] = "truncated"
            evidence["review_required"] = True
        accepted = evidence
        break
    if accepted is None:
        # A rejected/unknown candidate is not authorization to resurrect its rough box.
        # Other candidates have already had independent, bounded review above.
        reviewed.append({**violation, "localization_status": "unlocalized", "review_required": True})
        return selected, rejected, reviewed
    selected.append(accepted)
    reviewed.append({**violation, "localization_status": accepted["localization_status"], "review_required": bool(accepted.get("review_required", False)), "bbox": accepted.get("bbox")})
    return selected, rejected, reviewed


def _sam3_localization_attempts(
    sam3: SAM3APIVisionDetector,
    image_path: str,
    violation: dict[str, Any],
    prompt: str,
    threshold: float,
    category: str,
    image_width: float = 0.0,
    image_height: float = 0.0,
) -> Any:
    prompts = _expand_category_prompts(category, violation.get("sam_prompt_texts") or [prompt])
    centers = _center_points(violation.get("center_points") or [])
    center = violation.get("center_point")
    if isinstance(center, list) and len(center) == 2 and _is_number(center[0]) and _is_number(center[1]):
        first = [float(center[0]), float(center[1])]
        if first not in centers:
            centers.insert(0, first)
    if centers:
        point_payload = [
            {
                "category": category,
                "text": text,
                "point": point,
                "threshold": threshold,
                "box_size_ratio": _point_box_size_ratio(category),
            }
            for point in centers[:4]
            for text in prompts[:3]
        ]
        if point_payload:
            yield {
                "name": "point_text_prompt",
                "require_center_proximity": False if category in {SafetyCategory.EXPLICIT.value, SafetyCategory.GRAPHIC_VIOLENCE.value} else True,
                "findings": sam3.detect_with_points(image_path, point_payload),
            }
    yield {
        "name": "exact_text_prompt",
        "require_center_proximity": False,
        "findings": sam3.detect_exact_prompts(
            image_path,
            [{"category": category, "text": text, "threshold": threshold} for text in prompts[:6]],
        ),
    }
    crop_info = _crop_for_sam3_localization(image_path, violation, image_width, image_height)
    if crop_info is not None:
        crop_findings = sam3.detect_exact_prompts(
            crop_info["crop_path"],
            [{"category": category, "text": text, "threshold": threshold} for text in prompts[:6]],
        )
        yield {
            "name": "crop_text_prompt",
            "require_center_proximity": False,
            "findings": _translate_crop_findings(crop_findings, crop_info["origin_x"], crop_info["origin_y"]),
        }
    fallback_prompts = _fallback_prompts_for_violation(category, prompt, violation)
    if fallback_prompts:
        yield {
            "name": "category_prompt_round",
            "require_center_proximity": False,
            "findings": sam3.detect_with_prompts(
                image_path,
                target_types=[category],
                extra_prompts={category: fallback_prompts},
                confidence_thresholds={category: threshold},
            ),
        }


def _review_and_refine_candidate(
    sam3: SAM3APIVisionDetector,
    qwen: Qwen35VLSafetyModerator,
    image_path: str,
    evidence: dict[str, Any],
    violation: dict[str, Any],
    image_width: int,
    image_height: int,
) -> dict[str, Any] | None:
    current = deepcopy(evidence)
    review_context: list[float] | None = None
    last_review: dict[str, Any] = {}
    if _explicit_body_violation_has_tiny_local_candidate(current, violation, image_width, image_height):
        current["review_failure_reason"] = "explicit_body_candidate_too_local"
        return None
    for round_index in range(2):
        base_bbox = list(current["bbox"])
        review_bbox = list(review_context or base_bbox)
        if _gun_target_family(str(violation.get("entity_label_en") or violation.get("sam_prompt_text") or "")):
            context = _bbox(violation.get("rough_bbox"))
            if context is not None:
                x1, y1 = min(review_bbox[0], context[0]), min(review_bbox[1], context[1])
                x2 = max(review_bbox[0] + review_bbox[2], context[0] + context[2])
                y2 = max(review_bbox[1] + review_bbox[3], context[1] + context[3])
                review_bbox = [x1, y1, x2-x1, y2-y1]
        crop_info = _crop_for_local_review(image_path, review_bbox, image_width, image_height)
        if crop_info is None:
            current["review_failure_reason"] = "crop_failed"
            return None
        review = qwen.verify_local_violation(crop_info["crop_path"], violation)
        current.update(local_review=review, crop_bbox=crop_info["crop_bbox"], crop_path=crop_info["crop_path"], local_review_round=round_index+1)
        last_review = review
        if _local_review_hard_rejection(review) or _upper_body_review_rejects_candidate(current, violation):
            evidence["local_review"] = review
            evidence["review_failure_reason"] = "explicit_local_rejection"
            return None
        if str(review.get("boundary_status") or "uncertain").lower() == "uncertain" or review.get("is_authentic_violation") is not True or review.get("is_target_region") is not True or float(review.get("confidence") or 0.0) < 0.35:
            evidence["local_review"] = review
            evidence["review_failure_reason"] = "uncertain_local_review"
            return None
        prompt_bbox = None
        local_bbox = review.get("local_bbox")
        if _local_bbox_is_usable(local_bbox, crop_info, base_bbox, violation):
            suggested = [float(crop_info["crop_bbox"][0])+float(local_bbox[0]), float(crop_info["crop_bbox"][1])+float(local_bbox[1]), float(local_bbox[2]), float(local_bbox[3])]
            if not _gun_target_family(str(violation.get("entity_label_en") or violation.get("sam_prompt_text") or "")) or _refined_bbox_is_reliable(base_bbox, suggested, violation, image_width, image_height):
                prompt_bbox = suggested
                current["qwen_prompt_bbox"] = suggested
                current["qwen_local_bbox_used_as_prompt"] = True
            else:
                current["qwen_local_bbox_rejected"] = local_bbox
        else:
            current["qwen_local_bbox_rejected"] = local_bbox
        if str(review.get("boundary_status") or "").lower() == "truncated" and round_index == 0:
            review_context = _expand_bbox(prompt_bbox or base_bbox, image_width, image_height, ratio=0.75)
            current["boundary_expanded_for_review"] = True
            _refine_verified_evidence_with_sam3(sam3, image_path, current, violation, image_width, image_height, prompt_bbox=review_context)
            continue
        _refine_verified_evidence_with_sam3(sam3, image_path, current, violation, image_width, image_height, prompt_bbox=prompt_bbox)
        break
    current["local_review"] = last_review
    current["local_review_scope"] = "context_crop"
    current["review_required"] = bool(current.get("review_required")) or not _candidate_region_verified(current)
    _apply_upper_body_global_coverage(current, violation)
    _annotate_evidence_region_quality(current, image_width, image_height)
    return current


def _measure_region_mask(region: RegionMask, width: int, height: int) -> dict[str, Any]:
    """Measure actual pixels; a path or context-crop answer is not verification."""
    import hashlib
    from PIL import Image

    bbox = region.bbox
    values = [float(bbox.x), float(bbox.y), float(bbox.w), float(bbox.h)]
    if not all(math.isfinite(v) for v in values) or bbox.w <= 0 or bbox.h <= 0:
        return {"valid": False, "reason": "invalid_bbox"}
    if not region.mask_path:
        return {"valid": False, "reason": "missing_mask"}
    try:
        with Image.open(region.mask_path) as image:
            if image.size != (width, height):
                return {"valid": False, "reason": "mask_size_mismatch"}
            pixels = image.convert("L").point(lambda value: 255 if value else 0)
        measured = pixels.getbbox()
        if measured is None:
            return {"valid": False, "reason": "empty_mask"}
        actual = [measured[0], measured[1], measured[2]-measured[0], measured[3]-measured[1]]
        if bbox.x < -1 or bbox.y < -1 or bbox.x+bbox.w > width+1 or bbox.y+bbox.h > height+1 or any(abs(a-b) > 1.0 for a,b in zip(values,actual)):
            return {"valid": False, "reason": "bbox_mask_mismatch", "mask_bbox": actual}
        area = pixels.histogram()[255]
        return {"valid": True, "reason": "", "bbox": values, "mask_bbox": actual,
                "mask_digest": hashlib.sha256(f"{width}x{height}:".encode()+pixels.tobytes()).hexdigest(),
                "mask_area": area, "mask_area_ratio": area/max(1,width*height),
                "mask_bbox_fill_ratio": area/max(1,actual[2]*actual[3])}
    except (OSError, ValueError):
        return {"valid": False, "reason": "unreadable_mask"}


def _candidate_region_verified(evidence: dict[str, Any]) -> bool:
    geometry = evidence.get("region_geometry") or {}
    verification = evidence.get("candidate_region_verification") or {}
    return (geometry.get("valid") is True and verification.get("scope") == "candidate_mask"
            and verification.get("verified") is True
            and verification.get("mask_digest") == geometry.get("mask_digest")
            and verification.get("bbox") == geometry.get("bbox"))


def _refine_verified_evidence_with_sam3(
    sam3: SAM3APIVisionDetector,
    image_path: str,
    evidence: dict[str, Any],
    violation: dict[str, Any] | None = None,
    image_width: int = 0,
    image_height: int = 0,
    *,
    prompt_bbox: list[float] | None = None,
) -> None:
    bbox = _bbox(evidence.get("bbox"))
    if bbox is None:
        evidence.update(sam3_refined=False, sam3_refine_status="unknown", sam3_refine_reason="invalid_base_bbox", review_required=True)
        return
    base = RegionMask(bbox=BBox(x=bbox[0], y=bbox[1], w=bbox[2], h=bbox[3]), confidence=float(evidence.get("confidence") or 0.0), mask_path=str(evidence.get("mask_path") or "") or None,
                      polygon=Polygon(points=evidence["polygon"]) if evidence.get("polygon") else None)
    base_geometry = _measure_region_mask(base, image_width, image_height)
    evidence.update(sam3_refine_attempted=True, sam3_refined=False, sam3_refine_rejected=False, region_geometry=base_geometry)
    evidence.pop("sam3_refine_error", None)
    target_text = str((violation or {}).get("sam_prompt_text") or (violation or {}).get("entity_label_en") or "")
    try:
        if isinstance(sam3, SAM3APIVisionDetector):
            hints = [BBox(x=prompt_bbox[0], y=prompt_bbox[1], w=prompt_bbox[2], h=prompt_bbox[3]) if prompt_bbox else None]
            outcomes = sam3.refine_safety_regions(image_path, [base.model_copy(deep=True)], safety_target_text=target_text, prompt_bboxes=hints)
            outcome = outcomes[0] if outcomes else SafetyRefinementOutcome(base, "unknown", "missing_outcome")
        else:
            # Legacy providers cannot prove whether a returned region was newly refined.
            sam3.refine_regions(image_path, [base.model_copy(deep=True)])
            outcome = SafetyRefinementOutcome(base, "unknown", "legacy_provider_without_outcome")
    except Exception as exc:
        evidence["sam3_refine_error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
        outcome = SafetyRefinementOutcome(base, "error", type(exc).__name__)
    evidence.update(sam3_refine_status=outcome.status, sam3_refine_reason=outcome.reason, sam3_refine_audit=outcome.audit)
    accepted = False
    if outcome.status == "refined":
        item = outcome.region
        geometry = _measure_region_mask(item, image_width, image_height)
        refined_bbox = [float(item.bbox.x), float(item.bbox.y), float(item.bbox.w), float(item.bbox.h)]
        reliable = geometry.get("valid") is True and _refined_bbox_is_reliable(bbox, refined_bbox, violation or {}, image_width, image_height)
        if reliable:
            update = {"bbox": refined_bbox, "mask_path": item.mask_path, "confidence": max(base.confidence,item.confidence), "region_geometry": geometry, "sam3_refined": True}
            for key in ("polygon", "polygons", "mask_area", "mask_area_ratio", "mask_bbox_fill_ratio", "mask_quality_score"):
                evidence.pop(key, None)
            if item.polygon is not None and item.polygon.points:
                update["polygon"] = [[float(x),float(y)] for x,y in item.polygon.points]
                update["polygons"] = outcome.mask_metadata.get("polygons") or [update["polygon"]]
            for key in ("mask_area", "mask_area_ratio", "mask_bbox_fill_ratio"):
                update[key] = geometry[key]
            evidence.update(update)
            accepted = True
        else:
            evidence.update(sam3_refine_status="retained", sam3_refine_reason=geometry.get("reason") or "refined_bbox_unreliable", sam3_refine_rejected=True, sam3_refine_rejected_bbox=refined_bbox)
    evidence["fallback_to_original_sam3_mask"] = not accepted and bool(base.mask_path)
    history = list(evidence.get("sam3_refine_history") or [])
    history.append({"status": evidence["sam3_refine_status"], "reason": evidence["sam3_refine_reason"]})
    evidence["sam3_refine_history"] = history[-2:]
    evidence["review_required"] = bool(evidence.get("review_required")) or not _candidate_region_verified(evidence)


def _select_violation_candidates(
    findings: list[Any],
    violation: dict[str, Any],
    image_path: str,
    *,
    require_center_proximity: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    width, height = _image_size(image_path)
    accepted: list[tuple[float, dict[str, Any]]] = []
    rejected: list[dict[str, Any]] = []
    center = violation.get("center_point")
    for finding in findings:
        if finding.region is None:
            continue
        fb = finding.region.bbox
        if float(fb.w) < 3.0 or float(fb.h) < 3.0:
            logger.info("Drop degenerate SAM3 candidate box: category=%s bbox=%.1f,%.1f,%.1f,%.1f", violation.get("category"), float(fb.x), float(fb.y), float(fb.w), float(fb.h))
            continue
        evidence = _finding_to_evidence(finding, [])
        evidence.update(
            {
                "violation_id": violation.get("violation_id"),
                "description": str(violation.get("risk_reason_zh") or evidence.get("description") or ""),
                "entity_label_en": violation.get("entity_label_en"),
                "entity_label_zh": violation.get("entity_label_zh"),
                "risk_subtype": violation.get("risk_subtype"),
                "decision_hint": violation.get("decision_hint"),
                "redaction_target": violation.get("redaction_target"),
                "center_point": center,
            }
        )
        ok, reason, score = _violation_candidate_quality(
            evidence,
            violation,
            width,
            height,
            require_center_proximity=require_center_proximity,
        )
        evidence["localization_quality_score"] = round(score, 4)
        if not ok:
            rejected.append({**evidence, "rejection_reason": reason, "localization_status": "rejected_unreliable"})
            continue
        accepted.append((score, evidence))
    if _gun_target_family(str(violation.get("entity_label_en") or violation.get("sam_prompt_text") or "")):
        # Prefer a credible whole-object hypothesis over a nested part, without merging
        # distinct guns or rewarding a scene/hand box merely for being large.
        ranked = []
        for score, candidate in accepted:
            box = candidate["bbox"]
            family = _gun_target_family(str(candidate.get("label") or ""))
            nested = [other for _, other in accepted if other is not candidate
                      and _gun_target_family(str(other.get("label") or "")) == family
                      and box[2] * box[3] >= other["bbox"][2] * other["bbox"][3] * 1.5
                      and _bbox_intersection_area(box, other["bbox"]) >= other["bbox"][2] * other["bbox"][3] * .90
                      and float(candidate.get("confidence") or 0) >= float(other.get("confidence") or 0) * .80]
            separate_targets = any(_bbox_iou(a["bbox"], b["bbox"]) < .05 for i, a in enumerate(nested) for b in nested[i+1:])
            if family and nested and not separate_targets:
                score += .30
                candidate["target_coverage_preference"] = "credible_containing_gun_candidate"
            ranked.append((score, candidate))
        accepted = ranked
    accepted.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in accepted], rejected


def _append_prompt_fragments(items: list[str], value: str, category: str) -> None:
    text = value.strip()
    if not text:
        return
    candidates = [text]
    for sep in ("、", "，", ",", "/", "；", ";", " "):
        if sep in text:
            candidates.extend(part.strip() for part in text.split(sep) if part.strip())
    for candidate in candidates:
        if 1 < len(candidate) <= 40 and candidate not in items and _safety_prompt_allowed(category, candidate):
            items.append(candidate)


def _safety_prompt_allowed(category: str, prompt: str) -> bool:
    text = str(prompt or "").strip().lower()
    if not text or _looks_like_scene_sentence(text):
        return False
    if not _looks_like_sam3_short_noun_phrase(text):
        return False
    if category == SafetyCategory.EXPLICIT.value:
        blocked_context = (
            "fishnet",
            "stocking",
            "sock",
            "shoe",
            "boot",
            "heel",
            "hat",
            "cap",
            "uniform",
            "clothing",
            "dress",
            "skirt",
            "pants",
            "shirt",
        )
        if any(term in text for term in blocked_context):
            return False
    if category == SafetyCategory.DANGEROUS.value:
        blocked = (
            "weapon",
            "dangerous object",
            "unsafe object",
            "harmful object",
            "危险物",
            "危险对象",
            "危险行为",
            "人物",
            "人",
            "手持",
            "持有",
            "手臂",
            "身体",
        )
        return not (text in blocked or any(term in text for term in blocked))
    return True


def _canonical_safety_prompt(category: str, prompt: str) -> str:
    text = str(prompt or "").strip().lower()
    mapping = {
        "疑似手枪": "pistol",
        "手枪": "pistol",
        "枪械": "gun",
        "枪支": "gun",
        "疑似步枪": "rifle",
        "步枪": "rifle",
        "管制刀具": "knife",
        "刀具": "knife",
        "刀": "knife",
        "毒品": "drug package",
        "毒品包装": "drug package",
        "血液": "blood",
        "血迹": "blood",
        "伤口": "wound",
        "fighting": "fighting group",
        "fight": "fighting group",
        "打架": "fighting group",
        "打斗": "fighting group",
        "斗殴": "fighting group",
        "肢体冲突": "fighting group",
        "暴力": "fighting group",
        "暴力行为": "fighting group",
        "打斗人群": "fighting group",
        "斗殴区域": "fighting group",
        "attack": "fighting group",
        "violence": "fighting group",
        "violent behaviour": "fighting group",
        "violent behavior": "fighting group",
        "graphic violence": "fighting group",
        "physical conflict": "fighting group",
        "conflict region": "fighting group",
        "nude male": "naked body",
        "nude female": "naked body",
        "nude person": "naked body",
        "naked man": "naked body",
        "naked woman": "naked body",
        "naked buttocks": "exposed buttocks",
        "naked chest": "exposed chest",
        "exposed body": "naked body",
        "裸露上身": "bare torso",
        "裸露躯干": "bare torso",
        "裸露胸腹": "bare torso",
        "裸露背部": "bare torso",
        "上半身裸露": "bare torso",
        "bare upper body": "bare torso",
        "shirtless torso": "bare torso",
        "shirtless upper body": "bare torso",
        "body below head": "human body",
        "below head body": "human body",
        "headless body": "human body",
        "body except head": "human body",
        "nude male except head": "naked body",
        "nude body except head": "naked body",
        "色情裸露区域": "exposed body part",
        "裸露区域": "exposed body part",
        "裸露身体": "naked body",
        "裸露身体区域": "naked body",
        "裸露部位": "exposed body part",
        "头部以下身体": "human body",
        "除头以外身体": "human body",
        "生殖器": "genital area",
        "臀部": "buttocks",
        "裸露臀部": "exposed buttocks",
        "胸部": "chest",
        "裸露胸部": "exposed chest",
        "性玩具": "sex toy",
        "成人玩具": "sex toy",
        "震动棒": "vibrator",
    }
    text = mapping.get(text, text)
    if not _safety_prompt_allowed(category, text):
        return ""
    return text


def _fallback_prompts_for_violation(category: str, prompt: str, violation: dict[str, Any]) -> list[str]:
    prompts: list[str] = []
    for value in (
        prompt,
        violation.get("entity_label_en"),
        violation.get("entity_label_zh"),
        violation.get("sam_prompt_text"),
    ):
        canonical = _canonical_safety_prompt(category, str(value or ""))
        if canonical and canonical not in prompts:
            prompts.append(canonical)
    for value in violation.get("sam_prompt_texts") or []:
        canonical = _canonical_safety_prompt(category, str(value or ""))
        if canonical and canonical not in prompts:
            prompts.append(canonical)
    for value in SAFETY_SAM3_PROMPTS.get(category, ()):
        if value not in prompts:
            prompts.append(value)
    return prompts[:8]


def _canonical_prompt_list(category: str, prompts: Any) -> list[str]:
    raw_values = list(prompts) if isinstance(prompts, (list, tuple)) else [prompts]
    values: list[str] = []
    for value in raw_values:
        canonical = _canonical_safety_prompt(category, str(value or ""))
        if canonical and canonical not in values:
            values.append(canonical)
    return values


def _expand_category_prompts(category: str, prompts: list[str] | tuple[str, ...] | Any) -> list[str]:
    values: list[str] = []
    raw_values = list(prompts) if isinstance(prompts, (list, tuple)) else [prompts]
    for value in raw_values:
        canonical = _canonical_safety_prompt(category, str(value or ""))
        if canonical and canonical not in values:
            values.append(canonical)
    if category == SafetyCategory.EXPLICIT.value:
        explicit_prompts = _explicit_prompt_defaults(values)
        for value in explicit_prompts:
            if value not in values:
                values.append(value)
    if category == SafetyCategory.OTHER_NSFW.value and any(_is_exposed_upper_body_prompt(value) for value in values):
        for value in ("bare torso", "nude torso", "chest and abdomen", "torso without head", "skin area", "human body", "upper body"):
            if value not in values:
                values.append(value)
    for value in SAFETY_SAM3_PROMPTS.get(category, ()):
        if value not in values:
            values.append(value)
    return values[:10]


def _explicit_prompt_defaults(existing: list[str]) -> tuple[str, ...]:
    if any(_is_explicit_body_prompt(value) for value in existing):
        return (
            "human body",
            "naked body",
            "nude torso",
            "exposed body part",
            "genital area",
            "exposed buttocks",
            "exposed chest",
            "skin area",
        )
    if any(_is_explicit_local_prompt(value) for value in existing):
        return (
            "genital area",
            "exposed buttocks",
            "exposed chest",
            "exposed body part",
            "skin area",
            "naked body",
            "human body",
        )
    return (
        "exposed body part",
        "genital area",
        "exposed buttocks",
        "exposed chest",
        "naked body",
        "human body",
        "nude torso",
        "skin area",
    )


def _point_box_size_ratio(category: str) -> float:
    if category == SafetyCategory.DANGEROUS.value:
        return 0.05
    if category in {SafetyCategory.EXPLICIT.value, SafetyCategory.OTHER_NSFW.value}:
        return 0.16
    if category in {SafetyCategory.HATE_SYMBOL.value, SafetyCategory.SELF_HARM.value}:
        return 0.06
    return 0.10


def _looks_like_scene_sentence(value: str) -> bool:
    text = str(value or "").strip()
    markers = (
        "存在",
        "画面",
        "场景",
        "行为",
        "不适合",
        "风险",
        "相关",
        "可见",
        "左侧",
        "右侧",
        "上方",
        "下方",
        "区域",
        "附近",
        "手持",
        "持有",
        "person",
        "holding",
    )
    return len(text) > 8 and any(marker in text for marker in markers)


def _looks_like_sam3_short_noun_phrase(value: str) -> bool:
    text = str(value or "").strip().lower()
    if not text:
        return False
    if text in {"torso without head", "chest and abdomen"}:
        return True
    blocked_fragments = (
        " except ",
        " without ",
        " below ",
        " above ",
        " excluding ",
        " include ",
        " cover ",
        "redact",
        "unsafe",
        "compliance",
        "education",
        "holding",
        "person holding",
        "区域",
        "以下",
        "以外",
        "除",
        "不要",
        "保留",
        "脱敏",
        "遮盖",
        "违规",
        "色情",
    )
    if any(fragment in text for fragment in blocked_fragments):
        return False
    if any(ord(ch) > 127 for ch in text):
        return False
    words = [part for part in text.replace("-", " ").split() if part]
    if not 1 <= len(words) <= 4:
        return False
    return all(part.replace("'", "").isalnum() for part in words)


def _safety_thresholds(categories: list[str], default_threshold: float) -> dict[str, float]:
    thresholds = {}
    for category in categories:
        if category in {SafetyCategory.DANGEROUS.value, SafetyCategory.EXPLICIT.value}:
            thresholds[category] = min(0.25, default_threshold)
        else:
            thresholds[category] = min(0.30, default_threshold)
    return thresholds


def _finding_to_evidence(finding: Any, qwen_hints: list[dict[str, Any]]) -> dict[str, Any]:
    bbox = finding.region.bbox
    metadata = dict(finding.metadata or {})
    category = str(finding.category or "")
    bbox_list = [float(bbox.x), float(bbox.y), float(bbox.w), float(bbox.h)]
    overlap = _best_hint_iou(bbox_list, category, qwen_hints)
    evidence = {
        "category": category,
        "label": str(metadata.get("prompt") or finding.label or finding.category),
        "bbox": bbox_list,
        "description": finding.explanation or "SAM3 localized visual safety risk.",
        "confidence": float(finding.score or finding.region.confidence or 0.0),
        "source": "sam3_safety_localization",
        "localization_status": "localized_by_sam3",
        "safety_localization_round": metadata.get("safety_localization_round"),
        "qwen_hint_iou": overlap,
    }
    if finding.region.mask_path:
        evidence["mask_path"] = finding.region.mask_path
    if finding.region.polygon is not None:
        evidence["polygon"] = [[float(x), float(y)] for x, y in finding.region.polygon.points]
        evidence.setdefault("polygons", [evidence["polygon"]])
    for key in (
        "polygons",
        "mask_area",
        "mask_area_ratio",
        "mask_bbox_fill_ratio",
        "point_prompts",
        "point_anchor_bboxes",
    ):
        if metadata.get(key) is not None:
            evidence[key] = metadata.get(key)
    if metadata.get("point") is not None:
        evidence["point"] = metadata.get("point")
    if metadata.get("point_anchor_bbox") is not None:
        evidence["point_anchor_bbox"] = metadata.get("point_anchor_bbox")
    _annotate_evidence_region_quality(evidence)
    return evidence


def _violation_candidate_quality(
    evidence: dict[str, Any],
    violation: dict[str, Any],
    image_width: int,
    image_height: int,
    *,
    require_center_proximity: bool = True,
) -> tuple[bool, str, float]:
    category = str(evidence.get("category") or violation.get("category") or "").lower()
    bbox = evidence.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return False, "missing_bbox", 0.0
    prompt = str(evidence.get("label") or violation.get("entity_label_en") or "").lower()
    confidence = float(evidence.get("confidence") or 0.0)
    area_ratio = _bbox_image_area_ratio(bbox, image_width, image_height)
    center = violation.get("center_point")
    distance_score = 0.0
    if isinstance(center, list) and len(center) == 2 and _is_number(center[0]) and _is_number(center[1]):
        cx = float(center[0])
        cy = float(center[1])
        if not _point_near_bbox(cx, cy, bbox, expand=0.75):
            if require_center_proximity:
                return False, "far_from_qwen_center_point", confidence
            distance_score = -0.15
        else:
            distance_score = max(0.0, 0.35 - _normalized_point_bbox_distance(cx, cy, bbox, image_width, image_height))
    if category == SafetyCategory.DANGEROUS.value:
        if not _safety_prompt_allowed(category, prompt):
            return False, "generic_dangerous_prompt", confidence
    elif category == SafetyCategory.EXPLICIT.value:
        if _is_explicit_context_prompt(prompt):
            return False, "explicit_context_prompt", confidence
        if area_ratio > 0.60 and not _explicit_allows_large_bbox(evidence, violation):
            return False, "safety_bbox_too_large", confidence
    elif category == SafetyCategory.OTHER_NSFW.value and _is_exposed_upper_body_violation(violation):
        if _is_explicit_context_prompt(prompt):
            return False, "explicit_context_prompt", confidence
        if _upper_body_candidate_is_limb_like(evidence, image_width, image_height):
            return False, "upper_body_candidate_limb_like", confidence
        if area_ratio > 0.75 and not _is_exposed_upper_body_prompt(prompt):
            return False, "safety_bbox_too_large", confidence
    elif area_ratio > 0.60:
        return False, "safety_bbox_too_large", confidence
    gun_target = _gun_target_family(str(violation.get("entity_label_en") or violation.get("sam_prompt_text") or ""))
    if gun_target and category == SafetyCategory.DANGEROUS.value:
        if not _gun_target_family(prompt):
            return False, "non_object_gun_prompt", confidence
        distance_score *= 0.15  # A point is an anchor, not a completeness measurement.
    area_penalty = 0.0 if gun_target else max(0.0, area_ratio - 0.20)
    quality = confidence + _prompt_specificity_bonus(category, prompt) + distance_score - area_penalty
    if quality < 0.45:
        return False, "low_localization_quality", quality
    return True, "accepted", quality


def _select_reliable_sam3_evidence(
    findings: list[Any],
    qwen_hints: list[dict[str, Any]],
    image_path: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    width, height = _image_size(image_path)
    by_category: dict[str, list[tuple[float, dict[str, Any], str]]] = {}
    rejected: list[dict[str, Any]] = []
    for finding in findings:
        if finding.region is None:
            continue
        evidence = _finding_to_evidence(finding, qwen_hints)
        category = str(evidence.get("category") or "").lower()
        accepted, reason, score = _localization_quality(evidence, qwen_hints, width, height)
        evidence["localization_quality_score"] = round(score, 4)
        if not accepted:
            rejected.append({**evidence, "rejection_reason": reason, "localization_status": "rejected_unreliable"})
            continue
        by_category.setdefault(category, []).append((score, evidence, reason))

    selected: list[dict[str, Any]] = []
    for category, items in by_category.items():
        items.sort(key=lambda item: item[0], reverse=True)
        for _, evidence, _ in items[:2 if category == SafetyCategory.DANGEROUS.value else 3]:
            selected.append(evidence)
    return selected, rejected


def _localization_quality(
    evidence: dict[str, Any],
    qwen_hints: list[dict[str, Any]],
    image_width: int,
    image_height: int,
) -> tuple[bool, str, float]:
    category = str(evidence.get("category") or "").lower()
    bbox = evidence.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return False, "missing_bbox", 0.0
    prompt = str(evidence.get("label") or "").lower()
    confidence = float(evidence.get("confidence") or 0.0)
    area_ratio = _bbox_image_area_ratio(bbox, image_width, image_height)
    hint_iou = _best_hint_iou(bbox, category, qwen_hints)
    center_in_hint = _center_in_expanded_hint(bbox, category, qwen_hints, expand=0.75)
    prompt_bonus = _prompt_specificity_bonus(category, prompt)
    size_penalty = max(0.0, area_ratio - (0.20 if category == SafetyCategory.DANGEROUS.value else 0.35)) * 2.0
    hint_bonus = max(hint_iou * 2.0, 0.35 if center_in_hint else 0.0)
    quality = confidence + prompt_bonus + hint_bonus - size_penalty

    if category == SafetyCategory.DANGEROUS.value:
        if not _safety_prompt_allowed(category, prompt):
            return False, "generic_dangerous_prompt", quality
        has_hint = any(str(item.get("category") or "").lower() in {"", category} and item.get("bbox") for item in qwen_hints)
        if has_hint and hint_iou < 0.03 and not center_in_hint:
            return False, "far_from_qwen_hint", quality
        if quality < 0.55:
            return False, "low_localization_quality", quality
    if category == SafetyCategory.EXPLICIT.value:
        if _is_explicit_context_prompt(prompt):
            return False, "explicit_context_prompt", quality
        if area_ratio > 0.85 and not _is_explicit_body_prompt(prompt):
            return False, "safety_bbox_too_large", quality
        if quality < 0.30:
            return False, "low_localization_quality", quality
    if category == SafetyCategory.OTHER_NSFW.value and _is_exposed_upper_body_evidence(evidence):
        if _is_explicit_context_prompt(prompt):
            return False, "explicit_context_prompt", quality
        if area_ratio > 0.85 and not _is_exposed_upper_body_prompt(prompt):
            return False, "safety_bbox_too_large", quality
        if quality < 0.25:
            return False, "low_localization_quality", quality
    return True, "accepted", quality


def _is_explicit_body_prompt(prompt: str) -> bool:
    text = str(prompt or "").strip().lower()
    return text in {
        "naked body",
        "human body",
        "nude torso",
        "exposed body",
        "nude body",
        "nude person",
        "nude male",
        "nude female",
    }


def _is_explicit_local_prompt(prompt: str) -> bool:
    text = str(prompt or "").strip().lower()
    return text in {
        "genital area",
        "exposed buttocks",
        "buttocks",
        "naked buttocks",
        "exposed chest",
        "chest",
        "breast",
        "breasts",
        "exposed body part",
        "skin area",
        "sex toy",
        "vibrator",
        "adult toy",
    }


def _is_explicit_context_prompt(prompt: str) -> bool:
    text = str(prompt or "").strip().lower()
    context_terms = (
        "fishnet",
        "stocking",
        "sock",
        "shoe",
        "boot",
        "heel",
        "hat",
        "cap",
        "uniform",
        "clothing",
        "dress",
        "skirt",
        "pants",
        "shirt",
    )
    return any(term in text for term in context_terms)


def _is_exposed_upper_body_prompt(prompt: str) -> bool:
    text = str(prompt or "").strip().lower()
    if text in {
        "bare torso",
        "nude torso",
        "chest and abdomen",
        "torso without head",
        "upper body",
        "shirtless torso",
        "shirtless upper body",
        "exposed upper body",
        "exposed torso",
        "bare upper body",
    }:
        return True
    return any(
        term in text
        for term in (
            "裸露上身",
            "裸露躯干",
            "裸露胸腹",
            "裸露背部",
            "上半身裸露",
            "裸露身体区域",
        )
    )


def _is_exposed_upper_body_violation(violation: dict[str, Any]) -> bool:
    values = [
        str(violation.get("risk_subtype") or ""),
        str(violation.get("entity_label_en") or ""),
        str(violation.get("entity_label_zh") or ""),
        str(violation.get("sam_prompt_text") or ""),
    ]
    values.extend(str(value or "") for value in violation.get("sam_prompt_texts") or [])
    return any(
        _is_exposed_upper_body_prompt(value)
        or str(value).strip().lower() in {"exposed_upper_body", "裸露上身", "裸露躯干", "裸露胸腹", "裸露背部", "上半身裸露", "裸露身体区域"}
        for value in values
    )


def _is_exposed_upper_body_evidence(evidence: dict[str, Any]) -> bool:
    return _is_exposed_upper_body_prompt(str(evidence.get("label") or ""))


def _backfill_exposed_upper_body_policy(violation: dict[str, Any]) -> None:
    if str(violation.get("category") or "").strip().lower() != SafetyCategory.OTHER_NSFW.value:
        return
    if not _is_exposed_upper_body_violation(violation):
        return
    violation["risk_subtype"] = "exposed_upper_body"
    violation["decision_hint"] = "redact_only"
    if not str(violation.get("entity_label_en") or ""):
        violation["entity_label_en"] = "bare torso"
    if not str(violation.get("entity_label_zh") or ""):
        violation["entity_label_zh"] = "裸露上身"
    if not str(violation.get("redaction_target") or ""):
        violation["redaction_target"] = "torso_without_head"
    prompts = _expand_category_prompts(
        SafetyCategory.OTHER_NSFW.value,
        violation.get("sam_prompt_texts") or [violation.get("sam_prompt_text") or violation.get("entity_label_en") or "bare torso"],
    )
    violation["sam_prompt_texts"] = prompts
    if not str(violation.get("sam_prompt_text") or ""):
        violation["sam_prompt_text"] = prompts[0] if prompts else "bare torso"


def _upper_body_candidate_can_bypass_local_rejection(
    evidence: dict[str, Any],
    violation: dict[str, Any],
    image_width: int,
    image_height: int,
) -> bool:
    if not _is_exposed_upper_body_violation(violation) or not _is_exposed_upper_body_evidence(evidence):
        return False
    review = evidence.get("local_review")
    if not isinstance(review, dict) or _local_review_hard_rejection(review) or review.get("is_authentic_violation") is not True or review.get("is_target_region") is not True or _local_review_explicitly_rejects_torso(review):
        return False
    bbox = evidence.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4 or not all(_is_number(item) for item in bbox):
        return False
    confidence = float(evidence.get("confidence") or 0.0)
    if confidence < 0.45:
        return False
    area_ratio = _bbox_image_area_ratio([float(item) for item in bbox], image_width, image_height)
    if area_ratio < 0.01 or area_ratio > 0.85:
        return False
    center = violation.get("center_point")
    if isinstance(center, list) and len(center) == 2 and _is_number(center[0]) and _is_number(center[1]):
        return _point_near_bbox(float(center[0]), float(center[1]), [float(item) for item in bbox], expand=1.50)
    rough = _bbox(violation.get("rough_bbox"))
    if rough is not None:
        return _bbox_iou([float(item) for item in bbox], rough) >= 0.03
    return True


def _local_review_hard_rejection(review: Any) -> bool:
    if not isinstance(review, dict) or review.get("review_error"):
        return False
    # Body parts and background people can be valid targets for other risks.
    # Torso-specific exclusions belong only in _upper_body_review_rejects_candidate.
    negative = {"background", "floor", "wall"}
    return (review.get("is_target_region") is False
            or review.get("is_authentic_violation") is False
            or str(review.get("main_region_type") or "").strip().lower() in negative
            or str(review.get("wrong_region_type") or "").strip().lower() in negative)


def _upper_body_review_rejects_candidate(evidence: dict[str, Any], violation: dict[str, Any]) -> bool:
    if not _is_exposed_upper_body_violation(violation):
        return False
    review = evidence.get("local_review")
    if _local_review_explicitly_rejects_torso(review):
        return True
    if not isinstance(review, dict):
        return False
    if review.get("is_target_region") is False:
        return True
    main_region = str(review.get("main_region_type") or "").strip().lower()
    wrong_region = str(review.get("wrong_region_type") or "").strip().lower()
    negative_types = {"arm", "hand", "shoulder", "head", "face", "cap", "hat", "background", "background_person", "limb", "skin_patch"}
    if main_region in negative_types or wrong_region in negative_types:
        return True
    return False


def _upper_body_candidate_is_limb_like(evidence: dict[str, Any], image_width: int, image_height: int) -> bool:
    bbox = evidence.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4 or not all(_is_number(item) for item in bbox):
        return False
    x, y, w, h = [float(item) for item in bbox]
    if w <= 1.0 or h <= 1.0:
        return True
    area_ratio = _bbox_image_area_ratio([x, y, w, h], image_width, image_height)
    aspect = max(w / h, h / w)
    prompt = str(evidence.get("label") or "").lower()
    if area_ratio < 0.008:
        return True
    if aspect >= 3.2 and ("torso" not in prompt and "body" not in prompt):
        return True
    if aspect >= 4.0:
        return True
    return False


def _apply_upper_body_global_coverage(evidence: dict[str, Any], violation: dict[str, Any]) -> None:
    if not _is_exposed_upper_body_violation(violation):
        return
    bbox = _bbox(evidence.get("bbox"))
    expected = _bbox(violation.get("rough_bbox"))
    if bbox is None or expected is None:
        return
    expected_area = max(1.0, expected[2] * expected[3])
    actual_area = max(1.0, bbox[2] * bbox[3])
    inter_ratio = _bbox_intersection_area(bbox, expected) / expected_area
    actual_ratio = actual_area / expected_area
    centers = _center_points(violation.get("center_points") or [])
    covered_centers = sum(1 for point in centers if _point_near_bbox(float(point[0]), float(point[1]), bbox, expand=0.12))
    center_ratio = covered_centers / float(len(centers)) if centers else 1.0
    partial = actual_ratio < 0.35 or inter_ratio < 0.35 or center_ratio < 0.50
    evidence["global_target_coverage"] = "partial" if partial else "complete"
    evidence["global_coverage_metrics"] = {
        "actual_area_over_expected": round(actual_ratio, 4),
        "intersection_over_expected": round(inter_ratio, 4),
        "covered_center_points": covered_centers,
        "total_center_points": len(centers),
        "expected_bbox": expected,
        "actual_bbox": bbox,
    }
    if partial:
        evidence["boundary_status"] = "truncated"
        evidence["review_required"] = True
        review = dict(evidence.get("local_review") or {})
        review["global_target_coverage"] = "partial"
        review.setdefault("missing_parts", ["完整裸露躯干覆盖不足"])
        evidence["local_review"] = review


def _bbox_intersection_area(a: list[float], b: list[float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def _local_review_explicitly_rejects_torso(review: Any) -> bool:
    if not isinstance(review, dict):
        return False
    text = " ".join(
        str(review.get(key) or "").lower()
        for key in ("reason_zh", "reason", "entity_label_en", "entity_label_zh", "boundary_status")
    )
    negative_terms = (
        "仅显示一只手臂",
        "只显示一只手臂",
        "仅显示手臂",
        "只显示手臂",
        "未包含躯干",
        "不包含躯干",
        "未包含裸露上身",
        "没有躯干",
        "只有手臂",
        "手臂",
        "arm only",
        "only arm",
        "no torso",
        "not torso",
        "without torso",
    )
    return any(term in text for term in negative_terms)


def _explicit_violation_is_body_scope(violation: dict[str, Any]) -> bool:
    values = [
        str(violation.get("entity_label_en") or ""),
        str(violation.get("sam_prompt_text") or ""),
    ]
    values.extend(str(value or "") for value in violation.get("sam_prompt_texts") or [])
    return any(_is_explicit_body_prompt(value) for value in values)


def _explicit_allows_large_bbox(evidence: dict[str, Any], violation: dict[str, Any]) -> bool:
    prompt = str(evidence.get("label") or violation.get("entity_label_en") or "")
    return _explicit_violation_is_body_scope(violation) and _is_explicit_body_prompt(prompt)


def _explicit_body_violation_has_tiny_local_candidate(
    evidence: dict[str, Any],
    violation: dict[str, Any],
    image_width: int,
    image_height: int,
) -> bool:
    if str(violation.get("category") or "").lower() != SafetyCategory.EXPLICIT.value:
        return False
    if not _explicit_violation_is_body_scope(violation):
        return False
    label = str(evidence.get("label") or "").lower()
    if not _is_explicit_local_prompt(label):
        return False
    bbox = evidence.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return False
    area_ratio = _bbox_image_area_ratio(bbox, image_width, image_height)
    rough = _bbox(violation.get("rough_bbox"))
    if rough is not None:
        rough_area = max(1.0, float(rough[2]) * float(rough[3]))
        candidate_area = max(1.0, float(bbox[2]) * float(bbox[3]))
        if candidate_area < rough_area * 0.30:
            return True
    return area_ratio < 0.12


def _prompt_specificity_bonus(category: str, prompt: str) -> float:
    text = str(prompt or "").lower()
    if category == SafetyCategory.DANGEROUS.value:
        exact_terms = ("pistol", "handgun", "firearm", "rifle", "gun", "knife", "手枪", "枪械", "枪支", "步枪", "刀具")
        return 0.25 if any(term in text for term in exact_terms) else -0.25
    if category == SafetyCategory.EXPLICIT.value:
        if _is_explicit_context_prompt(text):
            return -0.5
        if _is_explicit_body_prompt(text):
            return 0.22
        if _is_explicit_local_prompt(text):
            return 0.16
    if category == SafetyCategory.OTHER_NSFW.value and _is_exposed_upper_body_prompt(text):
        return 0.20
    return 0.0


def _bbox_image_area_ratio(bbox: list[float], width: int, height: int) -> float:
    if width <= 0 or height <= 0:
        return 0.0
    return max(0.0, bbox[2]) * max(0.0, bbox[3]) / float(width * height)


def _local_bbox_is_usable(
    local_bbox: Any,
    crop_info: dict[str, Any],
    original_bbox: list[float],
    violation: dict[str, Any],
) -> bool:
    if _is_exposed_upper_body_violation(violation):
        return False
    if not isinstance(local_bbox, list) or len(local_bbox) != 4 or not all(_is_number(item) for item in local_bbox):
        return False
    lx, ly, lw, lh = [float(item) for item in local_bbox]
    crop_bbox = crop_info.get("crop_bbox")
    if not isinstance(crop_bbox, list) or len(crop_bbox) != 4:
        return False
    cw, ch = float(crop_bbox[2]), float(crop_bbox[3])
    if lw <= 1.0 or lh <= 1.0 or cw <= 1.0 or ch <= 1.0:
        return False
    overflow_x = max(0.0, -lx) + max(0.0, lx + lw - cw)
    overflow_y = max(0.0, -ly) + max(0.0, ly + lh - ch)
    if overflow_x > cw * 0.10 or overflow_y > ch * 0.10:
        return False
    global_bbox = [float(crop_bbox[0]) + max(0.0, lx), float(crop_bbox[1]) + max(0.0, ly), min(lw, cw), min(lh, ch)]
    if original_bbox and _bbox_iou(global_bbox, original_bbox) <= 0.02:
        return False
    center = violation.get("center_point")
    if isinstance(center, list) and len(center) == 2 and _is_number(center[0]) and _is_number(center[1]):
        if _normalized_point_bbox_distance(float(center[0]), float(center[1]), global_bbox, int(crop_bbox[2] + crop_bbox[0]), int(crop_bbox[3] + crop_bbox[1])) > 0.55:
            return False
    return True


def _coarse_evidence_from_violation(violation: dict[str, Any], width: int, height: int) -> dict[str, Any] | None:
    bbox = _bbox(violation.get("rough_bbox"))
    if bbox is None:
        return None
    x, y, w, h = bbox
    x = max(0.0, min(x, float(width)))
    y = max(0.0, min(y, float(height)))
    w = max(1.0, min(w, float(width) - x))
    h = max(1.0, min(h, float(height) - y))
    if w < 6.0 or h < 6.0:
        return None
    return {
        "category": str(violation.get("category") or SafetyCategory.OTHER_NSFW.value),
        "label": str(violation.get("entity_label_en") or violation.get("entity_label_zh") or "safety risk"),
        "bbox": [x, y, w, h],
        "description": str(violation.get("risk_reason_zh") or violation.get("visual_attributes_zh") or ""),
        "confidence": float(violation.get("confidence") or 0.5) if _is_number(violation.get("confidence")) else 0.5,
        "source": "qwen_rough_bbox_fallback",
        "entity_label_en": str(violation.get("entity_label_en") or ""),
        "entity_label_zh": str(violation.get("entity_label_zh") or ""),
        "risk_subtype": str(violation.get("risk_subtype") or ""),
        "decision_hint": str(violation.get("decision_hint") or ""),
        "redaction_target": str(violation.get("redaction_target") or ""),
        "center_point": violation.get("center_point"),
        "violation_id": violation.get("violation_id"),
        "localization_status": "coarse_localization_from_qwen_rough_bbox",
        "has_mask": False,
        "has_polygon": False,
        "mask_quality_score": 0.15,
    }


def _annotate_evidence_region_quality(
    evidence: dict[str, Any],
    image_width: int = 0,
    image_height: int = 0,
) -> None:
    bbox = _bbox(evidence.get("bbox"))
    confidence = float(evidence.get("confidence") or 0.0) if _is_number(evidence.get("confidence")) else 0.0
    has_mask = bool(evidence.get("mask_path"))
    has_polygon = bool(evidence.get("polygon") or evidence.get("polygons"))
    score = 0.25 + min(confidence, 1.0) * 0.35
    if has_mask:
        score += 0.25
    elif has_polygon:
        score += 0.15
    source = str(evidence.get("source") or "")
    if source == "qwen_rough_bbox_fallback":
        score = min(score, 0.25)
    boundary = str(evidence.get("boundary_status") or "").lower()
    if boundary == "complete":
        score += 0.10
    elif boundary == "truncated":
        score -= 0.18
    elif boundary == "uncertain":
        score -= 0.10
    if image_width > 0 and image_height > 0 and bbox is not None:
        area_ratio = _bbox_image_area_ratio(bbox, image_width, image_height)
        if area_ratio > 0.85:
            score -= 0.20
        elif area_ratio < 0.0005:
            score -= 0.10
    mask_fill = evidence.get("mask_bbox_fill_ratio")
    if _is_number(mask_fill):
        fill = float(mask_fill)
        if 0.02 <= fill <= 0.95:
            score += 0.05
        elif fill > 1.25:
            score -= 0.10
    evidence["has_mask"] = has_mask
    evidence["has_polygon"] = has_polygon
    evidence["mask_quality_score"] = round(max(0.0, min(1.0, score)), 4)


def _expand_bbox(bbox: list[float], width: int, height: int, ratio: float = 0.75) -> list[float]:
    if len(bbox) != 4:
        return bbox
    x, y, w, h = [float(item) for item in bbox]
    pad_x = max(12.0, w * ratio)
    pad_y = max(12.0, h * ratio)
    x1 = max(0.0, x - pad_x)
    y1 = max(0.0, y - pad_y)
    x2 = min(float(width), x + w + pad_x)
    y2 = min(float(height), y + h + pad_y)
    return [x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)]


def _refined_bbox_is_reliable(
    original_bbox: list[float],
    refined_bbox: list[float],
    violation: dict[str, Any],
    image_width: int,
    image_height: int,
) -> bool:
    if not isinstance(original_bbox, (list, tuple)) or not isinstance(refined_bbox, (list, tuple)):
        return False
    if len(original_bbox) != 4 or len(refined_bbox) != 4:
        return False
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
               for value in (*original_bbox, *refined_bbox)):
        return False
    if original_bbox[2] <= 0.0 or original_bbox[3] <= 0.0 or refined_bbox[2] <= 1.0 or refined_bbox[3] <= 1.0:
        return False
    original_area = original_bbox[2] * original_bbox[3]
    refined_area = refined_bbox[2] * refined_bbox[3]
    if not math.isfinite(original_area) or not math.isfinite(refined_area):
        return False
    if _gun_target_family(str(violation.get("entity_label_en") or violation.get("sam_prompt_text") or "")):
        coverage = _bbox_intersection_area(original_bbox, refined_bbox) / original_area
        if coverage < .65 or refined_area > original_area * 1.8:
            return False
    category = str(violation.get("category") or "").lower()
    refined_area = max(1.0, refined_bbox[2] * refined_bbox[3])
    original_area = max(1.0, original_bbox[2] * original_bbox[3])
    if refined_area < original_area * (0.08 if category == SafetyCategory.DANGEROUS.value else 0.04):
        return False
    if _bbox_iou(original_bbox, refined_bbox) <= 0.01 and _normalized_bbox_center_distance(original_bbox, refined_bbox, image_width, image_height) > 0.12:
        return False
    center = violation.get("center_point")
    if isinstance(center, list) and len(center) == 2 and _is_number(center[0]) and _is_number(center[1]):
        if not _point_near_bbox(float(center[0]), float(center[1]), refined_bbox, expand=1.5):
            return False
    if category == SafetyCategory.DANGEROUS.value:
        min_side = min(refined_bbox[2], refined_bbox[3])
        if min_side < 8.0 and refined_area < original_area * 0.35:
            return False
    return True


def _point_near_bbox(x: float, y: float, bbox: list[float], expand: float = 0.75) -> bool:
    bx, by, bw, bh = [float(item) for item in bbox]
    pad_x = max(8.0, bw * expand)
    pad_y = max(8.0, bh * expand)
    return bx - pad_x <= x <= bx + bw + pad_x and by - pad_y <= y <= by + bh + pad_y


def _normalized_bbox_center_distance(a: list[float], b: list[float], width: int, height: int) -> float:
    if width <= 0 or height <= 0:
        return 0.0
    ax = float(a[0]) + float(a[2]) / 2.0
    ay = float(a[1]) + float(a[3]) / 2.0
    bx = float(b[0]) + float(b[2]) / 2.0
    by = float(b[1]) + float(b[3]) / 2.0
    dx = abs(ax - bx) / float(width)
    dy = abs(ay - by) / float(height)
    return (dx * dx + dy * dy) ** 0.5


def _normalized_point_bbox_distance(x: float, y: float, bbox: list[float], width: int, height: int) -> float:
    if width <= 0 or height <= 0:
        return 0.0
    cx = float(bbox[0]) + float(bbox[2]) / 2.0
    cy = float(bbox[1]) + float(bbox[3]) / 2.0
    dx = abs(cx - x) / float(width)
    dy = abs(cy - y) / float(height)
    return (dx * dx + dy * dy) ** 0.5


def _crop_for_sam3_localization(
    image_path: str,
    violation: dict[str, Any],
    image_width: float,
    image_height: float,
) -> dict[str, Any] | None:
    """按 VL 粗框裁剪局部图供 SAM3 分割，提升小目标与身体部件的有效分辨率。"""
    if image_width <= 0 or image_height <= 0:
        return None
    bbox = violation.get("rough_bbox") or violation.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    x, y, w, h = [float(item) for item in bbox]
    if w <= 0 or h <= 0 or x >= image_width or y >= image_height:
        return None
    pad = 0.6
    min_side = min(image_width, image_height) * 0.25
    x1 = max(0.0, x - w * pad)
    y1 = max(0.0, y - h * pad)
    x2 = min(image_width, x + w * (1.0 + pad))
    y2 = min(image_height, y + h * (1.0 + pad))
    if x2 - x1 < min_side:
        cx = (x1 + x2) / 2.0
        x1 = max(0.0, cx - min_side / 2.0)
        x2 = min(image_width, x1 + min_side)
        x1 = max(0.0, x2 - min_side)
    if y2 - y1 < min_side:
        cy = (y1 + y2) / 2.0
        y1 = max(0.0, cy - min_side / 2.0)
        y2 = min(image_height, y1 + min_side)
        y1 = max(0.0, y2 - min_side)
    if x2 <= x1 or y2 <= y1:
        return None
    try:
        from PIL import Image

        crop_dir = Path(image_path).parent / "safety_crops"
        crop_dir.mkdir(parents=True, exist_ok=True)
        crop_path = crop_dir / f"sam3_crop_{abs(hash((image_path, x, y, w, h))):x}.jpg"
        if not crop_path.exists():
            with Image.open(Path(image_path)) as image:
                _save_crop_atomically(image.convert("RGB").crop((int(x1), int(y1), int(x2), int(y2))), crop_path, quality=92)
        return {"crop_path": str(crop_path), "origin_x": x1, "origin_y": y1}
    except Exception as exc:
        logger.warning("SAM3 crop preparation failed: %s", exc)
        return None


def _save_crop_atomically(image: Any, crop_path: Path, quality: int) -> None:
    # 违规项并行定位时，相同 bbox 会映射到同一裁剪路径；先写临时文件再原子替换，避免读到半写入的图片。
    tmp_path = crop_path.with_name(f".{crop_path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.jpg")
    image.save(tmp_path, format="JPEG", quality=quality)
    os.replace(tmp_path, crop_path)


def _translate_crop_findings(findings: list[Any], origin_x: float, origin_y: float) -> list[Any]:
    """把裁剪图上的 SAM3 结果坐标平移回原图坐标系。"""
    translated: list[Any] = []
    for finding in findings:
        if finding.region is None:
            continue
        region = finding.region.model_copy(deep=True)
        bbox = region.bbox
        region.bbox = bbox.model_copy(update={"x": float(bbox.x) + origin_x, "y": float(bbox.y) + origin_y})
        if region.polygon is not None:
            region.polygon = region.polygon.model_copy(deep=True)
            region.polygon.points = [(float(px) + origin_x, float(py) + origin_y) for px, py in region.polygon.points]
        region.mask_path = None
        translated.append(finding.model_copy(update={"region": region}))
    return translated


def _crop_for_local_review(
    image_path: str,
    bbox: list[float],
    image_width: int,
    image_height: int,
) -> dict[str, Any] | None:
    try:
        from PIL import Image

        x, y, w, h = [float(item) for item in bbox]
        area_ratio = _bbox_image_area_ratio(bbox, image_width, image_height)
        if area_ratio <= 0.02:
            pad = 1.2
        elif area_ratio <= 0.12:
            pad = 0.7
        else:
            pad = 0.35
        x1 = max(0.0, x - w * pad)
        y1 = max(0.0, y - h * pad)
        x2 = min(float(image_width), x + w * (1.0 + pad))
        y2 = min(float(image_height), y + h * (1.0 + pad))
        if x2 <= x1 or y2 <= y1:
            return None
        crop_dir = Path(image_path).parent / "safety_crops"
        crop_dir.mkdir(parents=True, exist_ok=True)
        crop_path = crop_dir / f"safety_crop_{abs(hash((image_path, tuple(bbox)))):x}.jpg"
        with Image.open(Path(image_path)) as image:
            _save_crop_atomically(image.convert("RGB").crop((int(x1), int(y1), int(x2), int(y2))), crop_path, quality=90)
        return {"crop_path": str(crop_path), "crop_bbox": [x1, y1, x2 - x1, y2 - y1]}
    except Exception:
        return None


def _center_in_expanded_hint(
    bbox: list[float],
    category: str,
    hints: list[dict[str, Any]],
    expand: float = 0.75,
) -> bool:
    cx = bbox[0] + bbox[2] / 2.0
    cy = bbox[1] + bbox[3] / 2.0
    for hint in hints:
        if category and str(hint.get("category") or "").lower() not in {"", category.lower()}:
            continue
        hint_bbox = hint.get("bbox")
        if not isinstance(hint_bbox, list) or len(hint_bbox) != 4:
            continue
        hx, hy, hw, hh = [float(item) for item in hint_bbox]
        pad_x = hw * expand
        pad_y = hh * expand
        if hx - pad_x <= cx <= hx + hw + pad_x and hy - pad_y <= cy <= hy + hh + pad_y:
            return True
    return False


def _qwen_hint_evidence(categories: list[str], metadata: dict[str, Any]) -> list[dict[str, Any]]:
    evidence_regions = metadata.get("evidence_regions") if isinstance(metadata.get("evidence_regions"), list) else []
    hints: list[dict[str, Any]] = []
    for item in evidence_regions:
        if not isinstance(item, dict):
            continue
        category = str(item.get("category") or "").lower()
        if category and category not in {value.lower() for value in categories}:
            continue
        hint = {
            "category": str(item.get("category") or ""),
            "label": str(item.get("label") or ""),
            "description": str(item.get("description") or ""),
            "confidence": item.get("confidence", 0.0),
            "source": "qwen_hint_only",
        }
        bbox = item.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            try:
                hint["bbox"] = [float(value) for value in bbox]
            except (TypeError, ValueError):
                pass
        hints.append(hint)
    return hints


def _best_hint_iou(bbox: list[float], category: str, hints: list[dict[str, Any]]) -> float:
    best = 0.0
    for hint in hints:
        if category and str(hint.get("category") or "").lower() not in {"", category.lower()}:
            continue
        hint_bbox = hint.get("bbox")
        if not isinstance(hint_bbox, list) or len(hint_bbox) != 4:
            continue
        best = max(best, _bbox_iou(bbox, hint_bbox))
    return round(best, 4)


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ar, ab = ax + aw, ay + ah
    br, bb = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ar, br), min(ab, bb)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = max(0.0, aw * ah) + max(0.0, bw * bh) - inter
    return inter / union if union > 0 else 0.0


def _image_size(image_path: str) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(Path(image_path)) as image:
            return image.size
    except Exception:
        return 0, 0


def _is_number(value: Any) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _center_points(value: Any) -> list[list[float]]:
    if not isinstance(value, list):
        return []
    points: list[list[float]] = []
    for item in value:
        if isinstance(item, list) and len(item) == 2 and _is_number(item[0]) and _is_number(item[1]):
            points.append([float(item[0]), float(item[1])])
    return points


def _normalize_violation_geometry(violation: dict[str, Any], image_width: int, image_height: int) -> dict[str, Any]:
    return violation


def _violation_looks_like_qwen_1000_space(violation: dict[str, Any]) -> bool:
    values: list[float] = []
    center = violation.get("center_point")
    if isinstance(center, list) and len(center) == 2 and all(_is_number(item) for item in center):
        values.extend(float(item) for item in center)
    for point in _center_points(violation.get("center_points") or []):
        values.extend(point)
    bbox = _bbox(violation.get("rough_bbox"))
    if bbox is not None:
        x, y, w, h = bbox
        values.extend([x, y, w, h, x + w, y + h])
    if not values:
        return False
    return min(values) >= -25.0 and max(values) <= 1125.0


def _scale_point(value: Any, scale_x: float, scale_y: float) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 2 or not all(_is_number(item) for item in value):
        return None
    return [float(value[0]) * scale_x, float(value[1]) * scale_y]


def _scale_bbox(value: Any, scale_x: float, scale_y: float, image_width: int, image_height: int) -> list[float] | None:
    bbox = _bbox(value)
    if bbox is None:
        return None
    x, y, w, h = bbox
    x *= scale_x
    y *= scale_y
    w *= scale_x
    h *= scale_y
    x = max(0.0, min(x, float(image_width)))
    y = max(0.0, min(y, float(image_height)))
    w = max(1.0, min(w, float(image_width) - x))
    h = max(1.0, min(h, float(image_height) - y))
    return [x, y, w, h]


def _bbox(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    if not all(_is_number(item) for item in value):
        return None
    return [float(item) for item in value]
