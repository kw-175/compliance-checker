"""Translate the pure-visual semantic/geometry ledger into existing findings."""
from __future__ import annotations
from copy import deepcopy
from picture.domain.enums import FindingType
from picture.domain.models import BBox, PictureFinding, Polygon, RegionMask
from picture.domain.visual_safety import CONTRACT


def visual_findings(moderation) -> list[PictureFinding]:
    metadata = moderation.metadata or {}
    regions = metadata.get("evidence_regions") or []
    results = []
    target_reviews = {item['violation_id']: bool(item.get('review_required'))
                      for item in metadata.get('localized_violations', [])}
    for check in metadata.get("visual_checks") or []:
        if check["status"] == "clear":
            continue
        related = [item for item in regions if check["id"] in item.get("check_ids", [])]
        present = {target for item in related for target in item.get("source_target_ids", [item.get("violation_id")])}
        missing = [target for target in check.get("target_ids", []) if target not in present]
        entries = related + [{"violation_id": target} for target in missing]
        if not entries:
            entries = [{}]
        for index, evidence in enumerate(entries):
            bbox = evidence.get("bbox")
            accepted = evidence.get("visual_region_accepted") is True
            region = None
            if accepted and isinstance(bbox, list) and len(bbox) == 4:
                region = RegionMask(bbox=BBox(x=bbox[0], y=bbox[1], w=bbox[2], h=bbox[3]),
                    mask_path=evidence.get("mask_path"), confidence=float(evidence.get("confidence") or 0),
                    polygon=Polygon(points=evidence["polygon"]) if evidence.get("polygon") else None)
            required = check["scope"] == "object" or bool(check.get("target_ids"))
            review = (check["status"] != "hit" or (required and region is None)
                      or bool(evidence.get("review_required"))
                      or any(target_reviews.get(target, False) for target in evidence.get(
                          "source_target_ids", [evidence.get("violation_id")])))
            meta = {"visual_safety_contract": CONTRACT, "visual_check": deepcopy(check),
                "visual_check_id": check["id"], "visual_check_status": check["status"],
                "visual_check_scope": check["scope"], "visual_target_id": evidence.get("violation_id", ""),
                "selected_visual_safety_labels": deepcopy(metadata.get("selected_visual_safety_labels", [])),
                "review_required": review, "localization_required": required,
                "localization_status": "localized_by_sam3_mask" if region else "unlocalized" if required else "scene_level",
                "visual_redaction_approved": bool(region and accepted and check["status"] == "hit"),
                "evidence_regions": [deepcopy(evidence)] if evidence else [],
                "decision_hint": check.get("decision_hint", ""), "risk_subtype": check.get("risk_subtype", ""),
                "visual_mask_digest": evidence.get("visual_mask_digest"),
                "visual_source_image_digest": evidence.get("visual_source_image_digest"),
                "visual_region_review": deepcopy(evidence.get("candidate_region_verification", {})),
                "sam3_localization_finalized": True,
                "visual_localization_attempts": deepcopy(metadata.get("visual_localization_audit", {}).get(evidence.get("violation_id"), []))}
            results.append(PictureFinding(finding_id=f"{check['id']}_{evidence.get('violation_id') or 'scene'}_{index}",
                finding_type=FindingType.SAFETY, category=check["category"], label=check["name"],
                score=check["score"], region=region, reason_code=f"{check['id']}_{check['status'].upper()}",
                provider=moderation.provider, explanation=check.get("reason") or check.get("evidence") or "本项未完成审核，需要复核。",
                metadata=meta))
    if metadata.get("visual_contract_errors") and not any(item.metadata["review_required"] for item in results):
        results.append(PictureFinding(finding_id="visual_contract_incomplete", finding_type=FindingType.SAFETY,
            category="other_nsfw", label="视觉审核未完整完成", score=0., reason_code="VISUAL_CHECKS_INCOMPLETE",
            provider=moderation.provider, explanation="视觉审核协议或覆盖不完整，需要复核。",
            metadata={"visual_safety_contract": CONTRACT, "review_required": True, "visual_redaction_approved": False,
                      "visual_contract_errors": deepcopy(metadata["visual_contract_errors"]), "localization_required": False,
                      "localization_status": "scene_level", "sam3_localization_finalized": True}))
    return results
