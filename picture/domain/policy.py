"""
Configurable policy engine for picture compliance decisions.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from picture.domain.ocr_instances import CONTRACT as OCR_INSTANCE_CONTRACT
from picture.domain.enums import DecisionType, FindingType
from picture.domain.exceptions import ConfigurationError
from picture.domain.models import (
    PictureFinding,
    PictureModerationResult,
    PicturePolicyResult,
)
from picture.providers.base import PolicyEngine as PolicyEngineBase

logger = logging.getLogger(__name__)


def delivery_context(options: dict[str, Any]) -> dict[str, Any]:
    """首次检测和人工重绘共用同一份投递边界，备注不能授予原图访问权。"""
    groups = {
        "privacy_operator_ids": "PII", "content_safety_operator_ids": "CSA",
        "visual_safety_operator_ids": "VSA", "visual_sensitive_object_operator_ids": "VPI",
    }
    # 默认综合模式可以省略全选清单。自定义范围只有明确选全四组时才等价于综合检测。
    mode = options.get("picture_mode", "comprehensive")
    complete = {
        key: {f"{prefix}_{n:03d}" for n in range(1, 12)}.issubset(options.get(key) or [])
        for key, prefix in groups.items()
    }
    limited = (
        (mode != "comprehensive" and not (mode == "custom" and all(complete.values())))
        or any(options.get(key) and not full for key, full in complete.items())
        or any(options.get(key) for key in ("disable_ocr", "disable_visual_safety", "disable_visual_sensitive_objects"))
        or any(options.get(key) is False for key in (
            "enable_text_privacy_detection", "enable_text_content_detection",
            "enable_visual_safety_detection", "enable_visual_sensitive_object_detection",
        ))
    )
    restricted = bool(options.get("restricted_dataset_enabled", False))
    return {
        "ordinary_dataset_enabled": bool(options.get("ordinary_dataset_enabled", True)),
        "restricted_dataset_enabled": restricted,
        "restricted_use_case": str(options.get("restricted_use_case") or "").strip() if restricted else "",
        "limited_scope": limited,
        "max_redaction_area_ratio": options.get("max_redaction_area_ratio"),
    }


class ConfigurablePolicyEngine(PolicyEngineBase):
    def __init__(self, config_dir: str | Path) -> None:
        self._config_dir = Path(config_dir)
        self._profiles: dict[str, dict[str, Any]] = {}

    def _load_profile(self, profile_name: str) -> dict[str, Any]:
        if profile_name in self._profiles:
            return self._profiles[profile_name]

        config_path = self._config_dir / f"{profile_name}.yaml"
        if not config_path.exists():
            raise ConfigurationError(
                f"Policy profile '{profile_name}' not found at {config_path}"
            )

        with open(config_path, encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        self._profiles[profile_name] = config
        return config

    def evaluate(
        self,
        findings: list[PictureFinding],
        moderation: PictureModerationResult | None,
        profile: str = "default_cn_enterprise",
        context: dict[str, Any] | None = None,
    ) -> PicturePolicyResult:
        config = self._load_profile(profile)
        policy = config.get("policy", {})
        context = context or {}

        min_score = float(policy.get("min_score_threshold", 0.5))
        safety_drop_categories = set(
            policy.get("safety_drop_categories", ["explicit", "graphic_violence", "self_harm", "other_nsfw"])
        )
        safety_drop_threshold = float(policy.get("safety_drop_threshold", 0.7))
        pii_redact_categories = set(
            policy.get(
                "pii_redact_categories",
                [
                    "person_name",
                    "phone_number",
                    "email",
                    "id_card",
                    "bank_card",
                    "bank_account",
                    "address",
                    "license_plate",
                    "student_id",
                    "date_time",
                    "pii_entity",
                ],
            )
        )
        vision_redact_categories = set(
            policy.get(
                "vision_redact_categories",
                ["face", "id_card", "badge", "qr_code", "barcode", "license_plate", "signature", "stamp"],
            )
        )

        ordinary_enabled = bool(context.get("ordinary_dataset_enabled", True))
        restricted_enabled = bool(context.get("restricted_dataset_enabled", False))
        restricted_use_case = str(context.get("restricted_use_case", "") or "").strip()
        limited_scope = bool(context.get("limited_scope", False))
        education_value_preserved = bool(context.get("education_value_preserved", True))
        executed_steps = list(context.get("executed_steps", []))
        skipped_steps = list(context.get("skipped_steps", []))

        should_drop = False
        needs_redaction = False
        review_required = False
        reason_codes: list[str] = []
        delivery_blockers: list[str] = []

        from picture.domain.visual_safety import CONTRACT as VISUAL_CONTRACT
        visual_metadata = dict(moderation.metadata or {}) if moderation else {}
        scoped_visual = visual_metadata.get("visual_safety_contract") == VISUAL_CONTRACT
        visual_rows = {row["id"]: row for row in visual_metadata.get("visual_checks", [])} if scoped_visual else {}
        for finding in findings:
            meta = finding.metadata or {}
            if meta.get("visual_safety_contract") == VISUAL_CONTRACT:
                row = meta.get("visual_check")
                if isinstance(row, dict) and row.get("id"):
                    visual_rows.setdefault(row["id"], row)
                # Explicit incomplete/localization review is independent of score.
                review_required = review_required or bool(meta.get("review_required") or meta.get("visual_contract_errors"))
        if scoped_visual:
            review_required = review_required or bool(visual_metadata.get("review_required") or visual_metadata.get("visual_contract_errors"))
        for row in visual_rows.values():
            status = row.get("status")
            if status in {"uncertain", "not_evaluated"}:
                review_required = True
                reason_codes.append(row["id"] + "_REVIEW_REQUIRED")
            elif status == "hit":
                reason_codes.append(row["id"] + "_HIT")
                redact_only = row.get("decision_hint") == "redact_only" and row.get("risk_subtype") == "exposed_upper_body" and row["id"] == "VSA_002"
                if redact_only:
                    approved = any((item.metadata or {}).get("visual_check_id") == row["id"]
                        and (item.metadata or {}).get("visual_redaction_approved") for item in findings)
                    needs_redaction = needs_redaction or approved
                    review_required = review_required or not approved
                elif row.get("category") in safety_drop_categories and float(row.get("score") or 0) >= safety_drop_threshold:
                    should_drop = True
                else:
                    review_required = True
        if review_required and (scoped_visual or visual_rows):
            reason_codes.append("VISUAL_REVIEW_REQUIRED")

        if moderation and not moderation.is_safe and not scoped_visual:
            categories = list(moderation.categories) or ["other_nsfw"]
            for category in categories:
                cat_value = getattr(category, "value", str(category))
                score = float(moderation.scores.get(cat_value, 1.0))
                if _moderation_category_is_redact_only(moderation, cat_value):
                    needs_redaction = True
                    reason_codes.append(f"SAFETY_{cat_value.upper()}")
                    continue
                if cat_value in safety_drop_categories and score >= safety_drop_threshold:
                    should_drop = True
                    reason_codes.append(f"SAFETY_{cat_value.upper()}")

        for finding in findings:
            ocr = finding.metadata or {}
            if ocr.get("visual_safety_contract") == VISUAL_CONTRACT:
                continue  # Scoped rows above already own semantics, independent of legacy thresholds.
            if finding.finding_type == FindingType.SAFETY and ocr.get("review_required"):
                review_required = True
            if ocr.get("ocr_contract") == OCR_INSTANCE_CONTRACT:
                action = ocr.get("ocr_action")
                # Mapping/semantic failures are not erased by a separate picture score gate.
                if ocr.get("requires_manual_region_review") or ocr.get("ocr_semantic_review_required") or action in {"review", "unknown"}:
                    review_required = True
                    reason_codes.append("OCR_INSTANCE_REVIEW_REQUIRED")
                if action == "block":
                    should_drop = True
                    reason_codes.append(finding.reason_code or "OCR_TEXT_BLOCK")
                # Another applied operation cannot complete a pending text redaction.
                if action == "redact" and not ocr.get("ocr_redaction_approved"):
                    delivery_blockers.append("OCR_REDACTION_PENDING")
                if ocr.get("ocr_redaction_approved"):
                    needs_redaction = True
                    reason_codes.append(finding.reason_code or "OCR_INSTANCE_REDACTION")
                continue
            if (finding.finding_type == FindingType.VISION_OBJECT and finding.category == "face"
                    and ocr.get("small_face_confirmed")):
                delivery_blockers.append("VISION_SMALL_FACE_REVIEW")
            if finding.score < min_score:
                continue
            if finding.finding_type == FindingType.TEXT_PII:
                if finding.category in pii_redact_categories:
                    needs_redaction = True
                    reason_codes.append(finding.reason_code or f"PII_{finding.category.upper()}")
            elif finding.finding_type == FindingType.VISION_OBJECT:
                if finding.category in vision_redact_categories:
                    if finding.region is None and bool((finding.metadata or {}).get("localization_required", False)):
                        # 未定位的视觉隐私对象无法自动遮蔽：进人工复核（由人框选后脱敏放行），不硬 drop。
                        review_required = True
                        reason_codes.append(finding.reason_code or f"VISION_UNLOCALIZED_{finding.category.upper()}")
                        continue
                    needs_redaction = True
                    reason_codes.append(finding.reason_code or f"VISION_{finding.category.upper()}")
                    if finding.category in {"face", "badge", "signature", "stamp", "qr_code", "barcode"}:
                        review_required = True
            elif finding.finding_type == FindingType.TEXT_CONTENT:
                review_required = True
                reason_codes.append(finding.reason_code or f"TEXT_CONTENT_{finding.category.upper()}")
                if finding.category in {
                    "violence",
                    "sexual_content",
                    "self_harm",
                    "hate_speech",
                    "illegal_instruction",
                    "ocr_extraction_failed",
                }:
                    should_drop = True
            elif finding.finding_type == FindingType.SAFETY:
                redact_only = _finding_is_redact_only(finding)
                review_required = review_required or not redact_only or bool((finding.metadata or {}).get("review_required", False))
                reason_codes.append(finding.reason_code or f"SAFETY_{finding.category.upper()}")
                if redact_only:
                    needs_redaction = True
                    continue
                if finding.category in safety_drop_categories and finding.score >= safety_drop_threshold:
                    should_drop = True

        verification = context.get("redaction_verification") or {}
        if verification.get("residual"):
            delivery_blockers.append("REDACTION_RESIDUAL")
        if verification.get("unverified"):
            delivery_blockers.append("REDACTION_VERIFICATION_INCOMPLETE")
        if context.get("unresolved_objects"):
            delivery_blockers.append("VISION_CHECK_INCOMPLETE")
        if any(item.metadata.get("localization_required") and item.region is None for item in findings):
            delivery_blockers.append("VISION_LOCATION_INCOMPLETE")
        if scoped_visual and (
            visual_metadata.get("visual_contract_errors")
            or any(row.get("status") == "not_evaluated" for row in visual_rows.values())
            or any(target.get("review_required") for target in visual_metadata.get("localized_violations", []))
        ):
            delivery_blockers.append("VISUAL_AUDIT_INCOMPLETE")
        if "OCR_LOCATION_INCOMPLETE" in reason_codes:
            delivery_blockers.append("OCR_LOCATION_INCOMPLETE")
        if delivery_blockers:
            review_required = True
            reason_codes.extend(delivery_blockers)

        unique_reason_codes: list[str] = []
        seen: set[str] = set()
        for code in reason_codes:
            if code not in seen:
                seen.add(code)
                unique_reason_codes.append(code)

        preserved_learning_content = list(context.get("verified_learning_content") or [])
        redacted_identity_content = self._redacted_identity_content(findings)

        decision = DecisionType.PASS_RAW
        dataset_action = "deliver_raw"
        compliance_decision = "pass_raw"
        requires_restricted_dataset = False
        authorization_required = False
        access_control_required = False
        audit_required = False
        restricted_reason = ""
        annotation_guidance = "本次检测范围内未报告风险。使用前请确认检测范围符合数据集要求。"

        if should_drop:
            decision = DecisionType.DROP
            dataset_action = "do_not_deliver"
            compliance_decision = "drop"
            annotation_guidance = "图片包含明显不适合进入普通教育数据集的内容，应阻断或进入人工复核。"
        elif not education_value_preserved:
            decision = DecisionType.DROP
            dataset_action = "do_not_deliver"
            compliance_decision = "drop"
            review_required = True
            annotation_guidance = "遮挡后可用性检查未通过，禁止交付。请核对遮挡比例及保留的学习内容。"
        elif needs_redaction:
            decision = DecisionType.PASS_REDACTED
            dataset_action = (
                "deliver_redacted_with_constraints"
                if review_required or any(item in {"人脸", "胸牌工牌", "签名", "印章", "二维码", "条形码"} for item in redacted_identity_content)
                else "deliver_redacted"
            )
            compliance_decision = "pass_redacted"
            annotation_guidance = "原图含敏感信息。请核验脱敏副本的覆盖范围和处理效果后再使用。"

        if delivery_blockers and decision != DecisionType.DROP:
            decision = DecisionType.REVIEW
            dataset_action = "manual_review"
            compliance_decision = "review"
            annotation_guidance = "检查未完成或脱敏后仍有可读信息，需人工复核后决定投递。"
        elif review_required and decision == DecisionType.PASS_RAW:
            # 需人工复核的对象（如未定位的视觉隐私目标）不得以原图直出，
            # 人为框选遮蔽/复核后方可放行。
            decision = DecisionType.REVIEW
            dataset_action = "manual_review"
            compliance_decision = "review"
            annotation_guidance = "存在需人工确认的治理对象（如未定位的证件/工牌等），请复核框选遮蔽后再决定投递。"

        # 交付核验不能覆盖内容复核进度或脱敏后仍保留的用途限制。
        content_review = bool(review_required or delivery_blockers)
        prohibited_uses = (
            ["身份识别", "证件识别", "二维码识别"]
            if dataset_action == "deliver_redacted_with_constraints" else []
        )
        # 对已有阻断保持最严处置。无审批来源时，受限申请只能待核验。
        if decision != DecisionType.DROP:
            if restricted_enabled:
                requires_restricted_dataset = True
                authorization_required = access_control_required = audit_required = True
                review_required = True
                decision = DecisionType.REVIEW
                dataset_action = "manual_review"
                compliance_decision = "review"
                restricted_reason = "尚未核验受限使用授权。" if restricted_use_case else "受限使用缺少用途说明。"
                unique_reason_codes.append("RESTRICTED_AUTHORIZATION_PENDING")
                annotation_guidance = restricted_reason + "请核实审批记录与使用范围，暂不交付原图或副本。"
            elif not ordinary_enabled or limited_scope:
                decision = DecisionType.REVIEW
                review_required = content_review
                dataset_action = "report_only"
                compliance_decision = "review"
                unique_reason_codes.append("LIMITED_SCOPE" if limited_scope else "REPORT_ONLY")
                annotation_guidance = ("仅检查选定范围，不能据此确认整图可用。" if limited_scope
                                       else "仅出具检测报告，不授权原图或副本进入数据集。")
            elif review_required and not delivery_blockers and needs_redaction:
                annotation_guidance = "处理结果仍待复核，确认相关区域及使用限制前暂不交付。"

        if prohibited_uses:
            annotation_guidance += "脱敏副本不得用于" + "、".join(prohibited_uses) + "。"

        logger.info("Policy decision: %s / %s (reasons=%s, profile=%s)",
                    decision.value, dataset_action, unique_reason_codes, profile)

        return PicturePolicyResult(
            decision=decision,
            dataset_action=dataset_action,
            compliance_decision=compliance_decision,
            review_required=review_required,
            requires_restricted_dataset=requires_restricted_dataset,
            authorization_required=authorization_required,
            access_control_required=access_control_required,
            audit_required=audit_required,
            restricted_reason=restricted_reason,
            redaction_strategy="minimal_identity_redaction",
            education_value_preserved=education_value_preserved,
            annotation_guidance_zh=annotation_guidance,
            preserved_learning_content=preserved_learning_content,
            redacted_identity_content=redacted_identity_content,
            executed_steps=executed_steps,
            skipped_steps=skipped_steps,
            reason_codes=unique_reason_codes,
            profile=profile,
            metadata={
                "content_review_required": content_review,
                "prohibited_uses": prohibited_uses,
                "ordinary_dataset_enabled": ordinary_enabled and not restricted_enabled,
                "restricted_dataset_enabled": restricted_enabled,
                "restricted_use_case": restricted_use_case if restricted_enabled else "",
                "limited_scope": limited_scope,
                "max_redaction_area_ratio": context.get("max_redaction_area_ratio"),
            },
        )

    def _redacted_identity_content(self, findings: list[PictureFinding]) -> list[str]:
        mapping = {
            "person_name": "姓名",
            "phone_number": "电话号码",
            "email": "邮箱",
            "id_card": "身份证号",
            "bank_card": "银行卡号",
            "bank_account": "金融账户信息",
            "address": "地址",
            "license_plate": "车牌",
            "student_id": "学号",
            "date_time": "日期时间",
            "pii_entity": "个人信息片段",
            "combined_identity": "组合可识别风险",
            "face": "人脸",
            "badge": "胸牌工牌",
            "signature": "签名",
            "stamp": "印章",
            "qr_code": "二维码",
            "barcode": "条形码",
        }
        seen: set[str] = set()
        items: list[str] = []
        for finding in findings:
            label = mapping.get(finding.category, finding.category)
            if label not in seen:
                seen.add(label)
                items.append(label)
        return items


def _finding_is_redact_only(finding: PictureFinding) -> bool:
    metadata = finding.metadata or {}
    if str(metadata.get("decision_hint") or "").strip().lower() == "redact_only":
        return True
    for item in metadata.get("evidence_regions") or []:
        if isinstance(item, dict) and str(item.get("decision_hint") or "").strip().lower() == "redact_only":
            return True
    return False


def _moderation_category_is_redact_only(moderation: PictureModerationResult, category: str) -> bool:
    metadata = moderation.metadata or {}
    violations = [
        item for item in metadata.get("violations") or []
        if isinstance(item, dict) and str(item.get("category") or "").lower() == category.lower()
    ]
    evidence = [
        item for item in metadata.get("evidence_regions") or []
        if isinstance(item, dict) and str(item.get("category") or "").lower() == category.lower()
    ]
    items = violations or evidence
    return bool(items) and all(str(item.get("decision_hint") or "").strip().lower() == "redact_only" for item in items)
