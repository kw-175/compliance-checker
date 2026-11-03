"""Normal OCR repeats and visual subtype selection, through public evidence mapping."""
import pytest

from common.adapters import picture_finding_to_evidence
from picture.application.orchestrator import PictureComplianceOrchestrator
from picture.domain.enums import SafetyCategory
from picture.domain.models import BBox, OCRLayoutResult, OCRTextBlock, PictureJob, PictureModerationResult
from picture.providers.text_compliance import _extract_findings, _map_text_to_region

PHONE = "13900001234"


def repeated_ocr(single_block=False, incomplete=False):
    boxes = [BBox(x=20, y=20, w=110, h=20), BBox(x=20, y=120, w=110, h=20)]
    blocks = [OCRTextBlock(text=PHONE, bbox=box, confidence=.9) for box in boxes]
    if single_block:
        blocks = [OCRTextBlock(text=PHONE + "\n" + PHONE, bbox=BBox(x=10, y=10, w=200, h=150), confidence=.9)]
    instances = [{"text": PHONE, "bbox": box.model_dump(), "source": "paddleocr_spotting", "confidence": .95} for box in boxes]
    if incomplete:
        instances = instances[:1]
    return OCRLayoutResult(full_text=PHONE + "\n" + PHONE, text_blocks=blocks,
                           metadata={"image_width": 800, "image_height": 600, "text_instances": instances[::-1]})


@pytest.mark.parametrize("single_block", [False, True])
@pytest.mark.parametrize("incomplete", [False, True])
def test_same_value_offsets_keep_distinct_image_evidence(single_block, incomplete):
    ocr = repeated_ocr(single_block, incomplete)
    document = {"findings": [
        {"finding_type": "privacy", "risk_type": "phone_number", "text": PHONE,
         "start": start, "end": start + len(PHONE), "confidence": .95}
        for start in (0, len(PHONE) + 1)
    ]}
    findings = _extract_findings(document, ocr)
    assert len(findings) == 2
    # 以实际送入文本合规的实例顺序解释offset，而不是按几何重新猜阅读顺序。
    if incomplete and single_block:
        assert findings[0].region is not None
        assert findings[1].region is None
        assert findings[1].metadata["requires_manual_region_review"]
    else:
        assert all(f.region is not None for f in findings)
        evidence = [picture_finding_to_evidence(f) for f in findings]
        assert evidence[0].image_region.y != evidence[1].image_region.y
        assert all(e.sub_category == "phone_number" for e in evidence)


def test_repeat_in_single_line_uses_correct_occurrence():
    text = PHONE + " " + PHONE
    ocr = OCRLayoutResult(full_text=text, text_blocks=[OCRTextBlock(text=text, bbox=BBox(x=10, y=10, w=230, h=20))],
                         metadata={"image_width": 500, "image_height": 100, "text_instances": [
                             {"text": text, "bbox": {"x": 10, "y": 10, "w": 230, "h": 20}, "confidence": .99}
                         ]})
    first = _map_text_to_region(PHONE, ocr, start=0, end=11)
    second = _map_text_to_region(PHONE, ocr, start=12, end=23)
    assert first is not None and second is not None
    # 两处文字属于同一个原始OCR实例，保留同一原框；卡片用offset区分具体命中。
    assert second.bbox == first.bbox
    assert second.bbox == ocr.text_blocks[0].bbox


@pytest.mark.parametrize("label", ["visual.minor_harmful", "content.minor_harmful"])
def test_visual_subtype_survives_and_unselected_objects_do_not_leak(label):
    orchestrator = PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    selected = {"category": "explicit", "risk_subtype": "minor_harmful", "violation_id": "selected",
                "confidence": .93, "entity_label_zh": "风险人物", "bbox": {"x": 10, "y": 20, "w": 40, "h": 50}}
    unrelated = {"category": "dangerous", "risk_subtype": "weapon", "violation_id": "unselected",
                 "confidence": .99, "bbox": {"x": 200, "y": 20, "w": 40, "h": 50}}
    moderation = PictureModerationResult(is_safe=False, categories=[SafetyCategory.EXPLICIT, SafetyCategory.DANGEROUS],
        scores={"explicit": .93, "dangerous": .99}, metadata={
            "violations": [selected, unrelated], "evidence_regions": [selected, unrelated],
            "localized_violations": [selected, unrelated],
        })
    result = orchestrator._filter_selected_moderation(PictureJob(options={"visual_safety_target_labels": [label]}), moderation)
    assert not result.is_safe
    assert result.categories == [SafetyCategory.EXPLICIT]
    assert result.scores == {"explicit": .93}
    assert len(moderation.metadata["evidence_regions"]) == 2  # No source mutation.
    findings = orchestrator._moderation_to_findings(result)
    assert len(findings) == 1
    assert findings[0].metadata["risk_subtype"] == "minor_harmful"
    evidence = picture_finding_to_evidence(findings[0])
    assert evidence.metadata["selected_visual_safety_labels"] == [label]
    assert evidence.sub_category == "explicit"  # Keep stable machine taxonomy, not display text.


def test_subtype_in_category_details_is_preserved():
    orchestrator = PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    result = orchestrator._filter_selected_moderation(
        PictureJob(options={"visual_safety_target_labels": ["visual.minor_harmful"]}),
        PictureModerationResult(is_safe=False, categories=[SafetyCategory.EXPLICIT], scores={"explicit": .92},
            metadata={"category_details": {"explicit": {"risk_subtype": "minor_harmful", "risk_reason_zh": "明确风险"}}}),
    )
    assert not result.is_safe
    assert result.categories == [SafetyCategory.EXPLICIT]


def test_safe_placeholder_and_negated_prose_never_create_risk():
    orchestrator = PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    result = orchestrator._filter_selected_moderation(
        PictureJob(options={"visual_safety_target_labels": ["visual.minor_harmful", "visual.violent"]}),
        PictureModerationResult(is_safe=True, categories=[SafetyCategory.SAFE], scores={"safe": .99}, metadata={
            "explanation": "未发现暴力、未成年人有害内容。",
            "category_details": {"explicit": {"risk_subtype": "minor_harmful", "risk_reason_zh": "无", "object_name_zh": "无"}},
        }),
    )
    assert result.is_safe
    assert not orchestrator._moderation_to_findings(result)


def test_coarse_positive_alone_does_not_imply_minor_subtype():
    orchestrator = PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    result = orchestrator._filter_selected_moderation(
        PictureJob(options={"visual_safety_target_labels": ["visual.minor_harmful"]}),
        PictureModerationResult(is_safe=False, categories=[SafetyCategory.EXPLICIT], scores={"explicit": .95}),
    )
    assert result.is_safe
