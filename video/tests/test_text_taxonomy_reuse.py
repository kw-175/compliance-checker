"""Video must retain upstream text categories, not reinterpret them as vision."""
import json

import pytest

from picture.domain.enums import FindingType
from picture.domain.models import BBox, OCRLayoutResult, OCRTextBlock, PictureFinding, PictureJob, RegionMask
from picture.providers.text_compliance import _extract_findings
from video.application.operator_selection import resolve_operator_selection
from video.application.risk_builder import build_audio_risks, build_frame_risks
from video.domain.models import FrameReference
from video.domain.operators import CSA_LABELS

PII_CASES = [
    ("person_name", "PII_001"), ("phone_number", "PII_002"), ("email", "PII_002"),
    ("social_account", "PII_002"), ("id_card", "PII_003"), ("address", "PII_004"),
    ("student_id", "PII_005"), ("education_record", "PII_005"), ("parent_contact", "PII_006"),
    ("bank_card", "PII_007"), ("payment_account", "PII_007"), ("medical_record", "PII_008"),
    ("secret", "PII_009"), ("combined_identity", "PII_010"), ("minor_info", "PII_011"),
]
CSA_TYPES = ["political_sensitive", "pornographic_content", "violence", "hate_speech", "harassment",
             "self_harm", "illegal_instruction", "minor_harmful", "misleading", "values_violation", "jailbreak_attempt"]
CONTENT_CASES = [(risk, source, label) for risk, (source, label) in zip(CSA_TYPES, CSA_LABELS.items())]
FRAME = FrameReference(frame_index=0, pts_ms=2000, metadata={"duration_ms": 250})


def frame_risks(kind, category, policy="", **kwargs):
    finding = PictureFinding(finding_type=kind, category=category, label=policy, score=.95,
        text_span="明确的上游证据", region=RegionMask(bbox=BBox(x=20, y=30, w=100, h=20)), **kwargs)
    return build_frame_risks([FRAME], [PictureJob(findings=[finding])], asset_id="video-1")


@pytest.mark.parametrize("category,source", PII_CASES)
def test_all_text_privacy_categories_keep_ocr_operator_and_location(category, source):
    [risk] = frame_risks(FindingType.TEXT_PII, category)
    assert risk.category == f"privacy.{category}"
    assert risk.source_operator_id == source
    assert risk.operator_id == f"VTXT_{source}"
    assert risk.source_modality == "ocr_text"
    assert risk.span.start_ms == 2000 and risk.span.end_ms == 2250
    assert risk.regions[0]["bbox"]["x"] == 20
    assert risk.text_span == "明确的上游证据"


@pytest.mark.parametrize("category,source,label", CONTENT_CASES)
@pytest.mark.parametrize("tag", ["", "parent", "subtype"])
def test_all_content_categories_keep_source_operator_even_for_child_tags(category, source, label, tag):
    policy = "" if not tag else label + (".test_subtype" if tag == "subtype" else "")
    [risk] = frame_risks(FindingType.TEXT_CONTENT, category, policy)
    assert risk.category == (policy or label)
    assert risk.source_operator_id == source
    assert risk.operator_id == f"VTXT_{source}"
    assert risk.source_modality == "ocr_text"


@pytest.mark.parametrize("category,source,label", CONTENT_CASES)
@pytest.mark.parametrize("use_policy", [False, True])
def test_audio_and_ocr_reuse_the_same_text_category(tmp_path, category, source, label, use_policy):
    policy = label + ".test_subtype" if use_policy else ""
    report = {"findings": [{"finding_id": "audio-finding", "risk_type": category, "policy_tag": policy,
        "confidence": .95, "text": "明确的上游证据", "start_time": 2.5, "end_time": 3.5,
        "mapping_precision": "coarse", "timestamp_granularity": "whole_audio"}]}
    (tmp_path / "32_audio_compliance_report.json").write_text(json.dumps(report), encoding="utf-8")
    [audio] = build_audio_risks(tmp_path, asset_id="video-1")
    [ocr] = frame_risks(FindingType.TEXT_CONTENT, category, policy)
    assert audio.category == ocr.category == (policy or label)
    assert audio.operator_id == f"VAUD_{source}"
    assert audio.source_operator_id == ocr.source_operator_id == source
    assert audio.span.start_ms == 2500 and audio.span.end_ms == 3500
    assert audio.metadata["mapping_precision"] == "coarse"
    assert audio.metadata["timestamp_granularity"] == "whole_audio"


def test_ocr_identity_number_is_not_a_visual_identity_card_operator():
    [text] = frame_risks(FindingType.TEXT_PII, "id_card", "pii.id_card")
    [image] = frame_risks(FindingType.VISION_OBJECT, "id_card")
    assert text.operator_id == "VTXT_PII_003"
    assert image.operator_id == "VVIS_VPI_002"
    assert text.category == image.category == "privacy.id_card"


def test_unrelated_reason_word_does_not_override_explicit_text_privacy():
    [risk] = frame_risks(FindingType.TEXT_PII, "medical_record", reason_code="OCR_TEXT_PII_MEDICAL_SUICIDE_CONTEXT")
    assert risk.category == "privacy.medical_record"
    assert risk.source_operator_id == "PII_008"


def test_raw_text_policy_subtype_survives_picture_category_normalization():
    text = "清晰的文字证据"
    ocr = OCRLayoutResult(full_text=text,
        text_blocks=[OCRTextBlock(text=text, bbox=BBox(x=20, y=30, w=140, h=20))],
        metadata={"image_width": 800, "image_height": 600})
    findings = _extract_findings({"findings": [{"finding_type": "content_safety",
        "risk_type": "content.jailbreak.prompt_injection", "policy_tag": "content.jailbreak.prompt_injection",
        "text": text, "start": 0, "end": len(text), "confidence": .95}]}, ocr)
    [risk] = build_frame_risks([FRAME], [PictureJob(findings=findings)])
    assert risk.category == "content.jailbreak.prompt_injection"
    assert risk.operator_id == "VTXT_CSA_011"
    assert risk.regions


def test_known_disabled_operator_filters_ocr_medical_and_child_content():
    selection = resolve_operator_selection({"disabled_operator_ids": ["VTXT_PII_008", "VTXT_CSA_011"]})
    findings = [PictureFinding(finding_type=kind, category=category, label=policy, score=.95,
        text_span="证据", region=RegionMask(bbox=BBox(x=20, y=30, w=100, h=20)))
        for kind, category, policy in [
            (FindingType.TEXT_PII, "medical_record", "pii.medical_record"),
            (FindingType.TEXT_CONTENT, "jailbreak_attempt", "content.jailbreak.prompt_injection")]]
    assert not build_frame_risks([FRAME], [PictureJob(findings=findings)], operator_selection=selection)
