"""Regressions for partial OCR evidence, selective rechecks, masks and reuse."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import json

import pytest
from PIL import Image

from picture.application.orchestrator import PictureComplianceOrchestrator
from picture.application.use_cases import create_orchestrator
from picture.domain.enums import DecisionType, FindingType, RedactionMode
from picture.domain.models import BBox, PictureFinding, PictureJob, SourceSpec, RedactionOperation, RegionMask, Polygon
from picture.domain.ocr_instances import instance_index
from picture.domain.policy import ConfigurablePolicyEngine
from picture.domain.visual_safety import CHECKS, moderation_from_metadata, normalize
from picture.infra.config import PictureSettings
from picture.infra.repository import InMemoryJobRepository
from picture.providers import image_cache
from picture.providers.ocr.paddleocr_vl_api import _parse_layout_parsing_response
from picture.providers.redaction.opencv_redactor import OpenCVRedactor
from picture.providers.vision.qwen_sam3_fusion import QwenSAM3FusionVisionDetector
from picture.providers.vision.sam3_api import SAM3APIVisionDetector

CONFIG = Path(__file__).resolve().parents[1] / "configs"


def detector(monkeypatch, replies):
    sam = SAM3APIVisionDetector()
    prompts = []
    def search(path, values):
        prompts.append(values)
        return []

    monkeypatch.setattr(sam, "detect_exact_prompts", search)
    obj = QwenSAM3FusionVisionDetector(
        model_dir="unused", sam3_detector=sam,
        specialist_detectors=SimpleNamespace(detect=lambda path, targets: []),
    )
    obj._provider = SimpleNamespace(api_key="", base_url="http://unused/v1", model="test", max_tokens=768)
    obj._text_settings = SimpleNamespace()
    calls = []
    def post(url, **kwargs):
        calls.append(kwargs["payload"]["messages"][1]["content"][0]["text"])
        answer = json.dumps(replies.pop(0))
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"choices": [{"message": {"content": answer}}]})
    monkeypatch.setattr("picture.providers.vision.qwen_sam3_fusion._image_data_url", lambda *a, **k: "test")
    monkeypatch.setattr("text.api_clients.post_chat_completion", post)
    return obj, calls, prompts


def test_explicit_negative_needs_one_call_but_still_gets_sam_probe(monkeypatch):
    obj, calls, prompts = detector(monkeypatch, [{"sensitive_objects": [
        {"category": "badge", "present": False, "confidence": .99}], "absent": ["stamp"]}])
    audit = {}
    assert obj.detect_with_audit("img", ["badge", "stamp"], audit=audit) == []
    assert len(calls) == 1
    assert [v["category"] for v in prompts[0]] == ["badge", "stamp"]
    assert audit["semantic_status"] == {"badge": "absent", "stamp": "absent"}


def test_recheck_can_correct_negative_without_repeating_confirmed_categories(monkeypatch):
    obj, calls, prompts = detector(monkeypatch, [
        {"sensitive_objects": [{"category": "badge", "present": False, "confidence": .3}], "absent": ["stamp"]},
        {"sensitive_objects": [{"category": "badge", "present": True, "confidence": .95}]},
    ])
    findings = obj.detect("img", ["badge", "stamp"])
    assert len(calls) == 2 and "stamp" not in calls[1]
    assert len(findings) == 1 and findings[0].category == "badge"
    assert findings[0].metadata["localization_required"] and findings[0].region is None
    assert len([p for p in prompts[0] if p["category"] == "badge"]) >= 3


def test_ambiguous_missing_category_and_cache_isolation(monkeypatch):
    monkeypatch.setattr(image_cache, "_LIMIT", 4)
    obj, calls, _ = detector(monkeypatch, [
        {"sensitive_objects": [{"category": "stamp", "present": "false", "confidence": 1}]},
        {}, {"absent": ["stamp"]}, {"absent": ["stamp"]}, {"absent": ["badge"]},
    ])
    audit = {}
    for tenant, category in [("a", "stamp"), ("a", "stamp"), ("a", "stamp"), ("b", "stamp"), ("b", "badge")]:
        obj.detect_with_audit("img", [category], audit=audit, image_key=(tenant, "pixels"))
        if len(calls) == 2:
            assert audit["semantic_status"]["stamp"] == "not_evaluated"
    assert len(calls) == 5


@pytest.mark.parametrize("with_boxes,markdown", [(False, True), (True, True), (True, False)])
def test_spotting_and_layout_only_text_reach_compliance(tmp_path, monkeypatch, with_boxes, markdown):
    text = "联系电话 13800138000"
    ocr = _parse_layout_parsing_response({"result": {"layoutParsingResults": [
        {"markdown": {"text": text if markdown else ""}}]}})
    if with_boxes:
        ocr.metadata["text_instances"] = [{"text": text, "bbox": {"x": 0, "y": 2, "w": 85, "h": 20}}]
    options = dict(picture_mode="ocr_text", enable_text_privacy_detection=True,
                   enable_visual_safety_detection=False, enable_visual_sensitive_object_detection=False)
    settings = PictureSettings(_env_file=None, work_dir=tmp_path/"work", storage_base_path=tmp_path/"storage",
        policy_config_dir=CONFIG, ocr_provider="mock", pii_provider="mock", text_compliance_provider="text_api",
        safety_provider="mock", vision_provider="mock", segmentation_provider="mock")
    app = create_orchestrator(settings, InMemoryJobRepository())
    monkeypatch.setattr(app._ocr, "analyze", lambda *args, **kwargs: ocr)
    seen = []
    def check(result, **kwargs):
        seen.append(instance_index(result))
        return []
    monkeypatch.setattr("picture.application.orchestrator.run_text_pipeline_for_ocr", check)
    path = tmp_path / "demo.png"
    Image.new("RGB", (100, 80), "white").save(path)
    result = app.execute(PictureJob(source=SourceSpec(uri=str(path)), options=options))
    assert not result.error
    assert len(seen) == 1 and seen[0]["text"] == text
    assert bool(seen[0]["block_spans"][0]["polygon"]) is with_boxes
    assert not result.redaction_operations
    if not with_boxes:
        assert result.policy_result.decision == DecisionType.REVIEW
        assert "OCR_LOCATION_INCOMPLETE" in result.policy_result.reason_codes


def test_incomplete_visual_checks_block_delivery_even_with_other_redactions():
    checks = list(CHECKS[:3])
    duplicate = {"id": checks[1].id, "status": "clear"}
    broken = normalize({"checks": [duplicate, duplicate, {"id": checks[2].id, "status": "clear"}]}, checks)
    assert [r["status"] for r in broken["visual_checks"]] == ["not_evaluated", "not_evaluated", "clear"]
    face = PictureFinding(finding_type=FindingType.VISION_OBJECT, category="face", score=.99)
    result = ConfigurablePolicyEngine(CONFIG).evaluate([face], moderation_from_metadata(broken, "test"))
    assert result.decision == DecisionType.REVIEW
    assert "VISUAL_AUDIT_INCOMPLETE" in result.reason_codes


@pytest.mark.parametrize("renderer", ["_redact_opencv", "_redact_pillow"])
def test_coverage_uses_union_of_rendered_polygons(tmp_path, renderer):
    original = tmp_path/"in.png"
    Image.new("RGB", (100, 100), "white").save(original)
    region = RegionMask(bbox=BBox(x=10, y=10, w=70, h=70),
                        polygon=Polygon(points=[(10, 10), (80, 10), (10, 80)]))
    ops = [RedactionOperation(finding_id=str(i), region=region, mode=RedactionMode.BLACK_BOX) for i in range(2)]
    path = str(tmp_path/"out.png")
    getattr(OpenCVRedactor(), renderer)(str(original), ops, path)
    with Image.open(path) as out:
        count = out.convert("L").histogram()[0]
    assert 2200 < count < 2800
    assert ops[0].metadata["image_redaction_union_pixels"] == count
    job = PictureJob(redaction_operations=ops, precheck={"image_width": 100, "image_height": 100})
    app = PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    app._settings = None
    assert app._education_value_check(job, str(original))


@pytest.mark.parametrize("context", [
    {"redaction_verification": {"residual": ["qr_code"]}},
    {"redaction_verification": {"unverified": ["row"]}},
    {"unresolved_objects": ["badge"]},
])
def test_incomplete_or_readable_outputs_require_review(context):
    result = ConfigurablePolicyEngine(CONFIG).evaluate([], None, "default_cn_enterprise", context)
    assert result.decision == DecisionType.REVIEW and result.review_required


def test_conflicting_sam_probe_expands_only_its_category(monkeypatch):
    obj, calls, _ = detector(monkeypatch, [{"absent": ["badge", "stamp"]}])
    requests = []
    region = RegionMask(bbox=BBox(x=10, y=10, w=20, h=20))

    def search(path, prompts):
        requests.append(prompts)
        return [PictureFinding(finding_type=FindingType.VISION_OBJECT, category="stamp",
                               score=.85 if len(requests) > 1 else .5, region=region)]

    monkeypatch.setattr(obj._sam3, "detect_exact_prompts", search)
    found = obj.detect("img", ["badge", "stamp"])
    assert len(calls) == 1 and len(requests) == 2
    assert {p["category"] for p in requests[1]} == {"stamp"}
    assert len(found) == 1 and found[0].score == .85
    assert found[0].metadata["review_required"]


def test_face_only_specialist_hit_uses_no_semantic_or_sam_calls(monkeypatch):
    obj, calls, prompts = detector(monkeypatch, [])
    region = RegionMask(bbox=BBox(x=20, y=30, w=32, h=40))
    face = PictureFinding(finding_type=FindingType.VISION_OBJECT, category="face", score=.97, region=region)
    obj._specialists.detect = lambda path, targets: [face]
    assert obj.detect("img", ["face"])[0].region == region
    assert not calls and not prompts


def test_ocr_spotting_does_not_hide_extra_layout_only_line():
    text = "Geography quiz\nPhone 13800138000"
    ocr = _parse_layout_parsing_response({"result": {"layoutParsingResults": [
        {"markdown": {"text": text}}]}})
    ocr.metadata["text_instances"] = [{"text": "Geography quiz", "bbox": {"x": 1, "y": 1, "w": 65, "h": 10}}]
    PictureComplianceOrchestrator._prepare_ocr_units(ocr)
    index = instance_index(ocr)
    assert index["text"] == text
    assert index["block_spans"][0]["polygon"]
    assert not index["block_spans"][1]["polygon"]


def test_image_cache_copies_results_and_expires(monkeypatch):
    monkeypatch.setattr(image_cache, "_LIMIT", 3)
    now = [0.]
    monkeypatch.setattr(image_cache, "time", SimpleNamespace(monotonic=lambda: now[0]))
    provider = object()
    source = ("tenant", "image")
    calls = []

    def compute():
        calls.append(1)
        return {"values": [len(calls)]}

    def read(source=source, provider=provider):
        return image_cache.infer(source, provider, ("ocr", False), compute, bool)

    first, hit = read()
    assert not hit
    first["values"].append(123)
    again, hit = read()
    assert hit and again["values"] == [1]
    again["values"].clear()
    assert read() == ({"values": [1]}, True)
    assert not read(provider=object())[1]
    assert not read(source=None)[1]
    assert not read(source=None)[1]
    now[0] += 301
    assert not read()[1]


@pytest.mark.parametrize("recognized,expected", [("ID 123-456", ["line"]), ("ID", [])])
def test_post_render_ocr_checks_only_original_crop(tmp_path, monkeypatch, recognized, expected):
    from picture.providers.redaction import verification

    path = tmp_path / "rendered.png"
    Image.new("RGB", (120, 50), "white").save(path)
    item = PictureFinding(finding_type=FindingType.TEXT_PII, category="phone_number", metadata={
        "ocr_redaction_approved": True, "ocr_instance_id": "line",
        "ocr_original_polygon": [[10, 10], [90, 10], [90, 30], [10, 30]],
        "ocr_hit_fragments": [{"text": "123456"}],
    })
    op = RedactionOperation(finding_id="merged", region=RegionMask(bbox=BBox(x=10, y=10, w=80, h=20)),
                            metadata={"source_finding_ids": [item.finding_id]})

    def recognize(socket, png, remaining):
        assert 0 < remaining <= 5
        assert png.startswith(b"\x89PNG")
        return {"model_revision": verification.MODEL_REVISION, "crop_width": 80, "crop_height": 20,
                "text": recognized}

    monkeypatch.setattr(verification, "rpc_recognize", recognize)
    result = verification.verify_render(str(path), [item], [op], socket_path="test", max_instances=1, timeout=5)
    assert result == {"checked": 1, "residual": expected, "unverified": []}
    expired = verification.verify_render(str(path), [item], [op], socket_path="test", max_instances=1, timeout=0)
    assert expired == {"checked": 0, "residual": [], "unverified": ["line"]}


def test_failed_qr_verification_is_not_a_clean_result(tmp_path, monkeypatch):
    from picture.providers.redaction.verification import verify_render
    from picture.providers.vision.privacy_specialists import OpenCVQRCodeDetector

    path = tmp_path / "rendered.png"
    Image.new("RGB", (64, 64), "white").save(path)
    op = RedactionOperation(finding_id="qr", region=RegionMask(bbox=BBox(x=1, y=1, w=60, h=60)),
                            metadata={"source_category": "qr_code"})

    def unavailable(self, image):
        raise RuntimeError("decoder unavailable")

    monkeypatch.setattr(OpenCVQRCodeDetector, "has_readable_code", unavailable)
    result = verify_render(str(path), [], [op], socket_path="", max_instances=1, timeout=1)
    assert result == {"checked": 0, "residual": [], "unverified": ["qr_code"]}


def test_pending_text_redaction_is_not_cleared_by_redacting_a_face():
    from picture.domain.ocr_instances import CONTRACT

    pending = PictureFinding(finding_type=FindingType.TEXT_PII, category="phone_number", score=.95,
                             metadata={"ocr_contract": CONTRACT, "ocr_action": "redact",
                                       "ocr_semantic_review_required": True, "ocr_redaction_approved": False})
    face = PictureFinding(finding_type=FindingType.VISION_OBJECT, category="face", score=.99)
    result = ConfigurablePolicyEngine(CONFIG).evaluate([face, pending], None)
    assert result.decision == DecisionType.REVIEW and "OCR_REDACTION_PENDING" in result.reason_codes


@pytest.mark.parametrize("context", [{"unresolved_objects": ["stamp"]},
                                      {"redaction_verification": {"residual": ["qr_code"]}}])
def test_unified_result_preserves_picture_only_blockers(context):
    app = PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    app.exec_ctx = None
    job = PictureJob(source=SourceSpec(uri="test.png"))
    job.policy_result = ConfigurablePolicyEngine(CONFIG).evaluate([], None, context=context)
    output = app._build_compliance_output(job)
    assert output.decision.value == "review"
