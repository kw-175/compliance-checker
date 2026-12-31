"""数据集用途与脱敏参数的跨层回归，不需要模型。"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from picture.application.orchestrator import PictureComplianceOrchestrator
from picture.application.services import build_redaction_operations
from picture.domain.enums import FindingType
from picture.domain.models import PictureFinding, RegionMask, BBox
from picture.domain.policy import ConfigurablePolicyEngine


def finding(category):
    return PictureFinding(
        finding_type=FindingType.VISION_OBJECT, score=.95, category=category,
        region=RegionMask(bbox=BBox(x=20, y=15, w=50, h=50), confidence=.95),
    )


@pytest.fixture
def policy():
    return ConfigurablePolicyEngine(Path(__file__).parents[1] / "configs")


@pytest.mark.parametrize("plate", [False, True])
def test_delivery_destination_precedes_raw_and_redacted_paths(policy, plate):
    hits = [finding("license_plate")] if plate else []
    normal = policy.evaluate(hits, None)
    assert normal.dataset_action == ("deliver_redacted" if plate else "deliver_raw")
    off = policy.evaluate(hits, None, context={"ordinary_dataset_enabled": False})
    assert off.dataset_action == "report_only"
    for asserted in (False, True):
        restricted = policy.evaluate(hits, None, context={
            "ordinary_dataset_enabled": False, "restricted_dataset_enabled": True,
            "authorized_sensitive_use": asserted, "restricted_use_case": "内部核验",
        })
        assert restricted.dataset_action == "manual_review"
        assert restricted.review_required and restricted.authorization_required
        assert restricted.requires_restricted_dataset and restricted.access_control_required
    # 单独填写说明不会改变数据去向。
    assert policy.evaluate(hits, None, context={"restricted_use_case": "历史说明"}).dataset_action == normal.dataset_action


def test_partial_and_blocking_decisions(policy):
    assert policy.evaluate([], None, context={"limited_scope": True}).dataset_action == "report_only"
    danger = finding("graphic_violence").model_copy(update={"finding_type": FindingType.SAFETY})
    for ctx in ({"ordinary_dataset_enabled": False}, {"limited_scope": True},
                {"restricted_dataset_enabled": True, "authorized_sensitive_use": True}):
        assert policy.evaluate([danger], None, context=ctx).dataset_action == "do_not_deliver"


@pytest.mark.parametrize("mode", ["black_box", "pixelate", "solid_fill", "gaussian_blur"])
def test_mode_survives_planning(mode):
    engine = PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    engine._settings = None
    job = SimpleNamespace(options={"redaction_mode_" + k:mode for k in ("text","face","qr","signature","default")})
    config = engine._get_redaction_config(job)
    hits = [finding(k) for k in ("face","qr_code","barcode","stamp","signature","license_plate","badge","avatar")]
    ops = build_redaction_operations(hits, config)
    assert [op.mode.value for op in ops] == [mode] * len(hits)


def test_manual_modes_are_per_region():
    rows = [finding("face").model_copy(update={"metadata": {"manual_review": True, "manual_redaction_mode": mode}})
            for mode in ("pixelate", "black_box")]
    ops = build_redaction_operations(rows, {"face":"gaussian_blur"})
    assert [op.mode.value for op in ops] == ["pixelate", "black_box"]



def test_planned_face_modes_reach_real_pixels(tmp_path):
    from PIL import Image
    from picture.providers.redaction.opencv_redactor import OpenCVRedactor

    source = tmp_path / "input.png"
    image = Image.new("RGB", (120, 120))
    image.putdata([((x * 13) % 256, (y * 7) % 256, (x + y) % 256) for y in range(120) for x in range(120)])
    image.save(source)
    outputs = set()
    for mode in ("black_box", "pixelate", "solid_fill", "gaussian_blur"):
        ops = build_redaction_operations([finding("face")], {"face": mode})
        path = tmp_path / (mode + ".png")
        assert ops[0].metadata["execution_status"] == "planned"
        OpenCVRedactor().redact(str(source), ops, str(path))
        assert ops[0].metadata["execution_status"] == "applied"
        with Image.open(path) as result:
            assert result.getpixel((0, 0)) == image.getpixel((0, 0))
            assert result.tobytes() != image.tobytes()
            outputs.add(result.tobytes())
    assert len(outputs) == 4


def test_partial_scope_and_stale_purpose_are_recorded():
    from picture.domain.policy import delivery_context

    ctx = delivery_context({"picture_mode": "ocr_text", "restricted_use_case": "旧说明"})
    assert ctx["limited_scope"] and not ctx["restricted_use_case"]
    assert delivery_context({"enable_visual_sensitive_object_detection": False})["limited_scope"]
    assert not delivery_context({"picture_mode": "comprehensive"})["limited_scope"]


@pytest.mark.parametrize("renderer", ["_redact_opencv", "_redact_pillow"])
def test_empty_region_never_publishes_an_unmodified_copy(tmp_path, renderer):
    from PIL import Image
    from picture.providers.redaction.opencv_redactor import OpenCVRedactor

    source = tmp_path / "tiny.png"
    Image.new("RGB", (8, 8)).save(source)
    ops = build_redaction_operations([finding("face")], {"face": "black_box"})
    with pytest.raises(ValueError, match="no pixels"):
        getattr(OpenCVRedactor(), renderer)(str(source), ops, str(tmp_path / "result.png"))
    assert not ops[0].applied and ops[0].metadata["execution_status"] == "failed"
    assert not (tmp_path / "result.png").exists()


def test_no_hits_approval_is_distinct_from_content_review(policy):
    for context in ({"ordinary_dataset_enabled": False}, {"limited_scope": True},
                    {"restricted_dataset_enabled": True}):
        outcome = policy.evaluate([], None, context=context)
        assert not outcome.metadata["content_review_required"]
        if outcome.dataset_action == "report_only":
            assert not outcome.review_required
        else:
            assert outcome.requires_restricted_dataset and outcome.authorization_required
            assert not outcome.metadata["ordinary_dataset_enabled"]


def test_only_complete_selection_restores_full_picture_scope():
    from picture.domain.policy import delivery_context

    req = {"picture_mode": "custom"}
    for field, group in (("privacy", "PII"), ("content_safety", "CSA"),
                         ("visual_safety", "VSA"), ("visual_sensitive_object", "VPI")):
        req[field + "_operator_ids"] = [f"{group}_{n:03d}" for n in range(1, 12)]
    assert not delivery_context(req)["limited_scope"]
    req["privacy_operator_ids"].pop()
    for mode in ("custom", "comprehensive"):
        req["picture_mode"] = mode
        assert delivery_context(req)["limited_scope"]


def test_identity_restrictions_survive_review_guidance(policy):
    result = policy.evaluate([finding("face")], None)
    assert result.dataset_action == "deliver_redacted_with_constraints"
    for use in ("身份识别", "证件识别", "二维码识别"):
        assert use in result.metadata["prohibited_uses"]
        assert use in result.annotation_guidance_zh


@pytest.mark.parametrize(("payload", "message"), [
    ({"max_redaction_area_ratio": 45}, "0.45"),
    ({"max_redaction_area_ratio": 0}, "面积阈值"),
    ({"redaction_mode_face": "unsupported"}, "遮挡方式"),
])
def test_invalid_legacy_settings_fail_before_upload(payload, message):
    import json
    from fastapi import HTTPException
    from picture.api.routes import create_job_file

    with pytest.raises(HTTPException) as caught:
        create_job_file(file=None, options=json.dumps(payload), tenant_id="test", profile="default_cn_enterprise")
    assert caught.value.status_code == 422
    assert message in caught.value.detail
