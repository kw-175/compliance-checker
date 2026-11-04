"""Offline regressions for target completeness and explicit local-review decisions."""
from types import SimpleNamespace

import pytest
from PIL import Image

from picture.domain.enums import FindingType
from picture.domain.models import BBox, PictureFinding, RegionMask
from picture.providers.vision.sam3 import _dedupe_findings
from picture.providers.safety import qwen_sam3_fusion as fusion
from picture.providers.safety.qwen35_vl import Qwen35VLSafetyModerator


def finding(box, score=.85, prompt="pistol"):
    return PictureFinding(finding_type=FindingType.VISION_OBJECT, category="dangerous", label=prompt,
        score=score, region=RegionMask(bbox=BBox(x=box[0], y=box[1], w=box[2], h=box[3]), confidence=score),
        metadata={"prompt": prompt})


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (320, 320)).save(path)
    return str(path)


def test_nested_gun_parts_are_not_duplicate_but_equal_masks_are():
    full = finding([73,20,181,196], .82)
    part = finding([147,155,23,17], .95)
    same = finding([74,21,180,195], .81)
    assert len(_dedupe_findings([part, full, same])) == 2


def test_complete_gun_precedes_nested_part_not_other_gun_or_hand(image):
    full = finding([73,20,181,196], .82)
    part = finding([147,155,23,17], .95)
    other = finding([5,5,35,50], .9)
    hand = finding([65,10,200,220], .96, "hand holding gun")
    violation = {"category":"dangerous", "entity_label_en":"pistol", "center_point":[160,160]}
    selected, _ = fusion._select_violation_candidates([part, full, other, hand], violation, image,
                                                      require_center_proximity=False)
    assert selected[0]["bbox"] == [73.,20.,181.,196.]
    assert any(item["bbox"] == [5.,5.,35.,50.] for item in selected)


def test_gun_refine_cannot_reduce_to_grip():
    assert not fusion._refined_bbox_is_reliable([73,20,181,196], [107,128,114,68],
        {"category":"dangerous", "entity_label_en":"pistol"}, 320,320)


@pytest.mark.parametrize("review", [
    {"is_authentic_violation":False,"boundary_status":"uncertain","confidence":.2},
    {"is_authentic_violation":True,"is_target_region":False,"confidence":.9},
    {"is_authentic_violation":True,"main_region_type":"background","confidence":.9},
    {"review_error":"timeout","boundary_status":"uncertain"},
    {"boundary_status":"uncertain"},
])
def test_rejected_or_unknown_local_review_never_publishes_geometry(image, monkeypatch, review):
    candidate = {"bbox":[70.,40.,120.,180.], "category":"other_nsfw", "label":"bare torso", "confidence":.9}
    violation = {"category":"other_nsfw", "entity_label_en":"bare torso", "risk_subtype":"exposed_upper_body",
                 "sam_prompt_text":"bare torso", "rough_bbox":[60.,30.,150.,200.],"center_point":[120.,130.]}
    monkeypatch.setattr(fusion, "_sam3_localization_attempts", lambda *a: iter([{"findings":[],"name":"stub","require_center_proximity":False}]))
    monkeypatch.setattr(fusion, "_select_violation_candidates", lambda *a,**k: ([candidate],[]))
    calls=[]
    qwen=SimpleNamespace(verify_local_violation=lambda *a: calls.append(a) or review)
    selected, _, reviewed = fusion._localize_violation(SimpleNamespace(),qwen,image,violation,.35,320,320)
    assert selected == []
    assert reviewed[0]["localization_status"] == "unlocalized"
    assert len(calls) == 1


@pytest.mark.parametrize("raw, expected", [({},None),({"is_target_region":False},False),({"is_target_region":True},True),({"is_target_region":"false"},None)])
def test_qwen_preserves_review_boolean_tristate(image, monkeypatch, raw, expected):
    moderator=Qwen35VLSafetyModerator()
    monkeypatch.setattr(moderator,"_get_provider", lambda: SimpleNamespace(base_url="http://fake/v1",api_key="",model="fake",max_tokens=384))
    import json
    monkeypatch.setattr(moderator,"_request_content",lambda *a: json.dumps(raw))
    review=moderator.verify_local_violation(image,{"category":"other_nsfw"})
    assert review["is_target_region"] is expected
    assert review["is_authentic_violation"] is None


def test_only_verified_nonempty_matching_safety_mask_skips_generic_refine(tmp_path):
    from picture.application.orchestrator import PictureComplianceOrchestrator
    from PIL import ImageDraw
    item=finding([10,10,50,50]); item.finding_type=FindingType.SAFETY
    item.metadata['localization_status']='localized_by_qwen_point_sam3_verified'
    path=tmp_path/'mask.png'; item.region.mask_path=str(path)
    orchestrator=PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    assert orchestrator._should_refine_with_segmentation(item)
    path.write_text('corrupt')
    assert orchestrator._should_refine_with_segmentation(item)
    mask=Image.new('L',(100,100)); mask.save(path)
    assert orchestrator._should_refine_with_segmentation(item)
    ImageDraw.Draw(mask).rectangle((10,10,59,59),fill=255);mask.save(path)
    assert not orchestrator._should_refine_with_segmentation(item)
    item.metadata['localization_status']='coarse_localization_from_qwen_rough_bbox'
    assert orchestrator._should_refine_with_segmentation(item)


@pytest.mark.parametrize('category,target,region_type', [
    ('self_harm','self injury on arm','arm'),
    ('hate_symbol','hate symbol on hat','hat'),
    ('graphic_violence','injured person','background_person'),
])
def test_valid_semantic_target_is_not_rejected_by_upper_body_part_rules(image,category,target,region_type):
    review={'is_authentic_violation':True,'is_target_region':True,'confidence':.9,
            'boundary_status':'complete','main_region_type':region_type,'wrong_region_type':region_type}
    candidate={'bbox':[70.,40.,120.,180.],'category':category,'label':target,'confidence':.9}
    violation={'category':category,'entity_label_en':target,'sam_prompt_text':target}
    result=fusion._review_and_refine_candidate(SimpleNamespace(refine_regions=lambda *a:[]),
        SimpleNamespace(verify_local_violation=lambda *a:review),image,candidate,violation,320,320)
    assert result is not None
    assert result['local_review']['is_target_region'] is True


def test_upper_body_hand_remains_rejected_even_when_review_booleans_are_true(image):
    review={'is_authentic_violation':True,'is_target_region':True,'confidence':.9,
            'boundary_status':'complete','main_region_type':'hand'}
    evidence={'bbox':[70.,40.,120.,180.],'category':'other_nsfw','label':'bare torso','confidence':.9}
    violation={'category':'other_nsfw','entity_label_en':'bare torso','risk_subtype':'exposed_upper_body'}
    assert fusion._review_and_refine_candidate(SimpleNamespace(),SimpleNamespace(verify_local_violation=lambda *a:review),
        image,evidence,violation,320,320) is None
    assert evidence['review_failure_reason']=='explicit_local_rejection'


@pytest.mark.parametrize('original,refined', [
    ([],[10,10,50,50]),([10,10,50],[10,10,50,50]),([10,10,50,50],[10,10]),
    ([float('nan'),10,50,50],[10,10,50,50]),([10,10,50,50],[10,10,float('nan'),50]),
    ([10,10,float('inf'),50],[10,10,50,50]),([10,10,-50,50],[10,10,50,50]),
    ([10,10,0,50],[10,10,50,50]),
])
def test_refine_base_geometry_rejects_malformed_values_before_gun_math(original,refined):
    assert not fusion._refined_bbox_is_reliable(original,refined,{'category':'dangerous','entity_label_en':'pistol'},320,320)
