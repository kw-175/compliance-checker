"""Offline regression for atomic region updates and honest safety-refine outcomes."""
from copy import deepcopy
import json
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image, ImageDraw

from picture.application.orchestrator import PictureComplianceOrchestrator
from picture.domain.enums import FindingType, SafetyCategory
from picture.domain.models import BBox, PictureFinding, PictureModerationResult, Polygon, RegionMask
from picture.providers.safety import qwen_sam3_fusion as fusion
from picture.providers.vision import sam3_api as adapter


@pytest.fixture
def case(tmp_path, monkeypatch):
    image_path = tmp_path / 'image.png'
    Image.new('RGB', (128,96), 'white').save(image_path)
    def mask(name, box):
        path = tmp_path / name
        image = Image.new('L', (128,96))
        x,y,w,h = box
        ImageDraw.Draw(image).rectangle((x,y,x+w-1,y+h-1), fill=255)
        image.save(path)
        return str(path)
    base_box = [20.,20.,40.,40.]
    base_mask = mask('base.png', base_box)
    new_box = [18.,18.,44.,44.]
    new_mask = mask('new.png', new_box)
    evidence = dict(bbox=base_box, mask_path=base_mask, polygon=[[20,20],[59,20],[59,59]],
                    polygons=[[[20,20],[59,20],[59,59]]], mask_area=1600,
                    mask_area_ratio=1600/(128*96), mask_bbox_fill_ratio=1.,
                    category='graphic_violence', label='fighting group', confidence=.8)
    provider = adapter.SAM3APIVisionDetector(base_url='http://unused.invalid')
    calls = []
    def outcome(region, status='retained', reason='no_candidates'):
        cls = getattr(adapter, 'SafetyRefinementOutcome', SimpleNamespace)
        return cls(region=region, status=status, reason=reason)
    def detailed(path, regions, **kwargs):
        calls.append((regions[0].model_copy(deep=True), deepcopy(kwargs)))
        return [outcome(regions[0])]
    monkeypatch.setattr(provider, 'refine_safety_regions', detailed, raising=False)
    monkeypatch.setattr(provider, 'refine_regions', lambda path, regions, **kw: regions)
    monkeypatch.setattr(fusion, '_crop_for_local_review', lambda *a: {'crop_path':str(image_path), 'crop_bbox':[0.,0.,128.,96.]})
    review = dict(is_authentic_violation=True, is_target_region=True, confidence=.95,
                  boundary_status='complete', local_bbox=[25.,22.,42.,42.])
    qwen = SimpleNamespace(verify_local_violation=lambda *a: deepcopy(review))
    violation = dict(category='graphic_violence', entity_label_en='fighting group', sam_prompt_text='fighting group')
    region = RegionMask(bbox=BBox(x=20,y=20,w=40,h=40), mask_path=base_mask,
                        polygon=Polygon(points=[(20,20),(59,20),(59,59)]), confidence=.8)
    new_region = RegionMask(bbox=BBox(x=18,y=18,w=44,h=44), mask_path=new_mask, confidence=.9)
    return SimpleNamespace(image=str(image_path), evidence=evidence, provider=provider, calls=calls,
                           qwen=qwen, review=review, violation=violation, region=region,
                           new_region=new_region, outcome=outcome, mask=mask)


@pytest.fixture
def api_provider():
    # Adapter tests exercise the real method, not the fusion fixture stub.
    return adapter.SAM3APIVisionDetector(base_url="http://unused.invalid")


def reviewed(case):
    return fusion._review_and_refine_candidate(case.provider,case.qwen,case.image,case.evidence,case.violation,128,96)


def test_qwen_prompt_never_replaces_base_box_when_no_new_mask(case):
    original = deepcopy(case.evidence)
    result = reviewed(case)
    assert result['bbox'] == original['bbox']
    assert result['mask_path'] == original['mask_path']
    assert result['polygon'] == original['polygon']
    assert result['mask_area'] == original['mask_area']
    assert case.evidence == original
    assert result['sam3_refined'] is False
    assert result['sam3_refine_status'] == 'retained'
    assert result['review_required'] is True
    assert len(case.calls) == 1
    base, kwargs = case.calls[0]
    assert base.bbox == case.region.bbox
    assert kwargs['prompt_bboxes'][0] == BBox(x=25,y=22,w=42,h=42)


def test_valid_new_mask_is_committed_atomically_without_stale_polygons(case, monkeypatch):
    def refined(*a, **kw):
        return [case.outcome(case.new_region, 'refined', 'candidate_accepted')]
    monkeypatch.setattr(case.provider, 'refine_safety_regions', refined)
    result = reviewed(case)
    assert result['bbox'] == [18.,18.,44.,44.]
    assert result['mask_path'] == case.new_region.mask_path
    assert 'polygon' not in result and 'polygons' not in result
    assert result['mask_area'] == 44*44
    assert result['sam3_refined'] is True and result['sam3_refine_status'] == 'refined'
    assert result['review_required'] is True  # New geometry is not verified by the earlier crop answer.
    assert case.evidence['bbox'] == [20.,20.,40.,40.]


@pytest.mark.parametrize('problem', ['missing','corrupt','empty','shape','bbox','drift'])
def test_invalid_new_result_does_not_change_any_base_geometry(case, monkeypatch, tmp_path, problem):
    candidate = case.new_region.model_copy(deep=True)
    if problem == 'missing': candidate.mask_path = None
    elif problem == 'corrupt':
        p=tmp_path/'bad.png';p.write_text('corrupt');candidate.mask_path=str(p)
    elif problem == 'empty':
        p=tmp_path/'empty.png';Image.new('L',(128,96)).save(p);candidate.mask_path=str(p)
    elif problem == 'shape':
        p=tmp_path/'shape.png';Image.new('L',(64,64),255).save(p);candidate.mask_path=str(p)
    elif problem == 'bbox': candidate.bbox=BBox(x=50,y=50,w=44,h=44)
    else:
        candidate.bbox=BBox(x=95,y=5,w=10,h=10);candidate.mask_path=case.mask('drift.png',[95,5,10,10])
    monkeypatch.setattr(case.provider,'refine_safety_regions',lambda *a,**k:[case.outcome(candidate,'refined','candidate_accepted')])
    result=reviewed(case)
    for key in ('bbox','mask_path','polygon','polygons','mask_area'):
        assert result[key] == case.evidence[key]
    assert result['sam3_refined'] is False and result['sam3_refine_status']=='retained'
    assert result['sam3_refine_rejected'] is True and result['review_required'] is True


def test_http500_keeps_base_and_error_instead_of_claiming_success(case, monkeypatch):
    def error(*a,**k):
        raise httpx.HTTPStatusError('500',request=httpx.Request('POST','http://unused.invalid'),response=httpx.Response(500))
    monkeypatch.setattr(case.provider,'refine_safety_regions',error)
    result=reviewed(case)
    assert result['bbox']==case.evidence['bbox'] and result['mask_path']==case.evidence['mask_path']
    assert result['sam3_refine_status']=='error' and result['sam3_refined'] is False
    assert result['review_required'] is True and 'HTTPStatusError' in result['sam3_refine_error']


def test_second_round_failure_keeps_last_accepted_complete_region(case, monkeypatch):
    reviews=[{**case.review,'boundary_status':'truncated'},case.review]
    case.qwen.verify_local_violation=lambda *a: reviews.pop(0)
    calls=[]
    def detail(path,regions,**kw):
        calls.append(regions[0].model_copy(deep=True))
        if len(calls)==1:return [case.outcome(case.new_region,'refined','candidate_accepted')]
        raise RuntimeError('second round failed')
    monkeypatch.setattr(case.provider,'refine_safety_regions',detail)
    result=reviewed(case)
    assert len(calls)==2
    assert calls[0].bbox==case.region.bbox and calls[1].bbox==case.new_region.bbox
    assert result['bbox']==[18.,18.,44.,44.] and result['mask_path']==case.new_region.mask_path
    assert result['sam3_refine_status']=='error' and result['sam3_refined'] is False
    assert result['sam3_refine_history']==[{'status':'refined','reason':'candidate_accepted'},{'status':'error','reason':'RuntimeError'}]


def test_context_crop_true_does_not_prove_mask_target_verification(case, monkeypatch):
    monkeypatch.setattr(fusion,'_sam3_localization_attempts',lambda *a:[{'findings':[],'require_center_proximity':False,'name':'offline'}])
    monkeypatch.setattr(fusion,'_select_violation_candidates',lambda *a,**k:([deepcopy(case.evidence)],[]))
    selected,_,review=fusion._localize_violation(case.provider,case.qwen,case.image,case.violation,.35,128,96)
    assert len(selected)==1
    assert selected[0]['localization_status']=='localized_by_sam3'
    assert selected[0]['review_required'] is True and review[0]['review_required'] is True
    assert selected[0]['sam3_refined'] is False


def test_independent_verification_is_bound_to_actual_region_not_file_presence(case):
    geometry=fusion._measure_region_mask(case.region,128,96)
    case.evidence['candidate_region_verification']={'scope':'candidate_mask','verified':True,'mask_digest':geometry['mask_digest'],'bbox':geometry['bbox']}
    result=reviewed(case)
    assert result['sam3_refine_status']=='retained' and result['sam3_refined'] is False
    assert fusion._candidate_region_verified(result) is True
    assert result['review_required'] is False
    result['candidate_region_verification']['mask_digest']='stale'
    assert not fusion._candidate_region_verified(result)


@pytest.mark.parametrize('body,status,reason', [
    ({'regions':[]},'unknown','missing_outcome'),
    ({'regions':[{'bbox':{'x':1,'y':1,'w':3,'h':3}}]},'unknown','missing_outcome'),
    ({'regions':[{'refine_status':'retained','refine_reason':'no_candidates','bbox':{'x':99}}]},'retained','no_candidates'),
    ({'regions':[{'refine_status':'refined','bbox':{}}]},'unknown','malformed_refined_region'),
])
def test_adapter_missing_or_retained_outcome_always_keeps_base(case, api_provider, monkeypatch,body,status,reason):
    captured=[]
    def post(url, json, timeout):
        captured.append(json)
        return httpx.Response(200,json=body,request=httpx.Request('POST',url))
    monkeypatch.setattr(adapter.httpx,'post',post)
    result=api_provider.refine_safety_regions(case.image,[case.region],safety_target_text='fighting group',prompt_bboxes=[BBox(x=25,y=22,w=42,h=42)])[0]
    assert result.status==status and result.reason==reason and result.region==case.region
    assert captured[0]['regions'][0]['bbox']==case.region.bbox.model_dump()
    assert captured[0]['regions'][0]['safety_prompt_bbox']==dict(x=25.,y=22.,w=42.,h=42.)
    assert len(captured)==1


def test_adapter_accepts_explicit_refined_even_when_mask_path_is_unchanged(case, api_provider, monkeypatch):
    item={'refine_status':'refined','refine_reason':'candidate_accepted',**case.region.model_dump()}
    monkeypatch.setattr(adapter.httpx,'post',lambda url,**kw:httpx.Response(200,json={'regions':[item]},request=httpx.Request('POST',url)))
    outcome=api_provider.refine_safety_regions(case.image,[case.region],safety_target_text='fighting group')[0]
    assert outcome.status=='refined' and outcome.region.mask_path==case.region.mask_path


def test_adapter_does_not_fill_new_mask_or_polygon_with_old_geometry(case, api_provider, monkeypatch):
    item={'refine_status':'refined','bbox':case.new_region.bbox.model_dump(),'confidence':.9}
    monkeypatch.setattr(adapter.httpx,'post',lambda url,**kw:httpx.Response(200,json={'regions':[item]},request=httpx.Request('POST',url)))
    outcome=api_provider.refine_safety_regions(case.image,[case.region],safety_target_text='fighting group')[0]
    assert outcome.region.mask_path is None and outcome.region.polygon is None


def test_adapter_http500_raises_instead_of_synthesizing_region(case, api_provider, monkeypatch):
    monkeypatch.setattr(adapter.httpx,'post',lambda url,**kw:httpx.Response(500,request=httpx.Request('POST',url)))
    with pytest.raises(httpx.HTTPStatusError):
        api_provider.refine_safety_regions(case.image,[case.region],safety_target_text='fighting group')


@pytest.mark.parametrize('status',['refined','retained','error','unknown'])
def test_outcome_and_review_survive_to_top_report_and_do_not_add_generic_forward(case, monkeypatch,status):
    moderator=fusion.QwenSAM3SafetyFusionModerator()
    item={**case.evidence,'violation_id':'v1','entity_label_en':'fighting group','sam3_refine_attempted':True,
          'sam3_refine_status':status,'sam3_refine_reason':'test','sam3_refined':status=='refined',
          'review_required':True,'localization_status':'localized_by_sam3'}
    monkeypatch.setattr(moderator._qwen,'moderate',lambda *a:PictureModerationResult(is_safe=False,categories=[SafetyCategory.GRAPHIC_VIOLENCE],scores={'graphic_violence':.9},provider='offline',metadata={'violations':[case.violation]}))
    monkeypatch.setattr(fusion,'_run_violation_localization',lambda *a:([item],[],[{'review_required':True}]))
    moderation=moderator.moderate(case.image)
    assert moderation.metadata['review_required'] is True
    orchestrator=PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    finding=orchestrator._moderation_to_findings(moderation)[0]
    assert finding.metadata['sam3_refine_status']==status
    assert finding.metadata['sam3_refine_reason']=='test' and finding.metadata['review_required'] is True
    assert not orchestrator._should_refine_with_segmentation(finding)
    original=finding.region.model_copy(deep=True)
    altered=finding.model_copy(deep=True);altered.region=case.new_region
    orchestrator._merge_refined_regions([finding],[altered])
    assert finding.region==original


@pytest.mark.parametrize('body', [None, [], 'invalid', {'regions': None}])
def test_adapter_malformed_envelope_is_unknown_not_refined(case, api_provider, monkeypatch, body):
    monkeypatch.setattr(adapter.httpx, 'post', lambda url, **kw: httpx.Response(
        200, content=json.dumps(body), request=httpx.Request('POST', url)))
    outcomes = api_provider.refine_safety_regions(case.image, [case.region], safety_target_text='fighting group')
    assert len(outcomes) == 1
    assert outcomes[0].status == 'unknown' and outcomes[0].region == case.region


def test_adapter_explicit_error_outcome_is_preserved(case, api_provider, monkeypatch):
    body = {'regions': [{'refine_status': 'error', 'refine_reason': 'upstream_error'}]}
    monkeypatch.setattr(adapter.httpx, 'post', lambda url, **kw: httpx.Response(
        200, json=body, request=httpx.Request('POST', url)))
    outcome = api_provider.refine_safety_regions(case.image, [case.region], safety_target_text='fighting group')[0]
    assert outcome.status == 'error' and outcome.reason == 'upstream_error'
    assert outcome.region == case.region


@pytest.mark.parametrize('required', [False, True])
def test_redact_only_policy_preserves_explicit_safety_review_requirement(case, required):
    from pathlib import Path
    from picture.domain.enums import DecisionType
    from picture.domain.policy import ConfigurablePolicyEngine

    engine = ConfigurablePolicyEngine(Path(__file__).resolve().parents[1] / 'configs')
    finding = PictureFinding(
        finding_type=FindingType.SAFETY, category='graphic_violence', label='fighting group',
        score=.9, region=case.region,
        metadata={'decision_hint': 'redact_only', 'review_required': required})
    policy = engine.evaluate([finding], None, 'default_cn_enterprise')
    assert policy.decision == DecisionType.PASS_REDACTED
    assert policy.review_required is required
    assert policy.model_dump(mode='json')['review_required'] is required
