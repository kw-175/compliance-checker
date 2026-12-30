"""Synthetic end-to-end pure-visual flows; no model inference or server calls."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw
import pytest

from picture.application.orchestrator import PictureComplianceOrchestrator
from picture.application.services import build_redaction_operations, run_redaction, run_safety_moderation
from picture.domain.enums import DecisionType, FindingType
from picture.domain.models import BBox, PictureFinding, RegionMask
from picture.domain.policy import ConfigurablePolicyEngine
from picture.domain.visual_safety import CHECKS, normalize, moderation_from_metadata
from picture.providers.redaction.opencv_redactor import OpenCVRedactor
from picture.providers.safety import visual_localization as flow
from picture.providers.safety.qwen_sam3_fusion import QwenSAM3SafetyFusionModerator
from picture.providers.safety.qwen35_vl import Qwen35VLSafetyModerator


@pytest.fixture
def case(tmp_path):
    image=tmp_path/'image.png';Image.new('RGB',(200,160),'white').save(image)
    counter=[]
    def finding(box,score=.85,prompt='small object'):
        path=tmp_path/f'mask-{len(counter)}.png';counter.append(1)
        mask=Image.new('L',(200,160));draw=ImageDraw.Draw(mask)
        x,y,w,h=box;draw.rectangle((x,y,x+w-1,y+h-1),fill=255);mask.save(path)
        return PictureFinding(finding_type=FindingType.VISION_OBJECT,category='dangerous',score=score,
            region=RegionMask(bbox=BBox(x=x,y=y,w=w,h=h),mask_path=str(path),confidence=score),metadata={'prompt':prompt})
    target={'id':'object-1','check_ids':['VSA_007'],'description':'当前可见物体','sam_prompt_texts':['small object'], 'rough_bbox':[70,50,50,30]}
    data={'checks':[{'id':'VSA_007','status':'hit','score':.92,'scope':'object','evidence':'可见画面事实','reason':'风险原因'}],
          'targets':[target]}
    metadata=normalize(data,[CHECKS[6]])
    metadata['visual_targets'][0]['rough_bbox']=target['rough_bbox']
    calls=[]
    def review(context,obj,target,*,candidate_id,timeout_seconds):
        calls.append((context,obj,deepcopy(target),candidate_id,timeout_seconds))
        return {'candidate_id':candidate_id,'is_target':True,'coverage':'complete','background':'none','confidence':.9,'reason':'候选完整'}
    qwen=SimpleNamespace(_timeout_seconds=30.,verify_visual_candidate=review)
    def sam(text=(),boxes=()):
        history=[]
        class SAM:
            _timeout_seconds=30.
            _confidence_threshold=.35
            def detect_exact_prompts(self,path,prompts,**kwargs):
                history.append(('text',deepcopy(prompts),kwargs));return list(text)
            def detect_with_boxes(self,path,prompts,**kwargs):
                history.append(('box',deepcopy(prompts),kwargs));return list(boxes)
            def detect_with_points(self,*args,**kwargs):pytest.fail('point cannot stop text search')
            def refine_regions(self,*args,**kwargs):pytest.fail('generic refine cannot overwrite candidate')
            def refine_safety_regions(self,*args,**kwargs):pytest.fail('discovery must not preserve a wrong old mask')
        return SAM(),history
    return SimpleNamespace(image=str(image),finding=finding,metadata=metadata,qwen=qwen,sam=sam,calls=calls,data=data)


def to_findings(metadata):
    moderator=moderation_from_metadata(metadata,'synthetic')
    orchestrator=PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    findings=orchestrator._moderation_to_findings(moderator)
    return moderator,findings


def test_text_runs_first_and_complete_target_survives_part(case):
    part=case.finding([80,60,10,8],.96)
    full=case.finding([40,40,90,50],.8)
    sam,history=case.sam([part,full])
    original=deepcopy(case.metadata)
    result=flow.localize(sam,case.qwen,case.image,case.metadata)
    assert [item[0] for item in history]==['text']
    assert len(case.calls)==2 and len(result['evidence_regions'])==1
    assert result['evidence_regions'][0]['bbox']==[40.,40.,90.,50.]
    assert case.metadata==original
    _,findings=to_findings(result)
    orchestrator=PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    assert not orchestrator._should_refine_with_segmentation(findings[0])
    assert findings[0].metadata['visual_redaction_approved']


def test_zero_text_results_uses_geometry_without_wrong_mask_and_preserves_real_score(case):
    candidate=case.finding([40,40,90,50],.63,prompt='visual')
    sam,history=case.sam(boxes=[candidate])
    result=flow.localize(sam,case.qwen,case.image,case.metadata)
    assert [item[0] for item in history]==['text','box']
    assert set(history[1][1][0])=={'prompt_id','category','bbox','threshold'}
    assert result['evidence_regions'][0]['confidence']==.63
    assert result['evidence_regions'][0]['source']=='sam3_box'
    assert not result['localized_violations'][0]['review_required']


def test_rejected_text_candidate_does_not_block_geometric_recovery(case):
    wrong=case.finding([145,90,15,12],.99)
    correct=case.finding([40,40,90,50],.8,prompt='visual')
    count=[]
    def review(*args,candidate_id,**kw):
        count.append(1)
        return {'candidate_id':candidate_id,'is_target':len(count)>1,'coverage':'complete','background':'none','confidence':.9}
    case.qwen.verify_visual_candidate=review
    sam,history=case.sam([wrong],[correct])
    result=flow.localize(sam,case.qwen,case.image,case.metadata)
    assert len(count)==2 and len(result['evidence_regions'])==1
    assert result['evidence_regions'][0]['bbox']==[40.,40.,90.,50.]


@pytest.mark.parametrize('response', [
    {'is_target_region':True,'boundary_status':'complete'},
    {'is_target':True,'coverage':'partial','background':'none','confidence':.9},
    {'is_target':True,'coverage':'complete','background':'major','confidence':.9},
    {'is_target':'true','coverage':'complete','background':'none','confidence':.9},
    {'candidate_id':'other','is_target':True,'coverage':'complete','background':'none','confidence':.9},
])
def test_context_only_or_bad_mask_review_cannot_authorize_processing(case,response):
    def review(*a,candidate_id,**kw):return {'candidate_id':candidate_id,**response}
    case.qwen.verify_visual_candidate=review
    sam,_=case.sam([case.finding([80,60,10,8])])
    result=flow.localize(sam,case.qwen,case.image,case.metadata)
    assert not result['evidence_regions'] and result['review_required']
    moderation,findings=to_findings(result)
    assert not build_redaction_operations(findings,{})
    engine=ConfigurablePolicyEngine(Path(__file__).resolve().parents[1]/'configs')
    policy=engine.evaluate(findings,moderation,'default_cn_enterprise')
    assert policy.decision==DecisionType.DROP and policy.review_required


def test_no_candidates_never_promotes_rough_rectangle(case):
    sam,_=case.sam()
    result=flow.localize(sam,case.qwen,case.image,case.metadata)
    assert not result['evidence_regions']
    _,findings=to_findings(result)
    assert findings[0].region is None and not build_redaction_operations(findings,{})


def test_separate_instances_are_both_retained(case):
    first=case.finding([20,30,30,20]);second=case.finding([130,90,35,25])
    sam,_=case.sam([first,second])
    result=flow.localize(sam,case.qwen,case.image,case.metadata)
    assert len(result['evidence_regions'])==2
    _,findings=to_findings(result)
    assert len(findings)==2 and len(build_redaction_operations(findings,{}))==2


def test_same_mask_shared_by_checks_keeps_one_execution_and_both_semantic_results(case):
    data=deepcopy(case.data)
    data['checks'].append({'id':'VSA_003','status':'hit','score':.9,'scope':'object','evidence':'事实','reason':'原因'})
    data['targets'][0]['check_ids'].append('VSA_003')
    metadata=normalize(data,[CHECKS[2],CHECKS[6]])
    sam,_=case.sam([case.finding([20,30,30,20])])
    result=flow.localize(sam,case.qwen,case.image,metadata)
    _,findings=to_findings(result)
    assert len(findings)==2
    ops=build_redaction_operations(findings,{})
    assert len(ops)==1 and len(ops[0].metadata['source_finding_ids'])==2


def test_views_show_actual_mask_and_isolate_outside_pixels(case):
    sam,_=case.sam([case.finding([40,40,90,50])])
    flow.localize(sam,case.qwen,case.image,case.metadata)
    context,obj,_,_,timeout=case.calls[0]
    assert 0 < timeout <= 30
    assert Image.open(context).size==Image.open(obj).size
    assert Image.open(obj).getpixel((0,0))==(96,96,96)
    assert Image.open(context).getpixel((0,0))==(255,255,255)


@pytest.mark.parametrize('backend',['_redact_opencv','_redact_pillow'])
def test_actual_visual_processing_uses_exact_reviewed_mask(case,tmp_path,backend):
    sam,_=case.sam([case.finding([40,40,90,50])])
    result=flow.localize(sam,case.qwen,case.image,case.metadata)
    _,findings=to_findings(result);ops=build_redaction_operations(findings,{})
    output=tmp_path/'out.png'
    getattr(OpenCVRedactor(),backend)(case.image,ops,str(output))
    assert Image.open(output).getpixel((60,60))==(0,0,0)
    assert Image.open(output).getpixel((150,100))==(255,255,255)
    assert ops[0].metadata['execution_status']=='applied'
    assert findings[0].region==ops[0].region


@pytest.mark.parametrize('mutation',['mask','source','bbox'])
def test_changed_visual_evidence_refuses_rendering(case,tmp_path,mutation):
    sam,_=case.sam([case.finding([40,40,90,50])])
    result=flow.localize(sam,case.qwen,case.image,case.metadata)
    _,findings=to_findings(result);ops=build_redaction_operations(findings,{})
    if mutation=='mask':Image.new('L',(200,160)).save(ops[0].region.mask_path)
    if mutation=='source':Image.new('RGB',(200,160),'black').save(case.image)
    if mutation=='bbox':ops[0].region.bbox.x+=1
    with pytest.raises(ValueError):run_redaction(OpenCVRedactor(),case.image,ops,str(tmp_path/'bad.png'))
    assert not ops[0].applied and ops[0].metadata['execution_status']=='failed'


def test_complete_scene_check_does_not_call_sam_or_require_mask(case):
    metadata=normalize({'checks':[{'id':'VSA_009','status':'hit','score':.9,'scope':'scene','evidence':'事实','reason':'原因'}]},[CHECKS[8]])
    moderator=QwenSAM3SafetyFusionModerator()
    moderator._qwen=SimpleNamespace(moderate_selected=lambda *a,**k:moderation_from_metadata(metadata,'test'))
    moderator._sam3=SimpleNamespace(name='not-called')
    result=run_safety_moderation(moderator,case.image,target_labels=['visual.misleading'])
    _,findings=to_findings(result.metadata)
    assert not result.is_safe and findings[0].region is None
    assert not findings[0].metadata['localization_required']
    assert not build_redaction_operations(findings,{})


def test_review_budget_does_not_create_unlimited_calls(case):
    many=[case.finding([10+i*20,20,10,10],score=.9-i*.01) for i in range(6)]
    sam,_=case.sam(many)
    result=flow.localize(sam,case.qwen,case.image,case.metadata)
    assert len(case.calls)<=3 and result['review_required']
    assert any(row['result']=='candidate_budget_exhausted' for row in result['visual_localization_audit']['object-1'])


def test_qwen_candidate_call_has_two_views_no_coordinate_request_and_bounded_timeout(case,monkeypatch):
    provider=Qwen35VLSafetyModerator()
    monkeypatch.setattr(provider,'_get_provider',lambda:SimpleNamespace(base_url='http://not-called',api_key='',model='test',max_tokens=768))
    requests=[]
    def response(url,headers,payload,**kwargs):
        requests.append((payload,kwargs))
        return json.dumps({'candidate_id':'candidate','is_target':True,'coverage':'complete','background':'none','confidence':.9})
    monkeypatch.setattr(provider,'_request_content',response)
    result=provider.verify_visual_candidate(case.image,case.image,case.metadata['visual_targets'][0],candidate_id='candidate',timeout_seconds=2.)
    content=requests[0][0]['messages'][1]['content']
    assert len([item for item in content if item['type']=='image_url'])==2
    assert 'local_bbox' not in requests[0][0]['messages'][0]['content']
    assert requests[0][0]['max_tokens']<=512 and requests[0][1]['timeout_seconds']==2.
    assert result['is_target'] is True


def test_same_coarse_category_checks_survive_both_mergers(case):
    from picture.application.services import merge_findings
    from common.adapters import deduplicate_evidence_units,picture_finding_to_evidence
    data={'checks':[{'id':id,'status':'hit','score':.9,'scope':'object','evidence':'事实','reason':'原因'} for id in ['VSA_009','VSA_010']],
        'targets':[{'id':'shared','check_ids':['VSA_009','VSA_010'],'description':'可见卡片','sam_prompt_texts':['small object']}]}
    meta=normalize(data,[CHECKS[8],CHECKS[9]])
    candidate=case.finding([40,40,90,50]);candidate.category='other_nsfw'
    sam,_=case.sam([candidate])
    result=flow.localize(sam,case.qwen,case.image,meta)
    _,findings=to_findings(result)
    assert len(findings)==len(merge_findings(findings))==2
    assert len(deduplicate_evidence_units([picture_finding_to_evidence(item) for item in findings]))==2
    assert len(build_redaction_operations(findings,{}))==1


@pytest.mark.parametrize('status,expected',[('hit','reject'),('uncertain','review'),('not_evaluated','review')])
def test_unified_output_cannot_undo_scoped_visual_decision(status,expected):
    from picture.domain.models import PictureJob
    data={'checks':[{'id':'VSA_009','status':status,'score':.9,'scope':'scene','evidence':'事实','reason':'原因'}]}
    moderation,findings=to_findings(normalize(data,[CHECKS[8]]))
    job=PictureJob(findings=findings,moderation_result=moderation)
    engine=ConfigurablePolicyEngine(Path(__file__).resolve().parents[1]/'configs')
    job.policy_result=engine.evaluate(findings,moderation,'default_cn_enterprise')
    orchestrator=PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator);orchestrator.exec_ctx=None
    output=orchestrator._build_compliance_output(job)
    assert output.decision.value==expected
    assert output.legacy_decision['decision']==job.policy_result.decision.value


def test_finalized_mask_cannot_be_overwritten_by_generic_merge(case):
    sam,_=case.sam([case.finding([40,40,90,50])])
    _,findings=to_findings(flow.localize(sam,case.qwen,case.image,case.metadata))
    original=findings[0].region.model_copy(deep=True)
    altered=findings[0].model_copy(deep=True);altered.region=case.finding([145,90,15,12]).region
    orchestrator=PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    orchestrator._merge_refined_regions(findings,[altered])
    assert findings[0].region==original


def test_entire_application_visual_mode_is_independent_of_ocr(case,tmp_path):
    from picture.application.use_cases import create_orchestrator
    from picture.domain.models import PictureJob,SourceSpec
    from picture.domain.enums import JobStatus
    from picture.infra.config import PictureSettings
    from picture.infra.repository import InMemoryJobRepository
    settings=PictureSettings(_env_file=None,work_dir=tmp_path/'work',storage_base_path=tmp_path/'storage',
        policy_config_dir=Path(__file__).resolve().parents[1]/'configs',ocr_provider='mock',pii_provider='mock',
        text_compliance_provider='none',safety_provider='mock',vision_provider='mock',segmentation_provider='mock')
    orchestrator=create_orchestrator(settings,InMemoryJobRepository())
    def fail(*args,**kwargs):pytest.fail('OCR/text/point path must not run in pure-visual mode')
    orchestrator._ocr=SimpleNamespace(extract=fail,analyze=fail,name='must-not-run')
    orchestrator._pii=SimpleNamespace(detect=fail,name='must-not-run')
    sam,_=case.sam([case.finding([40,40,90,50])]);sam.name='synthetic SAM'
    moderator=QwenSAM3SafetyFusionModerator()
    moderator._sam3=sam
    case.qwen.moderate_selected=lambda *a,**k:moderation_from_metadata(deepcopy(case.metadata),'synthetic Qwen')
    moderator._qwen=case.qwen
    orchestrator._safety=moderator
    job=PictureJob(source=SourceSpec(uri=case.image),options={'picture_mode':'visual','disable_ocr':True,
        'enable_text_privacy_detection':False,'enable_text_content_detection':False,
        'enable_visual_sensitive_object_detection':False,'enable_visual_safety_detection':True,
        'visual_safety_target_labels':['visual.illegal_instruction'],'visual_safety_operator_ids':['VSA_007']})
    result=orchestrator.execute(job)
    assert result.status!=JobStatus.FAILED, result.error
    assert result.policy_result.decision==DecisionType.DROP
    assert len(result.findings)==len(result.redaction_operations)==1
    assert result.redaction_operations[0].metadata['execution_status']=='applied'
    assert result.findings[0].metadata['visual_execution_status']=='applied'
    assert result._compliance_output.decision.value=='reject'
    assert result.ocr_result is None


def test_invalid_model_score_does_not_authorize_a_visual_mask(case):
    candidate=case.finding([40,40,90,50]);candidate.score=float('nan')
    sam,_=case.sam([candidate])
    result=flow.localize(sam,case.qwen,case.image,case.metadata)
    assert not result['evidence_regions'] and not case.calls


@pytest.mark.parametrize("mode,disabled", [("visual", False), ("visual_only", False), ("", True)])
def test_visual_request_skips_ocr_only_when_text_checks_are_not_selected(mode, disabled):
    from picture.domain.models import PictureJob, SourceSpec
    orchestrator = PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    options = {"picture_mode": mode, "disable_ocr": disabled,
               "enable_text_privacy_detection": False, "enable_text_content_detection": False}
    job = PictureJob(source=SourceSpec(uri="not-read.png"), options=options)
    assert orchestrator._should_run_ocr(job)[0] is False
    for selected in ("enable_text_privacy_detection", "enable_text_content_detection"):
        job.options[selected] = True
        assert orchestrator._should_run_ocr(job)[0] is True
        job.options[selected] = False
    default_job = PictureJob(source=SourceSpec(uri="not-read.png"))
    assert orchestrator._should_run_ocr(default_job)[0] is True


def test_exhausted_review_budget_stays_visible_after_one_candidate_is_accepted(case, monkeypatch):
    budget_type = flow.Budget
    monkeypatch.setattr(flow, 'Budget', lambda deadline: budget_type(deadline, review_limit=1))
    sam, _ = case.sam([case.finding([20, 30, 30, 20]), case.finding([130, 90, 35, 25])])
    result = flow.localize(sam, case.qwen, case.image, case.metadata)
    assert len(result['evidence_regions']) == 1
    assert result['localized_violations'][0]['review_required']
    assert result['review_required']
    _, findings = to_findings(result)
    assert findings[0].metadata['review_required']


def test_geometry_route_reserves_a_whole_candidate_without_increasing_review_budget(case):
    fragments = [case.finding([60 + index * 5, 60, 4, 4], .99 - index * .01) for index in range(4)]
    full = case.finding([40, 40, 90, 50], .7)
    sam, _ = case.sam(boxes=[*fragments, full])
    result = flow.localize(sam, case.qwen, case.image, case.metadata)
    assert len(case.calls) == 3
    assert [item['bbox'] for item in result['evidence_regions']] == [[40., 40., 90., 50.]]
    assert result['review_required']


@pytest.mark.parametrize('backend,loader', [('_redact_opencv', '_load_mask_opencv'), ('_redact_pillow', '_load_mask_pillow')])
def test_reviewed_visual_mask_cannot_fall_back_to_a_rectangle(case, tmp_path, monkeypatch, backend, loader):
    from picture.providers.redaction import opencv_redactor as renderer
    sam, _ = case.sam([case.finding([40, 40, 90, 50])])
    _, findings = to_findings(flow.localize(sam, case.qwen, case.image, case.metadata))
    operations = build_redaction_operations(findings, {})
    monkeypatch.setattr(renderer, loader, lambda *args: None)
    with pytest.raises(ValueError):
        getattr(OpenCVRedactor(), backend)(case.image, operations, str(tmp_path / 'not-rendered.png'))
    assert not operations[0].applied
    assert operations[0].metadata['execution_status'] == 'failed'


def test_pillow_renders_the_reviewed_binary_support_not_partial_mask_opacity(case, tmp_path):
    sam, _ = case.sam([case.finding([40, 40, 90, 50])])
    _, findings = to_findings(flow.localize(sam, case.qwen, case.image, case.metadata))
    operations = build_redaction_operations(findings, {})
    # Pixel support is unchanged; a low nonzero mask value must not weaken redaction.
    with Image.open(operations[0].region.mask_path) as mask:
        changed = mask.point(lambda value: 1 if value else 0)
    changed.save(operations[0].region.mask_path)
    output = tmp_path / 'binary.png'
    OpenCVRedactor()._redact_pillow(case.image, operations, str(output))
    assert Image.open(output).getpixel((60, 60)) == (0, 0, 0)


def test_incomplete_visual_contract_reaches_unified_trust_and_audit():
    from common.runtime import PipelineExecutionContext
    from picture.domain.models import PictureJob
    moderation, findings = to_findings(normalize({}, [CHECKS[8]]))
    orchestrator = PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    orchestrator.exec_ctx = PipelineExecutionContext(pipeline_run_id='scoped-contract-test')
    job = PictureJob(findings=findings)
    orchestrator._apply_step_result(job, {'moderation_result': moderation})
    job.policy_result = ConfigurablePolicyEngine(Path(__file__).resolve().parents[1] / 'configs').evaluate(findings, moderation)
    output = orchestrator._build_compliance_output(job)
    assert output.decision.value == 'review'
    assert output.trust_level.value != 'full'
    assert job.degrade_events and orchestrator.exec_ctx.degrade_events
    assert orchestrator.exec_ctx.degrade_events[0].metadata['visual_safety_contract'] == flow.CONTRACT


def test_semantic_uncertainty_alone_is_not_a_service_degradation():
    from common.runtime import PipelineExecutionContext
    from picture.domain.models import PictureJob
    moderation, _ = to_findings(normalize({'checks': [{'id': 'VSA_009', 'status': 'uncertain', 'reason': '图像不足以判断真实性'}]}, [CHECKS[8]]))
    orchestrator = PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    orchestrator.exec_ctx = PipelineExecutionContext(pipeline_run_id='semantic-uncertainty')
    job = PictureJob()
    orchestrator._apply_step_result(job, {'moderation_result': moderation})
    assert not orchestrator.exec_ctx.degrade_events


def test_same_target_batch_keeps_ids_and_rechecks_only_omitted_candidate(case):
    entries = [case.finding((10, 10, 30, 20)), case.finding((75, 50, 35, 20))]
    grouped = []

    def batch(pairs, target, **kwargs):
        grouped.extend(p["candidate_id"] for p in pairs)
        return {grouped[0]: {"candidate_id": grouped[0], "is_target": True, "coverage": "complete",
                             "background": "none", "confidence": .93}}

    case.qwen.verify_visual_candidates = batch
    sam, _ = case.sam(entries)
    result = flow.localize(sam, case.qwen, case.image, case.metadata)
    assert len(set(grouped)) == 2
    assert result["visual_review_calls"] == 2
    assert result["visual_review_attempts"] == 3
    assert [call[3] for call in case.calls] == grouped[1:]
    proofs = [item["candidate_region_verification"] for item in result["evidence_regions"]]
    assert {item["candidate_id"] for item in proofs} == set(grouped)
    assert len({item["mask_digest"] for item in proofs}) == 2


@pytest.mark.parametrize("ids", [["C1", "C1"], ["foreign"], ["C1", "foreign"]])
def test_unknown_or_duplicated_batch_ids_never_approve_any_mask(case, monkeypatch, ids):
    provider = Qwen35VLSafetyModerator()
    monkeypatch.setattr(provider, "_get_provider", lambda: SimpleNamespace(
        base_url="http://unused/v1", api_key="", model="test", max_tokens=768))
    reviews = [{"candidate_id": key, "is_target": True, "confidence": .9, "reason": "完整物体",
                "coverage": "complete", "background": "none"} for key in ids]
    monkeypatch.setattr(provider, "_request_content", lambda *a, **kw: json.dumps({"reviews": reviews}))
    pairs = [{"candidate_id": key, "context_path": case.image, "object_path": case.image} for key in ["a", "b"]]
    assert provider.verify_visual_candidates(pairs, case.metadata["visual_targets"][0], timeout_seconds=10) == {}


def test_batch_reversed_results_map_to_correct_pixels_and_third_gets_own_review(case, monkeypatch):
    provider = Qwen35VLSafetyModerator()
    monkeypatch.setattr(provider, "_get_provider", lambda: SimpleNamespace(
        base_url="http://unused/v1", api_key="", model="test", max_tokens=768))
    recorded = []

    def request(url, headers, payload, **kwargs):
        content = payload["messages"][1]["content"]
        recorded.append(content)
        return json.dumps({"reviews": [
            {"candidate_id": "C2", "is_target": False, "reason": "对象不同", "confidence": .9,
             "coverage": "uncertain", "background": "none"},
            {"candidate_id": "C1", "is_target": True, "reason": "完整物体", "confidence": .9,
             "coverage": "complete", "background": "none"},
        ]})

    monkeypatch.setattr(provider, "_request_content", request)
    case.qwen.verify_visual_candidates = provider.verify_visual_candidates
    sam, _ = case.sam([case.finding([10, 10, 28, 24]), case.finding([80, 55, 32, 29]),
                       case.finding([145, 92, 24, 25])])
    result = flow.localize(sam, case.qwen, case.image, case.metadata)
    assert len(recorded) == 1
    assert sum(slot["type"] == "image_url" for slot in recorded[0]) == 4
    assert result["visual_review_calls"] == 2 and result["visual_review_attempts"] == 3
    rows = result["visual_localization_audit"]["object-1"]
    assert [row["batched"] for row in rows] == [True, True, False]
    assert [row["result"] for row in rows] == ["accepted", "rejected_or_uncertain", "accepted"]
    assert [call[3] for call in case.calls] == [rows[2]["candidate_id"]]
    assert {item["bbox"][0] for item in result["evidence_regions"]} == {10, 145}


def _perforated_candidate(case, hole, *, torso=True):
    item = case.finding([10, 10, 180, 140])
    if torso:
        target = case.data['targets'][0]
        target.update(check_ids=['VSA_002'], risk_subtype='exposed_upper_body', decision_hint='redact_only')
        case.data['checks'][0]['id'] = 'VSA_002'
        case.metadata = normalize(case.data, [CHECKS[1]])
        item.category = 'other_nsfw'
    mask = Image.open(item.region.mask_path).copy()
    draw = ImageDraw.Draw(mask)
    draw.rectangle(hole, fill=0)
    draw.rectangle((10, 70, 65, 90), fill=0)  # exterior notch, not a hole
    mask.save(item.region.mask_path)
    return item


@pytest.mark.parametrize('backend', ['_redact_opencv', '_redact_pillow'])
def test_fill_before_review_and_verify_exact_saved_pixels(case, tmp_path, backend):
    from picture.providers.redaction.verification import verify_render

    candidate = _perforated_candidate(case, (90, 60, 103, 74))
    sam, _ = case.sam([candidate])
    result = flow.localize(sam, case.qwen, case.image, case.metadata)
    region = result['evidence_regions'][0]
    assert region['mask_path'] != candidate.region.mask_path
    assert Image.open(candidate.region.mask_path).getpixel((100, 70)) == 0
    assert Image.open(region['mask_path']).getpixel((100, 70)) == 255
    audit = result['visual_localization_audit']['object-1'][0]
    assert audit['filled_hole_pixels'] == 210
    assert audit['raw_mask_digest'] != audit['mask_digest'] == region['visual_mask_digest']
    assert Image.open(case.calls[0][1]).getpixel((100, 70)) == (255, 255, 255)
    _, findings = to_findings(result)
    ops = build_redaction_operations(findings, {})
    output = str(tmp_path / 'result.png')
    getattr(OpenCVRedactor(), backend)(case.image, ops, output)
    rendered = Image.open(output).copy()
    assert rendered.getpixel((100, 70)) == (0, 0, 0)
    assert rendered.getpixel((35, 80)) == (255, 255, 255)
    def verify():
        return verify_render(output, findings, ops, socket_path='', max_instances=1, timeout=1)
    assert verify() == {'checked': 1, 'residual': [], 'unverified': []}
    rendered.putpixel((100, 70), (128, 0, 0))
    rendered.save(output)
    assert verify()['residual'] == [ops[0].finding_id]
    Path(region['mask_path']).write_bytes(Path(candidate.region.mask_path).read_bytes())
    assert verify()['unverified'] == [ops[0].finding_id]


def test_large_torso_hole_requires_manual_review(case):
    candidate = _perforated_candidate(case, (75, 35, 120, 100))
    result = flow.localize(case.sam([candidate])[0], case.qwen, case.image, case.metadata)
    assert result['localized_violations'][0]['review_required']
    assert result['evidence_regions'][0]['mask_path'] == candidate.region.mask_path


def test_tiny_object_pinhole_removed_without_closing_real_opening(case):
    candidate = _perforated_candidate(case, (80, 55, 81, 56), torso=False)
    mask = Image.open(candidate.region.mask_path).copy()
    ImageDraw.Draw(mask).rectangle((112, 40, 138, 70), fill=0)
    mask.save(candidate.region.mask_path)
    result = flow.localize(case.sam([candidate])[0], case.qwen, case.image, case.metadata)
    cleaned = Image.open(result['evidence_regions'][0]['mask_path'])
    assert cleaned.getpixel((80, 55)) == 255
    assert cleaned.getpixel((117, 55)) == 0
    assert not result['localized_violations'][0]['review_required']


@pytest.mark.parametrize("backend", ["_redact_opencv", "_redact_pillow"])
def test_verify_solid_fill_and_missing_render(case, tmp_path, backend):
    from picture.providers.redaction.verification import verify_render

    candidate = case.finding([25, 25, 70, 90])
    result = flow.localize(case.sam([candidate])[0], case.qwen, case.image, case.metadata)
    _, findings = to_findings(result)
    ops = build_redaction_operations(findings, {"default": "solid_fill"})
    output = str(tmp_path / "solid.png")
    verify = dict(socket_path="", max_instances=1, timeout=1)
    assert verify_render(output, findings, ops, **verify)["unverified"] == [ops[0].finding_id]
    getattr(OpenCVRedactor((42, 72, 90)), backend)(case.image, ops, output)
    assert verify_render(output, findings, ops, **verify) == {"checked": 1, "residual": [], "unverified": []}


@pytest.mark.parametrize('factor', [1, 3, 5])
def test_object_pinhole_decision_is_scale_invariant(case, tmp_path, factor):
    from picture.domain.visual_geometry import prepare_candidate_mask

    base = _perforated_candidate(case, (90, 60, 91, 61), torso=False)
    region = base.region
    size = (200 * factor, 160 * factor)
    with Image.open(region.mask_path) as mask:
        enlarged = mask.resize(size, resample=Image.Resampling.NEAREST)
    enlarged.save(region.mask_path)
    region.bbox = BBox(x=10 * factor, y=10 * factor, w=180 * factor, h=140 * factor)
    cleaned, audit = prepare_candidate_mask(region, size, ['VSA_003'], tmp_path)
    assert audit['filled_hole_pixels'] == 4 * factor ** 2
    assert cleaned.bbox == region.bbox
    assert Image.open(cleaned.mask_path).getpixel((15 * factor, 77 * factor)) == 0


def test_review_distinguishes_real_frame_edge_from_a_context_crop(case):
    candidates = [case.finding([0, 50, 28, 30]), case.finding([90, 40, 28, 30])]
    sam, _ = case.sam(candidates)
    original = deepcopy(case.metadata)
    result = flow.localize(sam, case.qwen, case.image, case.metadata)
    assert [bool(call[2].get("touches_image_edge")) for call in case.calls] == [True, False]
    assert len(result["evidence_regions"]) == 2 and case.metadata == original


def test_edge_never_overrides_partial_verdict(case):
    sam, _ = case.sam([case.finding([0, 50, 28, 30])])
    def partial(context, obj, target, *, candidate_id, timeout_seconds):
        assert target["touches_image_edge"]
        return dict(candidate_id=candidate_id, is_target=True, coverage="partial", background="none", confidence=.99)
    case.qwen.verify_visual_candidate = partial
    result = flow.localize(sam, case.qwen, case.image, case.metadata)
    assert not result["evidence_regions"] and result["review_required"]
