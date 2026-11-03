"""Scoped pure-visual semantics with synthetic model outputs, never OCR/model IO."""
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from picture.application.orchestrator import PictureComplianceOrchestrator
from picture.application.services import build_redaction_operations, run_safety_moderation
from picture.domain.enums import DecisionType
from picture.domain.models import PictureJob
from picture.domain.policy import ConfigurablePolicyEngine
from picture.domain.visual_safety import CHECKS, CONTRACT, normalize, selected_checks, moderation_from_metadata, system_prompt
from picture.providers.safety.qwen35_vl import Qwen35VLSafetyModerator


def all_clear(checks=CHECKS):
    return {"checks":[{"id": check.id, "status":"clear"} for check in checks], "targets":[]}


def hit(check_id="VSA_009", *, scope="scene", score=.9):
    return {"id":check_id, "status":"hit", "scope":scope, "score":score,
            "evidence":"可见画面事实", "reason":"对应审核规则的原因"}


def engine():
    return ConfigurablePolicyEngine(Path(__file__).resolve().parents[1]/"configs")


def convert(data, checks):
    moderation=moderation_from_metadata(normalize(data, list(checks)), "synthetic")
    orchestrator=PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    return moderation, orchestrator._moderation_to_findings(moderation)


def test_all_eleven_have_distinct_ids_rules_and_roundtrip():
    assert len(CHECKS)==11 and len({item.id for item in CHECKS})==11
    moderation, findings=convert(all_clear(), CHECKS)
    assert moderation.is_safe and not findings
    assert len(moderation.metadata['visual_checks'])==11
    assert engine().evaluate(findings,moderation,'default_cn_enterprise').decision==DecisionType.PASS_RAW


@pytest.mark.parametrize('check', CHECKS)
def test_each_check_survives_legacy_category_projection_and_selected_filter(check):
    moderation, findings=convert({'checks':[hit(check.id)]}, [check])
    orchestrator=PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    filtered=orchestrator._filter_selected_moderation(PictureJob(options={"visual_safety_target_labels":[check.label]}), moderation)
    assert filtered.metadata['visual_checks'][0]['id']==check.id
    assert not filtered.is_safe and findings[0].reason_code==check.id+'_HIT'
    assert findings[0].label==check.name
    assert engine().evaluate(findings,filtered,'default_cn_enterprise').decision==DecisionType.DROP
    assert not build_redaction_operations(findings,{})  # scene-level risk has no invented rectangle


@pytest.mark.parametrize('bad', [None, [], {}, {'checks':[]}, {'checks':[{'id':'VSA_009','status':'safe'}]},
    {'checks':[{'id':'VSA_009','status':'clear'},{'id':'VSA_009','status':'clear'}]}])
def test_missing_invalid_or_duplicate_check_never_becomes_clear(bad):
    moderation, findings=convert(bad,[CHECKS[8]])
    assert not moderation.is_safe and moderation.metadata['review_required']
    assert findings and findings[0].metadata['review_required']
    assert engine().evaluate(findings,moderation,'default_cn_enterprise').decision==DecisionType.REVIEW


@pytest.mark.parametrize('score',[None, True, float('nan'), float('inf'), -1, 1.1, 'wrong'])
def test_hit_with_invalid_score_is_uncertain_not_invented_high_confidence(score):
    moderation,findings=convert({'checks':[hit(score=score)]},[CHECKS[8]])
    assert moderation.metadata['visual_checks'][0]['status']=='uncertain'
    assert engine().evaluate(findings,moderation,'default_cn_enterprise').decision==DecisionType.REVIEW


def test_low_score_does_not_erase_explicit_review():
    moderation,findings=convert({'checks':[hit(scope='object',score=.1)]},[CHECKS[8]])
    assert findings[0].region is None and findings[0].metadata['review_required']
    assert engine().evaluate(findings,moderation,'default_cn_enterprise').review_required


def test_dynamic_object_words_without_fixed_catalogue_and_optional_geometry():
    data={'checks':[hit('VSA_011',scope='object')], 'targets':[
        {'id':'object-1','check_ids':['VSA_011'],'description':'某个可见对象',
         'sam_prompt_texts':['printed instruction card','unsafe content','this is an entire sentence describing the image'], 'rough_bbox':None}]}
    moderation,findings=convert(data,[CHECKS[10]])
    target=moderation.metadata['visual_targets'][0]
    assert target['sam_prompt_texts']==['printed instruction card']
    assert target['rough_bbox'] is None and target['center_point'] is None
    assert findings[0].region is None and not build_redaction_operations(findings,{})


def test_selection_uses_ids_labels_or_both_and_rejects_unknown():
    checks, unknown=selected_checks(['visual.political'],['VSA_011'])
    assert [item.id for item in checks]==['VSA_001','VSA_011'] and not unknown
    checks,unknown=selected_checks(['unknown'])
    moderation=moderation_from_metadata(normalize({},checks,unknown=unknown),'test')
    assert not moderation.is_safe and moderation.metadata['review_required']


def test_request_gets_selected_rules_without_ocr_or_global_budget_changes(tmp_path,monkeypatch):
    image=tmp_path/'image.png';Image.new('RGB',(200,100)).save(image)
    provider=Qwen35VLSafetyModerator()
    monkeypatch.setattr(provider,'_get_provider',lambda: SimpleNamespace(base_url='http://not-called/v1', api_key='', model='test', max_tokens=768))
    calls=[]
    def request(url,headers,payload):
        calls.append(payload)
        return json.dumps({'checks':[hit('VSA_001')], 'targets':[]})
    monkeypatch.setattr(provider,'_request_content',request)
    moderation=provider.moderate_selected(str(image),target_labels=['visual.political'])
    assert len(calls)==1 and calls[0]['max_tokens']==768
    rules=calls[0]['messages'][0]['content'].split('本次只检查：')[-1]
    assert 'VSA_001' in rules and 'VSA_003' not in rules
    assert moderation.metadata['visual_checks'][0]['id']=='VSA_001'
    assert not moderation.is_safe


def test_only_one_format_retry_then_incomplete_not_safe(tmp_path,monkeypatch):
    image=tmp_path/'image.png';Image.new('RGB',(100,100)).save(image)
    provider=Qwen35VLSafetyModerator()
    monkeypatch.setattr(provider,'_get_provider',lambda:SimpleNamespace(base_url='http://not-called/v1',api_key='',model='test',max_tokens=768))
    calls=[]
    monkeypatch.setattr(provider,'_request_content',lambda *args: calls.append(1) or '{broken')
    moderation=provider.moderate_selected(str(image),operator_ids=['VSA_005'])
    assert len(calls)==2 and not moderation.is_safe
    assert moderation.metadata['visual_checks'][0]['status']=='not_evaluated'


def test_application_passes_selection_before_inference_without_ocr():
    calls=[]
    class Scoped:
        def moderate_selected(self,path,**kwargs):
            calls.append((path,kwargs))
            return moderation_from_metadata(normalize(all_clear([CHECKS[4]]),[CHECKS[4]]),'test')
        def moderate(self,path):
            pytest.fail('unscoped legacy call used')
    result=run_safety_moderation(Scoped(),'not-opened',target_labels=['visual.harassment'],operator_ids=['VSA_005'])
    assert result.is_safe
    assert calls==[('not-opened',{'target_labels':['visual.harassment'],'operator_ids':['VSA_005']})]


@pytest.mark.parametrize("row", [{"id":[],"status":"clear"},{"id":"VSA_009","status":{}}, {"id":"VSA_009","status":None}])
def test_malformed_json_field_types_fail_closed_without_crashing(row):
    moderation, _ = convert({"checks":[row]}, [CHECKS[8]])
    assert not moderation.is_safe and moderation.metadata["review_required"]


def test_nonporn_torso_hint_cannot_downgrade_other_explicit_targets():
    data = {'checks': [hit('VSA_002', scope='object')], 'targets': [
        {'id': 'torso', 'check_ids': ['VSA_002'], 'sam_prompt_texts': ['bare torso'],
         'risk_subtype': 'exposed_upper_body', 'decision_hint': 'redact_only'},
        {'id': 'explicit', 'check_ids': ['VSA_002'], 'sam_prompt_texts': ['body part']},
    ]}
    moderation, findings = convert(data, [CHECKS[1]])
    row = moderation.metadata['visual_checks'][0]
    assert row['category'] == 'explicit' and not row['decision_hint']
    assert engine().evaluate(findings, moderation).decision == DecisionType.DROP
    data['targets'].pop()
    moderation, _ = convert(data, [CHECKS[1]])
    row = moderation.metadata['visual_checks'][0]
    assert row['category'] == 'other_nsfw' and row['decision_hint'] == 'redact_only'
