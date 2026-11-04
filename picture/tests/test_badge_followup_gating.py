"""The keyword-based badge retry must respect the visual-object master gate."""
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from picture.application.orchestrator import PictureComplianceOrchestrator
from picture.application.use_cases import create_orchestrator
from picture.domain.enums import FindingType, JobStatus
from picture.domain.models import BBox, OCRLayoutResult, PictureFinding, PictureJob, RegionMask, SourceSpec
from picture.infra.config import PictureSettings
from picture.infra.repository import InMemoryJobRepository


@pytest.fixture
def followup():
    calls = []
    badge = PictureFinding(finding_type=FindingType.VISION_OBJECT, category='badge', score=.9,
        region=RegionMask(bbox=BBox(x=10,y=10,w=30,h=20),confidence=.9))
    other = PictureFinding(finding_type=FindingType.VISION_OBJECT,category='face',score=.9)
    def detect(image_path, target_types=None):
        calls.append((image_path,target_types))
        return [badge,other]
    app = PictureComplianceOrchestrator.__new__(PictureComplianceOrchestrator)
    app._vision = SimpleNamespace(name='synthetic', detect=detect)
    def run(options, *, existing=None, text='姓名牌 工号 EMP-1234', ocr_present=True):
        job = PictureJob(source=SourceSpec(uri='not-read.png'), options=options)
        ocr = SimpleNamespace(full_text=text) if ocr_present else None
        return app._badge_textual_followup(job,'not-read.png',existing or [],ocr)
    return SimpleNamespace(run=run,calls=calls,badge=badge)


@pytest.mark.parametrize('options', [
    {'enable_visual_sensitive_object_detection':False},
    {'disable_visual_sensitive_objects':True},
    {'disable_visual_sensitive_objects':True,'enable_visual_sensitive_object_detection':True},
    {'enable_total_compliance':False,'ordinary_dataset_enabled':False},
    {'enable_visual_sensitive_object_detection':False,'enable_total_compliance':True,'ordinary_dataset_enabled':True},
    {'enable_visual_sensitive_object_detection':False,'disable_visual_sensitive_objects':True},
])
def test_disabled_master_gate_blocks_keyword_followup(followup, options):
    assert followup.run(options) == []
    assert followup.calls == []
    assert 'badge_textual_followup' not in followup.badge.metadata


@pytest.mark.parametrize('options', [
    {'enable_visual_sensitive_object_detection':True,'enable_total_compliance':False,'ordinary_dataset_enabled':False},
    {},
    {'enable_total_compliance':False,'ordinary_dataset_enabled':True},
    {'enable_total_compliance':True,'ordinary_dataset_enabled':False},
])
def test_enabled_gate_preserves_badge_only_retry(followup, options):
    result = followup.run({**options,'visual_sensitive_object_types':['badge']})
    assert followup.calls == [('not-read.png',['badge'])]
    assert result == [followup.badge]
    assert result[0].metadata['badge_textual_followup'] is True


@pytest.mark.parametrize('condition', ['badge_not_selected','already_detected','no_ocr','no_keyword','empty_text'])
def test_existing_badge_retry_conditions_still_apply(followup, condition):
    options = {'enable_visual_sensitive_object_detection':True,'visual_sensitive_object_types':['badge']}
    kwargs = {}
    if condition=='badge_not_selected':options['visual_sensitive_object_types']=['face']
    if condition=='already_detected':kwargs['existing']=[followup.badge]
    if condition=='no_ocr':kwargs['ocr_present']=False
    if condition=='no_keyword':kwargs['text']='普通文字，没有牌卡线索'
    if condition=='empty_text':kwargs['text']=''
    assert followup.run(options,**kwargs) == []
    assert followup.calls == []


@pytest.mark.parametrize('flags', [
    {'enable_visual_sensitive_object_detection':False},
    {'enable_visual_sensitive_object_detection':True,'disable_visual_sensitive_objects':True},
])
def test_entire_image_chain_cannot_revive_disabled_vision_from_ocr(tmp_path, flags):
    settings = PictureSettings(_env_file=None,work_dir=tmp_path/'work',storage_base_path=tmp_path/'storage',
        policy_config_dir=Path(__file__).resolve().parents[1]/'configs',ocr_provider='mock',pii_provider='mock',
        text_compliance_provider='none',safety_provider='mock',vision_provider='mock',segmentation_provider='mock')
    app = create_orchestrator(settings,InMemoryJobRepository())
    calls=[]
    def detect(image_path,target_types=None):
        calls.append((image_path,target_types))
        return []
    app._vision=SimpleNamespace(name='synthetic',detect=detect)
    app._ocr=SimpleNamespace(name='synthetic OCR',analyze=lambda *a,**kw:OCRLayoutResult(
        full_text='姓名牌 工号 EMP-1234',metadata={'valid_text':True}))
    image=tmp_path/'input.png'
    Image.new('RGB',(100,80),'white').save(image)
    job=PictureJob(source=SourceSpec(uri=str(image)),options={
        'picture_mode':'comprehensive','disable_ocr':False,
        'enable_text_privacy_detection':False,'enable_text_content_detection':False,
        'enable_visual_safety_detection':False,**flags})
    result=app.execute(job)
    assert result.status != JobStatus.FAILED, result.error
    assert result.ocr_result is not None and '工号' in result.ocr_result.full_text
    assert calls == []
    assert not result.findings and not result.redaction_operations
