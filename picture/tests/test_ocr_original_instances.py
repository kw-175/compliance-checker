"""原始 OCR 实例、命中文字与多边形直通的离线契约测试。"""
from copy import deepcopy
import json
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageDraw

from picture.application.services import build_redaction_operations
from picture.domain.enums import DecisionType, FindingType
from picture.domain.models import BBox, OCRLayoutResult, OCRTextBlock, PictureFinding
from picture.domain.ocr_instances import CONTRACT, bind_findings, instance_index, locked_region_matches
from picture.domain.policy import ConfigurablePolicyEngine
from picture.providers import text_compliance as tc
from picture.providers.redaction.opencv_redactor import OpenCVRedactor

POLYGON = [[24.5, 41.2], [284.1, 23.6], [286.7, 56.4], [26.1, 74.8]]
TEXT = "订餐电话8216692"


def ocr(text=TEXT, polygon=None, *, extra=None):
    points = deepcopy(POLYGON if polygon is None else polygon)
    instances = [{"unit_id":"spot_0","text":text,"polygon":{"points":points},
                  "source":"paddleocr_spotting_rec_poly","confidence":None}]
    instances.extend(extra or [])
    return OCRLayoutResult(text_blocks=[], metadata={"text_instances":instances,"image_width":400,"image_height":300})


def finding(text="8216692", start=4, end=11, action="mask", score=.9):
    return PictureFinding(finding_type=FindingType.TEXT_PII,category="phone_number",text_span=text,score=score,
        metadata={"char_start":start,"char_end":end,"text_pipeline_finding":{"privacy_action":action}})


def engine():
    return ConfigurablePolicyEngine(Path(__file__).resolve().parents[1]/"configs")


def test_partial_hit_preserves_every_original_vertex_and_reports_exact_text(monkeypatch):
    monkeypatch.setattr(tc,"_estimate_sub_bbox_by_weighted_chars",lambda *a:pytest.fail("不允许估算字符框"))
    original=ocr();items=bind_findings([finding()],original)
    assert len(items)==1
    item=items[0]
    assert [list(point) for point in item.region.polygon.points]==POLYGON
    assert item.metadata["ocr_raw_text"]==TEXT
    assert item.metadata["ocr_hit_fragments"]==[{"text":"8216692","start":4,"end":11,"category":"phone_number","reason":""}]
    assert item.metadata["requires_manual_region_review"] is False
    assert item.metadata["redaction_granularity"]=="ocr_instance"
    op=build_redaction_operations(items,{})[0]
    assert locked_region_matches(op.region,op.metadata,400,300)
    assert op.region is not item.region
    assert original.metadata["text_instances"][0]["polygon"]["points"]==POLYGON


def test_long_instance_is_not_reframed_or_forced_to_review():
    text="正常说明"*30+"目标片段"+"正常说明"*30
    start=text.index("目标片段")
    item=bind_findings([finding("目标片段",start,start+4)],ocr(text))[0]
    assert item.region.polygon.points==[tuple(p) for p in POLYGON]
    assert not item.metadata["requires_manual_region_review"]


def test_repeated_text_requires_offsets_and_keeps_second_instance():
    data=ocr("重复内容",extra=[{"unit_id":"spot_1","text":"重复内容","source":"paddleocr_spotting_rec_poly", "polygon":{"points":[[20,150],[150,150],[150,180],[20,180]]}}])
    unresolved=bind_findings([finding("重复内容",None,None)],data)[0]
    assert unresolved.region is None
    assert unresolved.metadata["ocr_resolution_reason"]=="ambiguous_text"
    selected=bind_findings([finding("重复内容",5,9)],data)[0]
    assert selected.region.bbox.y==150
    assert selected.metadata["ocr_hit_fragments"][0]["text"]=="重复内容"


def test_cross_line_hit_keeps_two_original_polygons():
    data=ocr("需要跨",extra=[{"unit_id":"spot_1","text":"行定位","source":"paddleocr_spotting_rec_poly", "polygon":{"points":[[20,150],[150,150],[150,180],[20,180]]}}])
    items=bind_findings([finding("需要跨行定位",0,7)],data)
    assert len(items)==2
    assert len({x.metadata["ocr_instance_id"] for x in items})==2
    assert [x.metadata["ocr_hit_fragments"][0]["text"] for x in items]==["需要跨","行定位"]
    assert len(build_redaction_operations(items,{}))==2


@pytest.mark.parametrize("action",["retain","allow","pass_raw"])
def test_final_allow_has_no_active_finding_or_operation(action):
    assert bind_findings([finding(action=action)],ocr())==[]


@pytest.mark.parametrize("action,decision",[("manual_review",DecisionType.REVIEW),("drop",DecisionType.DROP),("unrecognized_action",DecisionType.REVIEW)])
def test_review_block_unknown_do_not_silently_redact_or_pass(action,decision):
    items=bind_findings([finding(action=action,score=.01)],ocr())
    assert build_redaction_operations(items,{})==[]
    assert engine().evaluate(items,None,"default_cn_enterprise").decision==decision


def test_missing_measured_geometry_retains_risk_but_not_layout_box():
    data=OCRLayoutResult(text_blocks=[OCRTextBlock(text="川味当家\n订餐电话8216692",bbox=BBox(x=0,y=0,w=400,h=300))])
    index=instance_index(data)
    start=index["text"].index("8216692")
    items=bind_findings([finding(start=start,end=start+7)],data)
    assert items[0].region is None
    assert build_redaction_operations(items,{})==[]
    assert engine().evaluate(items,None,"default_cn_enterprise").decision==DecisionType.REVIEW


@pytest.mark.parametrize("poly",[[[0,0],[float("nan"),0],[20,30]],[[0,0],[20,0],[20,0]],[[0,0],[500,0],[500,30],[0,30]]])
def test_invalid_geometry_never_becomes_a_redaction(poly):
    items=bind_findings([finding()],ocr(polygon=poly))
    assert not items[0].metadata["ocr_redaction_approved"]
    assert build_redaction_operations(items,{})==[]


def test_offset_mismatch_does_not_fall_back_to_another_matching_text():
    item=bind_findings([finding(start=0,end=7)],ocr())[0]
    assert item.region is None
    assert item.metadata["ocr_resolution_reason"]=="text_offset_mismatch"


def test_final_allow_artifact_overrides_audit_and_legacy_candidate(tmp_path):
    audit=tmp_path/'audit.jsonl';final=tmp_path/'final.jsonl'
    raw={"finding_id":"same","risk_type":"phone_number","text":"8216692","start":4,"end":11,"privacy_action":"mask","confidence":.99}
    audit.write_text(json.dumps(raw)+'\n')
    final.write_text(json.dumps({"evidence":[{**raw,"privacy_action":"retain"}]})+'\n')
    payload={"metadata":{"artifact_paths":{"privacy_audit":str(audit),"privacy_final_decisions":str(final)}},
             "legacy_decision":{"documents":[{"findings":[{**raw,"finding_type":"privacy"}]}]}}
    assert tc._findings_from_text_payload(payload,ocr())==[]


def test_no_picture_side_name_invention_when_text_service_is_clean(tmp_path):
    audit=tmp_path/'audit.jsonl';audit.write_text('')
    data=ocr("川味当家",extra=[{"text":"订餐电话8216692","polygon":{"points":POLYGON},"source":"paddleocr_spotting_rec_poly"}])
    assert tc._findings_from_text_payload({"metadata":{"artifact_paths":{"privacy_audit":str(audit)}}},data)==[]


def test_same_semantic_payload_projects_to_each_images_own_polygon():
    payload={"legacy_decision":{"documents":[{"findings":[{"finding_type":"privacy","risk_type":"phone_number","text":"8216692","start":4,"end":11,"confidence":.99}]}]}}
    first=tc._findings_from_text_payload(payload,ocr())[0]
    moved=[[x,y+100] for x,y in POLYGON]
    second=tc._findings_from_text_payload(payload,ocr(polygon=moved))[0]
    assert first.metadata["ocr_instance_id"]!=second.metadata["ocr_instance_id"]
    assert second.region.polygon.points==[tuple(p) for p in moved]
    assert first.region.polygon.points==[tuple(p) for p in POLYGON]


def test_multiple_hits_in_same_instance_keep_all_fragments_and_one_operation():
    items=bind_findings([finding(),finding("6692",7,11)],ocr())
    result=tc._dedupe_picture_findings(items)
    assert len(result)==1
    assert {h["text"] for h in result[0].metadata["ocr_hit_fragments"]}=={"8216692","6692"}
    assert len(build_redaction_operations(result,{}))==1


def test_changed_polygon_is_rejected_instead_of_redacting_new_box():
    items=bind_findings([finding()],ocr())
    items[0].region.bbox.w+=100
    assert build_redaction_operations(items,{})==[]
    assert items[0].metadata["requires_manual_region_review"]


@pytest.mark.parametrize("backend",["_redact_opencv","_redact_pillow"])
def test_renderer_preserves_pixels_outside_original_polygon(tmp_path,backend):
    if backend.endswith('opencv'):
        pytest.importorskip('cv2')
    image=Image.new('RGB',(400,300),'white');input_path=tmp_path/'input.png';image.save(input_path)
    ops=build_redaction_operations(bind_findings([finding()],ocr()),{})
    result=tmp_path/'output.png'
    getattr(OpenCVRedactor(),backend)(str(input_path),ops,str(result))
    output=Image.open(result).convert('RGB')
    assert output.getpixel((100,50))==(0,0,0)
    assert output.getpixel((5,5))==(255,255,255)
    assert ops[0].region.polygon.points==[tuple(p) for p in POLYGON]
    # A padding rectangle would alter this pixel; the polygon must not.
    assert output.getpixel((25,25))==(255,255,255)


def test_renderer_refuses_bbox_fallback_for_locked_original_polygon(tmp_path,monkeypatch):
    import picture.providers.redaction.opencv_redactor as module
    pytest.importorskip('cv2')
    image=tmp_path/'input.png';Image.new('RGB',(400,300),'white').save(image)
    ops=build_redaction_operations(bind_findings([finding()],ocr()),{})
    monkeypatch.setattr(module,'_polygon_mask_opencv',lambda *args:None)
    with pytest.raises(ValueError,match='rasterization'):
        OpenCVRedactor()._redact_opencv(str(image),ops,str(tmp_path/'bad.png'))
    assert ops[0].applied is False


def test_raw_instance_artifact_is_saved_without_geometry_repair(tmp_path):
    data=ocr();path=tc._write_ocr_text_package(data,run_id='unit',work_dir=tmp_path)
    saved=json.loads((path.parent/'ocr_raw_instances.json').read_text())
    assert saved['schema']==CONTRACT
    assert saved['raw_instances'][0]['polygon']['points']==POLYGON
    assert saved['raw_instances'][0]['confidence'] is None

@pytest.mark.parametrize("contents",["{broken", "", "[]\n", "{}\n", '{"evidence":null}\n', '{"evidence":[3]}\n'])
def test_corrupt_final_decisions_never_become_clean(tmp_path, contents):
    final=tmp_path/"final.jsonl";final.write_text(contents)
    payload={"metadata":{"artifact_paths":{"privacy_final_decisions":str(final)}}}
    with pytest.raises(ValueError):
        tc._findings_from_text_payload(payload,ocr())


def test_missing_referenced_final_decision_is_failure(tmp_path):
    payload={"metadata":{"artifact_paths":{"privacy_final_decisions":str(tmp_path/"missing")}}}
    with pytest.raises(ValueError):
        tc._findings_from_text_payload(payload,ocr())


def test_final_content_keeps_per_finding_action_and_span_from_audit(tmp_path):
    audit=tmp_path/"audit.jsonl";final=tmp_path/"final.jsonl"
    record={"finding_id":"f","risk_type":"unsafe","span":{"text":"8216692","start":4,"end":11},"action":"mask"}
    audit.write_text(json.dumps(record)+'\n')
    final.write_text(json.dumps({"decision":"P3","evidence":[{"finding_id":"f","risk_type":"unsafe"}]})+'\n')
    payload={"metadata":{"artifact_paths":{"content_safety_audit":str(audit),"content_safety_final_decisions":str(final)}}}
    items=tc._findings_from_text_payload(payload,ocr())
    assert items[0].text_span=="8216692"
    assert items[0].metadata["ocr_action"]=="redact"
    assert len(build_redaction_operations(items,{}))==1


def test_content_restricted_use_p2_is_not_mask_permission():
    item=finding(action="P2").model_copy(update={"finding_type":FindingType.TEXT_CONTENT})
    items=bind_findings([item],ocr())
    assert items[0].metadata["ocr_action"]=="review"
    assert build_redaction_operations(items,{})==[]


def test_final_document_block_without_evidence_remains_block(tmp_path):
    final=tmp_path/"final.jsonl";final.write_text(json.dumps({"decision":"P4","evidence":[]})+'\n')
    items=tc._findings_from_text_payload({"metadata":{"artifact_paths":{"content_safety_final_decisions":str(final)}}},ocr())
    assert len(items)==1 and items[0].region is None
    assert engine().evaluate(items,None,"default_cn_enterprise").decision==DecisionType.DROP


def test_pending_semantic_review_cannot_execute_candidate_mask():
    item=finding()
    item.metadata['text_pipeline_finding']['requires_manual_review']=True
    items=bind_findings([item],ocr())
    assert items[0].metadata['ocr_semantic_review_required']
    assert not items[0].metadata['ocr_redaction_approved']
    assert build_redaction_operations(items,{})==[]
    assert engine().evaluate(items,None,"default_cn_enterprise").decision==DecisionType.REVIEW


def test_failed_output_write_is_not_marked_applied(tmp_path,monkeypatch):
    cv2=pytest.importorskip('cv2')
    from picture.application.services import run_redaction
    image=tmp_path/'input.png';Image.new('RGB',(400,300),'white').save(image)
    ops=build_redaction_operations(bind_findings([finding()],ocr()),{})
    assert ops[0].metadata['execution_status']=='planned'
    monkeypatch.setattr(cv2,'imwrite',lambda *args:False)
    with pytest.raises(OSError):
        run_redaction(OpenCVRedactor(),str(image),ops,str(tmp_path/'output.png'))
    assert not ops[0].applied
    assert ops[0].metadata['execution_status']=='failed'


def test_final_finding_without_governance_action_is_not_mask_permission(tmp_path):
    final=tmp_path/'final.jsonl'
    final.write_text(json.dumps({'evidence':[{'finding_id':'f','risk_type':'phone_number','text':'8216692','start':4,'end':11}]})+'\n')
    items=tc._findings_from_text_payload({'metadata':{'artifact_paths':{'privacy_final_decisions':str(final)}}},ocr())
    assert items[0].metadata['ocr_action']=='unknown'
    assert build_redaction_operations(items,{})==[]
    assert engine().evaluate(items,None,'default_cn_enterprise').decision==DecisionType.REVIEW


def test_merging_same_instance_hits_does_not_erase_semantic_review():
    first=finding();second=finding('6692',7,11)
    second.metadata['text_pipeline_finding']['requires_manual_review']=True
    items=tc._dedupe_picture_findings(bind_findings([first,second],ocr()))
    assert len(items)==1 and len(items[0].metadata['ocr_hit_fragments'])==2
    assert items[0].metadata['ocr_semantic_review_required']
    assert build_redaction_operations(items,{})==[]
    assert engine().evaluate(items,None,'default_cn_enterprise').decision==DecisionType.REVIEW


@pytest.mark.parametrize('profile,active,inactive',[('privacy_only','privacy_final_decisions','content_safety_final_decisions'),('safety_only','content_safety_final_decisions','privacy_final_decisions')])
def test_inactive_text_chain_advertised_path_is_not_a_failure(tmp_path,profile,active,inactive):
    final=tmp_path/'final.jsonl';final.write_text(json.dumps({'evidence':[],'decision':'P0'})+'\n')
    payload={'metadata':{'pipeline_profile':profile,'artifact_paths':{active:str(final),inactive:str(tmp_path/'deliberately-not-generated')}}}
    assert tc._findings_from_text_payload(payload,ocr())==[]


def test_final_action_overrides_initial_privacy_mask():
    item=finding()
    item.metadata['text_pipeline_finding']['final_action']='P0'
    assert bind_findings([item],ocr())==[]
