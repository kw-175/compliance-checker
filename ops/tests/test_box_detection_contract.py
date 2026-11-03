"""Geometry discovery is distinct from preserving/refining an old mask."""
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from ops import sam3_api as sam
from picture.providers.vision import sam3_api as client


@pytest.fixture
def case(tmp_path,monkeypatch):
    image=Image.new('RGB',(100,80),'white');path=tmp_path/'image.png';image.save(path)
    one=np.zeros((80,100),dtype=bool);one[20:30,10:40]=True
    two=np.zeros((80,100),dtype=bool);two[40:60,50:70]=True
    state={'backbone_out':{'language_features':'stale'}}
    resets=[];calls=[]
    def reset(current):
        current['backbone_out'].pop('language_features',None);resets.append(1)
    processor=SimpleNamespace(reset_all_prompts=reset,set_confidence_threshold=lambda *a,**k:None)
    monkeypatch.setattr(sam,'_get_runtime',lambda:{'processor':processor,'device':'cpu'})
    monkeypatch.setattr(sam,'_image_state',lambda *a:(image,state))
    monkeypatch.setattr(sam,'_inference_context',sam.nullcontext)
    def forward(processor,state,box,text):
        assert text=='' and 'language_features' not in state['backbone_out']
        calls.append(box)
        return {'boxes':[[10,20,40,30],[50,40,70,60]],'scores':[.4,.9],'masks':[one,two]}
    monkeypatch.setattr(sam,'_run_refine_prompt',forward)
    request=sam.BoxDetectRequest(image_path=str(path),box_prompts=[sam.BoxPromptModel(prompt_id='target',category='dangerous',
        bbox=sam.BBoxModel(x=25,y=20,w=20,h=20),threshold=.35)])
    return SimpleNamespace(request=request,calls=calls,resets=resets,one=one,two=two)


def test_returns_multiple_candidates_raw_scores_and_can_extend_beyond_prompt(case):
    result=sam._box_detect_locked(case.request)
    assert [item['score'] for item in result['detections']]==[.9,.4]
    assert result['detections'][1]['bbox']=={'x':10.,'y':20.,'w':30.,'h':10.}
    assert all(item['mask_path'] for item in result['detections'])
    assert all(item['box_prompt_id']=='target' for item in result['detections'])
    assert case.calls==[[.35,.375,.2,.25]] and len(case.resets)==2


def test_budget_caps_candidates_not_selecting_only_index_zero(case):
    case.request.max_candidates_per_prompt=1
    result=sam._box_detect_locked(case.request)
    assert len(result['detections'])==1
    assert result['detections'][0]['model_candidate_index']==1


@pytest.mark.parametrize('box', [dict(x=-1,y=1,w=5,h=5),dict(x=90,y=1,w=20,h=5),dict(x=1,y=1,w=0,h=5),dict(x=float('nan'),y=1,w=5,h=5)])
def test_invalid_hint_cannot_become_a_fallback_region(case,box):
    case.request.box_prompts[0].bbox=sam.BBoxModel(**box)
    result=sam._box_detect_locked(case.request)
    assert not result['detections'] and not case.calls
    assert result['metadata']['box_audit'][0]['reason']=='invalid_box_or_threshold'


def test_no_mask_is_not_replaced_with_prompt_rectangle(case,monkeypatch):
    monkeypatch.setattr(sam,'_run_refine_prompt',lambda *a:{'boxes':[[10,20,40,30]],'scores':[.9]})
    assert sam._box_detect_locked(case.request)['detections']==[]


def test_runtime_error_always_cleans_prompt_state(case,monkeypatch):
    def fail(*a):raise RuntimeError('synthetic')
    monkeypatch.setattr(sam,'_run_refine_prompt',fail)
    with pytest.raises(RuntimeError):sam._box_detect_locked(case.request)
    assert len(case.resets)==2


def test_client_uses_box_endpoint_and_no_reference_mask_or_input_score(monkeypatch,tmp_path):
    @contextmanager
    def permit(*a,**k):yield SimpleNamespace(remaining=lambda:2.)
    monkeypatch.setattr(client,'model_permit',permit)
    calls=[]
    def post(url,**kwargs):
        calls.append((url,kwargs['json']))
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:{'detections':[]})
    monkeypatch.setattr(client.httpx,'post',post)
    provider=client.SAM3APIVisionDetector(base_url='http://not-called')
    result=provider.detect_with_boxes('image',[{'prompt_id':'v','category':'dangerous','bbox':{'x':1,'y':2,'w':3,'h':4}}])
    assert result==[] and calls[0][0].endswith('/v1/sam3/box-detect')
    prompt=calls[0][1]['box_prompts'][0]
    assert set(prompt)=={'prompt_id','category','bbox','threshold'}
