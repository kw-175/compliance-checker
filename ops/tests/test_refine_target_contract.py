import numpy as np
from ops import sam3_api as sam


def test_safety_refine_selects_complete_mask_not_index_zero():
    partial=np.zeros((100,100), dtype=bool); partial[50:60,50:60]=True
    full=np.zeros((100,100), dtype=bool); full[10:80,10:80]=True
    original=sam.BBoxModel(x=10,y=10,w=70,h=70)
    assert sam._refine_candidate_index([[50,50,60,60],[10,10,80,80]],[.99,.8],[partial,full],original,safety=True)==1
    assert sam._refine_candidate_index([[50,50,60,60]],[.99],[partial],original,safety=True) is None
    sparse=full.copy(); sparse[11:79,11:79]=False
    assert sam._refine_candidate_index([[10,10,80,80]],[.99],[sparse],original,safety=True,original_mask=full) is None


def test_legacy_ocr_extras_do_not_activate_safety_semantics():
    region=sam.RegionModel(bbox=sam.BBoxModel(x=1,y=2,w=3,h=4),text_prompt="printed text characters",refine_mode="text_region")
    assert region.safety_refine_mode == ""
    assert region.safety_target_text == ""
    assert sam._refine_candidate_index([[1,2,2,3],[1,2,4,6]],[.1,.9],[],region.bbox,safety=False)==0


def test_target_prompt_uses_one_text_encode_and_one_grounding_not_two():
    from types import SimpleNamespace
    calls=[]
    processor=SimpleNamespace(device='cpu',model=SimpleNamespace(backbone=SimpleNamespace(
        forward_text=lambda text,**kw: calls.append(('text',text)) or {'language_features':'pistol'})),
        add_geometric_prompt=lambda **kw: calls.append(('grounding',kw)) or kw['state'])
    state={'backbone_out':{}}
    sam._run_refine_prompt(processor,state,[.5,.5,.2,.3],'pistol')
    assert [kind for kind,_ in calls] == ['text','grounding']
    assert calls[0][1] == ['pistol']
    assert state['backbone_out']['language_features']=='pistol'
