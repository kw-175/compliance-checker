import copy

import pytest
from PIL import Image
from video.application import clip_moderator as clip
from video.domain.models import FrameReference
from ops import qwen35_video_adapter as adapter


def setup_frame(tmp_path,size=(480,360)):
    path=tmp_path/'frame.png'; Image.new('RGB',size,'white').save(path)
    return FrameReference(frame_index=0,pts_ms=0,image_uri=str(path),metadata={'duration_ms':250})


def run(monkeypatch,tmp_path,primary,secondary=None,size=(480,360)):
    frame=setup_frame(tmp_path,size)
    window={'window_id':'clip','start_ms':0,'end_ms':250,'frame_ids':[frame.frame_id]}
    calls=[]
    def post(config,payload):
        calls.append(payload)
        return copy.deepcopy(primary if len(calls)==1 else (secondary or {'instances':[]}))
    monkeypatch.setattr(clip,'_post_json',post)
    risks,audits=clip.moderate_clip_windows([frame],[window],clip.ClipModerationConfig(max_frames=1))
    return risks,audits,calls


def event(bbox,**extra):
    return {'category':'physical_conflict','confidence':.95,'start_time':0,'end_time':.25,
            'instances':[{'category':'conflict_region','confidence':.9,'keyframes':[{'frame_index':0,'bbox':bbox,**extra}]}]}


@pytest.mark.parametrize('bbox',[[420,450,850,950],[1,1,float('nan'),2],[1,1,float('inf'),2],[-1,1,5,5],[480,1,2,2],[1,1,-5,2],[True,1,2,2]])
def test_invalid_primary_box_triggers_one_bounded_fallback_no_track(monkeypatch,tmp_path,bbox):
    risks,audits,calls=run(monkeypatch,tmp_path,{'events':[event(bbox)]})
    assert len(calls)==2
    assert not any(r.source_modality=='video_object' for r in risks)
    assert len(risks)==1 and risks[0].metadata['review_required'] is True
    assert audits[0]['localization_attempts']


def test_explicit_conflicting_coordinate_protocol_not_guessed(monkeypatch,tmp_path):
    risks,_,calls=run(monkeypatch,tmp_path,{'coordinate_format':'xyxy_1000','events':[event([10,10,40,40])]})
    assert len(calls)==2
    assert not any(r.regions for r in risks)


def test_invalid_secondary_keeps_unknown_event_no_interpolation(monkeypatch,tmp_path):
    risks,_,calls=run(monkeypatch,tmp_path,{'events':[event([420,450,850,950])]}, {'instances':event([420,450,850,950])['instances']})
    assert len(calls)==2 and len(risks)==1
    assert risks[0].metadata['review_required'] is True
    assert not risks[0].regions


def test_valid_box_single_call_and_encoded_canvas_mapping(monkeypatch,tmp_path):
    risks,_,calls=run(monkeypatch,tmp_path,{'events':[event([76.8,38.4,153.6,76.8])]},size=(1600,800))
    assert len(calls)==1
    frame=calls[0]['frames'][0]
    assert (frame['width'],frame['height'],frame['original_width'],frame['original_height'])==(768,384,1600,800)
    region=next(r for r in risks if r.source_modality=='video_object').regions[0]
    assert region['bbox']==pytest.approx({'x':160.,'y':80.,'w':320.,'h':160.})
    assert region['coordinate_validation']['input_format']=='xywh_pixels'


def test_only_tiny_float_edge_tolerance_is_allowed(monkeypatch,tmp_path):
    risks,_,calls=run(monkeypatch,tmp_path,{'events':[event([400,300,80.0000001,60.0000001])]})
    assert len(calls)==1
    obj=next(r for r in risks if r.regions)
    assert obj.regions[0]['bbox']['w']==80
    assert obj.regions[0]['coordinate_validation']['edge_adjusted'] is True


def test_adapter_forwards_actual_canvas_dimensions():
    payload=adapter.build_chat_payload({'coordinate_format':'xywh_pixels','frames':[{'frame_index':0,'timestamp':0,'image_base64':'aGVsbG8=','width':480,'height':360}]})
    text=' '.join(item['text'] for item in payload['messages'][1]['content'] if item['type']=='text')
    assert 'width=480' in text and 'height=360' in text




def test_large_edge_overrun_is_rejected_not_clamped(monkeypatch,tmp_path):
    risks,_,calls=run(monkeypatch,tmp_path,{'events':[event([400,300,80.01,60])]})
    assert len(calls)==2 and not any(r.regions for r in risks)


def test_explicit_bad_frame_identity_cannot_default_to_first_frame(monkeypatch,tmp_path):
    item=event([10,10,20,20]); item['instances'][0]['keyframes'][0]['frame_index']=99
    risks,_,calls=run(monkeypatch,tmp_path,{'events':[item]})
    assert len(calls)==2 and not any(r.regions for r in risks)


def test_raw_primary_and_secondary_preserve_invalid_boxes_and_frame_identity(monkeypatch,tmp_path):
    primary={'events':[event([420,450,850,950])]}
    primary['events'][0]['instances'][0]['keyframes'][0]['frame_index']=99
    secondary={'instances':event([420,450,850,950])['instances']}
    secondary['instances'][0]['keyframes'][0]['frame_index']=42
    risks,audits,calls=run(monkeypatch,tmp_path,primary,secondary)
    assert len(calls)==2 and not any(r.regions for r in risks)
    audit=audits[0]; attempt=audit['localization_attempts'][0]
    assert audit['raw_response']==primary
    assert attempt['raw_response']==secondary
    assert audit['raw_response']['events'][0]['instances'][0]['keyframes'][0]['frame_index']==99
    assert attempt['raw_response']['instances'][0]['keyframes'][0]['bbox']==[420,450,850,950]
    for validated in (audit['validated_response'],attempt['validated_response']):
        assert validated['coordinate_validation_errors'][0]['reason']=='invalid_format_frame_or_bounds'
    assert 'bbox' not in attempt['validated_response']['instances'][0]['keyframes'][0]


def test_raw_primary_keeps_encoded_values_while_validated_response_is_scaled(monkeypatch,tmp_path):
    primary={'events':[event([76.8,38.4,153.6,76.8])]}
    risks,audits,calls=run(monkeypatch,tmp_path,primary,size=(1600,800))
    assert len(calls)==1
    audit=audits[0]
    assert audit['raw_response']==primary
    raw=audit['raw_response']['events'][0]['instances'][0]['keyframes'][0]
    validated=audit['validated_response']['events'][0]['instances'][0]['keyframes'][0]
    assert raw['bbox']==[76.8,38.4,153.6,76.8] and raw['frame_index']==0
    assert validated['bbox']==pytest.approx([160.,80.,320.,160.])
    assert next(r for r in risks if r.regions).regions[0]['bbox']['x']==pytest.approx(160.)


def test_raw_secondary_keeps_encoded_values_while_validated_response_is_scaled(monkeypatch,tmp_path):
    primary={'events':[{'category':'physical_conflict','confidence':.95,'start_time':0,'end_time':.25}]}
    secondary={'instances':event([76.8,38.4,153.6,76.8])['instances']}
    risks,audits,calls=run(monkeypatch,tmp_path,primary,secondary,size=(1600,800))
    assert len(calls)==2
    attempt=audits[0]['localization_attempts'][0]
    assert attempt['raw_response']==secondary
    assert attempt['validated_response']['instances'][0]['keyframes'][0]['bbox']==pytest.approx([160.,80.,320.,160.])
    assert next(r for r in risks if r.regions).regions[0]['bbox']['x']==pytest.approx(160.)
