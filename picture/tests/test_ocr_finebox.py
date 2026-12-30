"""细框的 offset、双层几何、缓存、回退和实际写图契约。无模型调用。"""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from PIL import Image
from picture.domain.enums import FindingType
from picture.domain.models import PictureFinding
from picture.domain.ocr_instances import bind_findings
from picture.domain.ocr_finebox import MODEL_REVISION, execution_region_matches, select_words
from picture.providers.ocr import finebox
from picture.application.services import build_redaction_operations, run_redaction
from picture.providers.redaction.opencv_redactor import OpenCVRedactor
from picture.tests.test_ocr_original_instances import ocr, finding


def create_image(tmp_path, color='white'):
    path=tmp_path/f'{color}.png';Image.new('RGB',(400,300),color).save(path)
    return path


def response(socket,png,timeout):
    import io
    w,h=Image.open(io.BytesIO(png)).size
    words=['订','餐','电','话','8216692'];edges=[0,.15,.25,.35,.45,1]
    return {'text':'订餐电话8216692','score':.99,'model_revision':MODEL_REVISION,'crop_width':w,'crop_height':h,
            'words':[{'text':text,'polygon':[[edges[i]*(w-1),0],[edges[i+1]*(w-1),0],[edges[i+1]*(w-1),h-1],[edges[i]*(w-1),h-1]]} for i,text in enumerate(words)]}


@pytest.fixture(autouse=True)
def clear_cache():
    finebox._cache.clear()


def run(path,items,recognize=response,**kw):
    kw.setdefault('timeout_seconds',60.0)
    return finebox.refine_findings(path,items,socket_path='/not-used',recognize=recognize,**kw)


def test_phone_finebox_preserves_original_and_uses_exact_derived_geometry(tmp_path):
    image=create_image(tmp_path);items=bind_findings([finding()],ocr());original=items[0].model_dump(mode='json')
    summary=run(image,items,audit_path=tmp_path/'audit.json')
    assert summary['accepted_instances']==1
    assert items[0].region.model_dump(mode='json')==original['region']
    assert items[0].metadata['ocr_original_polygon']==original['metadata']['ocr_original_polygon']
    ops=build_redaction_operations(items,{})
    assert len(ops)==1 and ops[0].metadata['ocr_finebox_execution']
    assert ops[0].region.bbox.w<items[0].region.bbox.w
    assert execution_region_matches(ops[0].region,ops[0].metadata,400,300)
    assert [list(p) for p in ops[0].region.polygon.points]==items[0].metadata['ocr_finebox_polygons'][0]
    assert json.loads((tmp_path/'audit.json').read_text())['instances'][0]['status']=='accepted'


def test_repeated_word_uses_second_explicit_offset_not_first_find():
    words=[{'text':c,'polygon':[]} for c in '🙂目标与目标']
    selected=select_words('🙂目标与目标',words,[{'text':'目标','start':4,'end':6}])
    assert [w['start'] for w in selected]==[4,5]


@pytest.mark.parametrize('hit',[{'text':'6692','start':7,'end':11},{'text':'8216692','start':0,'end':7}])
def test_partial_number_group_or_offset_mismatch_falls_back(tmp_path,hit):
    items=bind_findings([finding()],ocr());items[0].metadata['ocr_hit_fragments']=[hit]
    result=run(create_image(tmp_path),items)
    assert result['fallback_instances']==1
    ops=build_redaction_operations(items,{})
    assert ops[0].region==items[0].region
    assert not ops[0].metadata.get('ocr_finebox_execution')


@pytest.mark.parametrize('fault',['text','coordinates','revision','score'])
def test_invalid_response_uses_original_not_guessed_box(tmp_path,fault):
    def bad(*args):
        r=response(*args)
        if fault=='text':r['text']='订餐电话8216693'
        if fault=='coordinates':r['words'][-1]['polygon'][0][0]=-10
        if fault=='revision':r['model_revision']='other'
        if fault=='score':r['score']=float('nan')
        return r
    items=bind_findings([finding()],ocr());result=run(create_image(tmp_path),items,bad)
    assert result['fallback_instances']==1
    assert build_redaction_operations(items,{})[0].region==items[0].region


def test_unavailable_cpu_worker_falls_back_without_changing_semantic_action(tmp_path):
    def unavailable(*args):raise TimeoutError('busy')
    items=bind_findings([finding()],ocr());result=run(create_image(tmp_path),items,unavailable)
    assert result['fallback_instances']==1 and items[0].metadata['ocr_action']=='redact'
    assert len(build_redaction_operations(items,{}))==1


@pytest.mark.parametrize('action',['retain','manual_review','drop'])
def test_only_final_approved_redactions_invoke_finebox(tmp_path,action):
    items=bind_findings([finding(action=action)],ocr())
    result=run(create_image(tmp_path),items,lambda *a:pytest.fail('not an approved redaction'))
    assert result['eligible_instances']==0


def test_whole_instance_hit_skips_unnecessary_inference(tmp_path):
    items=bind_findings([finding('订餐电话8216692',0,11)],ocr())
    result=run(create_image(tmp_path),items,lambda *a:pytest.fail('full original already selected'))
    assert result['instances'][0]['status']=='whole_instance'
    assert build_redaction_operations(items,{})[0].region==items[0].region


def test_multiple_different_fragments_one_inference_and_distinct_operations(tmp_path):
    first=finding('餐',1,2);second=finding('话',3,4).model_copy(update={'category':'person_name'})
    items=bind_findings([first,second],ocr());calls=[]
    def counted(*args):calls.append(1);return response(*args)
    result=run(create_image(tmp_path),items,counted)
    ops=build_redaction_operations(items,{})
    assert result['accepted_instances']==1 and len(calls)==1
    assert len(ops)==2 and ops[0].region!=ops[1].region


def test_cache_bound_to_image_and_model_not_same_text(tmp_path):
    calls=[]
    def counted(*args):calls.append(1);return response(*args)
    white=create_image(tmp_path);black=create_image(tmp_path,'black')
    for p in [white,white,black]:run(p,bind_findings([finding()],ocr()),counted)
    assert len(calls)==2


@pytest.mark.parametrize('backend',['_redact_opencv','_redact_pillow'])
def test_finebox_renderer_only_changes_selected_polygon(tmp_path,backend):
    pytest.importorskip('cv2');image=create_image(tmp_path);items=bind_findings([finding()],ocr());run(image,items)
    ops=build_redaction_operations(items,{})
    output=tmp_path/'redacted.png';getattr(OpenCVRedactor(),backend)(str(image),ops,str(output))
    actual=Image.open(output)
    assert actual.getpixel((35,60))==(255,255,255)
    assert actual.getpixel((230,45))==(0,0,0)
    ops[0].region.bbox.x+=1
    with pytest.raises(ValueError):getattr(OpenCVRedactor(),backend)(str(image),ops,str(output))


def test_geometry_mutation_is_not_accepted_as_another_finebox(tmp_path):
    items=bind_findings([finding()],ocr());run(create_image(tmp_path),items)
    op=build_redaction_operations(items,{})[0];op.region.polygon.points[0]=(1.,1.)
    assert not execution_region_matches(op.region,op.metadata,400,300)


def test_image_budget_exhaustion_does_not_queue_inference(tmp_path):
    items=bind_findings([finding()],ocr())
    result=run(create_image(tmp_path),items,lambda *a:pytest.fail('budget expired'),timeout_seconds=1e-9)
    assert result['fallback_instances']==1
    assert items[0].metadata['ocr_finebox_status']=='fallback'


def test_phone_box_cutting_a_digit_falls_back_to_original_ocr_instance(tmp_path):
    from PIL import ImageDraw

    image = create_image(tmp_path)
    data = ocr(polygon=[[0, 0], [300, 0], [300, 40], [0, 40]])
    items = bind_findings([finding()], data)
    canvas = Image.open(image).copy()
    ImageDraw.Draw(canvas).rectangle((128, 6, 148, 34), fill="black")
    canvas.save(image)

    def clipped(socket, png, timeout):
        reply = response(socket, png, timeout)
        assert 128 < reply['words'][-1]['polygon'][0][0] < 148
        return reply

    summary = run(image, items, clipped)
    assert summary['fallback_instances'] == 1
    assert 'phone_glyph_clipped' in items[0].metadata['ocr_finebox_reason']
    assert build_redaction_operations(items, {})[0].region == items[0].region


@pytest.mark.parametrize("reply_text,score,accept", [
    ("64327985", .99, True), ("64327986", .99, False), ("64327985", .5, False),
])
def test_phone_separator_requires_exact_recrop(tmp_path, reply_text, score, accept):
    import io
    from PIL import ImageDraw

    label, digits = "服务电话", "64327985"
    raw = label + ": " + digits
    line = [[0, 0], [300, 0], [300, 40], [0, 40]]
    items = bind_findings([finding(digits, 6, 14)], ocr(raw, line))
    image = create_image(tmp_path)
    canvas = Image.open(image).copy()
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((16, 6, 124, 34), fill="black")
    draw.rectangle((141, 6, 287, 34), fill="black")
    canvas.save(image)
    calls = []

    def recognize(socket, png, timeout):
        w, h = Image.open(io.BytesIO(png)).size
        calls.append(w)
        if len(calls) == 1:
            words = [{"text": label + "：", "polygon": [[0, 0], [125, 0], [125, 39], [0, 39]]},
                     {"text": digits, "polygon": [[145, 0], [268, 0], [268, 39], [145, 39]]}]
            return dict(text=label + "：" + digits, words=words, model_revision=MODEL_REVISION,
                        score=.99, crop_width=w, crop_height=h)
        return dict(text=reply_text, score=score, model_revision=MODEL_REVISION, crop_width=w, crop_height=h)

    run(image, items, recognize)
    assert len(calls) == 2 and calls[1] < calls[0]
    op, = build_redaction_operations(items, {})
    assert execution_region_matches(op.region, op.metadata, 400, 300)
    if accept:
        assert op.metadata["ocr_finebox_refinement"] == "verified_phone_suffix"
        assert 124 < op.region.bbox.x < 141
        assert op.region.bbox.x + op.region.bbox.w == 300
    else:
        assert op.region == items[0].region


def test_nested_phone_must_be_contained_unique_and_verified(tmp_path):
    import cv2
    import io

    digits = "64327985"
    original = [[0, 0], [300, 0], [300, 100], [0, 100]]
    inner = [[20, 54], [240, 57], [240, 94], [20, 93]]
    row, = bind_findings([finding(digits, 0, 8)], ocr(digits, inner))
    image = cv2.imread(str(create_image(tmp_path)))
    def recognize(png):
        w, h = Image.open(io.BytesIO(png)).size
        return dict(model_revision=MODEL_REVISION, text=digits, score=.96, crop_width=w, crop_height=h)
    assert finebox._nested_phone(digits, original, {"a": [row]}, image, recognize) == inner
    assert finebox._nested_phone(digits, original, {"a": [row]}, image,
                                 lambda png: dict(recognize(png), text="wrong")) is None
    second, = bind_findings([finding(digits, 0, 8)], ocr(digits, [[10, 8], [220, 8], [220, 39], [10, 39]]))
    assert finebox._nested_phone(digits, original, {"a": [row], "b": [second]}, image, recognize) is None
    assert finebox._nested_phone(digits, inner, {"b": [second]}, image, recognize) is None
    row.metadata["ocr_redaction_approved"] = False
    assert finebox._nested_phone(digits, original, {"a": [row]}, image, recognize) is None
