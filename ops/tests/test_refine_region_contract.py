"""Offline safety-refine request/result contracts; no model or network calls."""
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException
from PIL import Image, ImageDraw

from ops import sam3_api as sam


@pytest.fixture
def case(tmp_path, monkeypatch):
    image = Image.new('RGB', (64, 64), 'white')
    image_path = tmp_path / 'input.png'
    image.save(image_path)
    mask_path = tmp_path / 'base.png'
    mask = Image.new('L', image.size)
    ImageDraw.Draw(mask).rectangle((10, 12, 29, 35), fill=255)
    mask.save(mask_path)
    pixels = np.asarray(mask) > 0
    calls = []
    resets = []
    processor = SimpleNamespace(
        set_confidence_threshold=lambda *a, **k: None,
        reset_all_prompts=lambda state: resets.append(True),
    )
    monkeypatch.setattr(sam, '_get_runtime', lambda: {'processor': processor, 'device': 'cpu'})
    monkeypatch.setattr(sam, '_image_state', lambda *a: (image, {'backbone_out': {}}))
    monkeypatch.setattr(sam, '_inference_context', sam.nullcontext)

    def forward(processor, state, box, target):
        calls.append((box, target))
        return {'boxes': [[10, 12, 30, 36]], 'scores': [.9], 'masks': [pixels]}

    monkeypatch.setattr(sam, '_run_refine_prompt', forward)
    region = dict(bbox=dict(x=10, y=12, w=20, h=24), mask_path=str(mask_path),
                  safety_refine_mode='target_preserving', safety_target_text='fighting group')
    return SimpleNamespace(image=image, image_path=str(image_path), mask_path=mask_path,
                           pixels=pixels, region=region, calls=calls, resets=resets)


def run(case, **changes):
    region = {**case.region, **changes}
    result = sam._refine_locked(sam.RefineRequest(image_path=case.image_path, regions=[sam.RegionModel(**region)]))
    return result['regions'][0]


def test_prompt_is_separate_from_reference_and_selection_base(case):
    item = run(case, safety_prompt_bbox=dict(x=42, y=40, w=10, h=8))
    assert case.calls == [([47/64, 44/64, 10/64, 8/64], 'fighting group')]
    assert item['refine_status'] == 'refined'
    assert item['bbox'] == case.region['bbox']
    assert item['mask_path'] != str(case.mask_path)
    assert item['refine_audit']['candidates'][0]['coverage'] == 1
    assert len(case.resets) == 1


def test_no_candidates_returns_base_not_prompt(case, monkeypatch):
    monkeypatch.setattr(sam, '_run_refine_prompt', lambda *a: {})
    item = run(case, safety_prompt_bbox=dict(x=42, y=40, w=10, h=8))
    assert item['bbox'] == case.region['bbox']
    assert item['mask_path'] == str(case.mask_path)
    assert item['refine_status'] == 'retained'
    assert item['refine_reason'] == 'no_candidates'
    assert item['refine_audit']['candidate_count'] == 0


@pytest.mark.parametrize('problem,reason', [
    ('missing', 'reference_mask_unreadable'), ('corrupt', 'reference_mask_unreadable'),
    ('empty', 'reference_mask_empty'), ('shape', 'reference_mask_size_mismatch'),
    ('box', 'reference_bbox_mask_mismatch'), ('nan', 'invalid_reference_bbox'),
])
def test_invalid_reference_is_retained_but_never_called_refined(case, problem, reason):
    changes = {}
    if problem == 'missing':
        changes['mask_path'] = str(case.mask_path.with_name('missing.png'))
    elif problem == 'corrupt':
        case.mask_path.write_text('not an image')
    elif problem == 'empty':
        Image.new('L', (64, 64)).save(case.mask_path)
    elif problem == 'shape':
        Image.new('L', (32, 32), 255).save(case.mask_path)
    elif problem == 'box':
        changes['bbox'] = dict(x=12, y=12, w=20, h=24)
    else:
        changes['bbox'] = dict(x=float('nan'), y=12, w=20, h=24)
    item = run(case, **changes)
    assert item['refine_status'] == 'retained'
    assert item['refine_reason'] == reason
    assert not case.calls


@pytest.mark.parametrize('bbox', [dict(x=1,y=1,w=0,h=2), dict(x=float('nan'),y=1,w=2,h=2)])
def test_invalid_prompt_does_not_mutate_reference(case, bbox):
    item = run(case, safety_prompt_bbox=bbox)
    assert item['refine_status'] == 'retained'
    assert item['refine_reason'] == 'invalid_prompt_bbox'
    assert item['bbox'] == case.region['bbox']
    assert not case.calls


def test_execution_error_remains_http500_and_cleans_prompt_state(case, monkeypatch):
    def fail(*args):
        raise RuntimeError('intentional forward failure')
    monkeypatch.setattr(sam, '_run_refine_prompt', fail)
    with pytest.raises(HTTPException) as error:
        run(case)
    assert error.value.status_code == 500
    assert len(case.resets) == 1


def test_saved_mask_failure_is_not_refined(case, monkeypatch):
    monkeypatch.setattr(sam, '_save_mask', lambda *a: None)
    item = run(case)
    assert item['refine_status'] == 'retained'
    assert item['refine_reason'] == 'mask_not_saved'
    assert item['mask_path'] == str(case.mask_path)


def test_generic_ocr_branch_does_not_acquire_safety_semantics(case):
    region = {**case.region, 'safety_refine_mode': '', 'safety_target_text': '',
              'safety_prompt_bbox': dict(x=42,y=40,w=10,h=8),
              'text_prompt': 'printed text characters', 'refine_mode': 'text_region'}
    item = run(case, **region)
    assert 'refine_status' not in item
    assert case.calls[0] == ([20/64, 24/64, 20/64, 24/64], '')


def test_audit_is_bounded_and_keeps_original_thresholds(case):
    tiny = np.zeros((64, 64), dtype=bool)
    tiny[20:22, 20:22] = True
    audit = {}
    index = sam._refine_candidate_index(
        [[10,12,30,36]]+[[20,20,22,22]]*69, [.8]+[.99]*69,
        [case.pixels]+[tiny]*69, sam.BBoxModel(**case.region['bbox']),
        safety=True, original_mask=case.pixels, audit=audit,
    )
    assert index == 0
    assert audit['candidate_count'] == 70 and audit['evaluated_count'] == 64
    assert len(audit['candidates']) == 64
    assert audit['rejections'] == {'base_coverage_below_threshold': 63}
    assert audit['selected_index'] == 0


def test_empty_candidate_without_reference_mask_is_not_refined(case, monkeypatch):
    # Box-only references are supported, but do not authorize an empty new mask.
    monkeypatch.setattr(sam, '_run_refine_prompt', lambda *a: {
        'boxes': [[10, 12, 30, 36]], 'scores': [.9], 'masks': [np.zeros((64, 64), dtype=bool)]})
    item = run(case, mask_path='')
    assert item['refine_status'] == 'retained'
    assert item['refine_reason'] == 'no_acceptable_candidate'
    assert item['bbox'] == case.region['bbox'] and not item['mask_path']
    assert item['refine_audit']['rejections']['invalid_or_empty_mask'] == 1
