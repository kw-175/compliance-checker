"""Bounded text-first pure-visual localization for the eleven-check contract."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import threading
import time
from PIL import Image, ImageChops, ImageFilter

from picture.domain.visual_geometry import image_digest, measure, prepare_candidate_mask
from picture.domain.visual_safety import CONTRACT


@dataclass
class Budget:
    deadline: float
    review_limit: int = 6
    reviews: int = 0
    calls: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def remaining(self) -> float:
        return max(0.,self.deadline-time.monotonic())

    def begin_call(self) -> float:
        with self.lock:
            timeout = self.remaining()
            if timeout <= 0:
                raise TimeoutError("Visual review deadline exceeded")
            self.calls += 1
            return timeout

    def reserve_review(self) -> bool:
        with self.lock:
            if self.reviews >= self.review_limit or self.remaining() <= 0:
                return False
            self.reviews += 1
            return True


def _views(image_path, region, target, geometry, source_digest):
    """Same crop twice: highlighted real mask and mask-only pixels, no new inference."""
    with Image.open(image_path) as source:
        image=source.convert('RGB')
    with Image.open(region.mask_path) as source:
        mask=source.convert('L').point(lambda value:255 if value else 0)
    b=region.bbox
    x1,y1,x2,y2=b.x,b.y,b.x+b.w,b.y+b.h
    rough=target.get('rough_bbox')
    if rough:
        x1,y1,x2,y2=min(x1,rough[0]),min(y1,rough[1]),max(x2,rough[0]+rough[2]),max(y2,rough[1]+rough[3])
    px,py=max(8.,(x2-x1)*.25),max(8.,(y2-y1)*.25)
    crop=(max(0,math.floor(x1-px)),max(0,math.floor(y1-py)),min(image.width,math.ceil(x2+px)),min(image.height,math.ceil(y2+py)))
    rgb,local_mask=image.crop(crop),mask.crop(crop)
    context=Image.composite(Image.blend(rgb,Image.new('RGB',rgb.size,(255,0,0)),.3),rgb,local_mask)
    edges=local_mask.filter(ImageFilter.FIND_EDGES)
    context.paste((255,255,0),(0,0,*context.size),edges)
    isolated=Image.composite(rgb,Image.new('RGB',rgb.size,(96,96,96)),local_mask)
    key=hashlib.sha256((source_digest+geometry['mask_digest']+str(crop)).encode()).hexdigest()[:24]
    directory=Path(image_path).parent/'visual_candidate_views'
    directory.mkdir(exist_ok=True,parents=True)
    paths=[directory/f'{key}-context.png',directory/f'{key}-object.png']
    for path,view in zip(paths,[context,isolated]):
        if not path.exists():
            # Parallel targets may refer to an identical mask. Separate temp names
            # and atomic replacement avoid reading a partially-written view.
            temporary=path.with_name(path.name+f'.{threading.get_ident()}.tmp')
            view.save(temporary,format='PNG');temporary.replace(path)
    return {'context_path':str(paths[0]),'object_path':str(paths[1]),'crop_bbox':list(crop)}


def _candidate(finding, target, source):
    region=finding.region
    return {'category':target['category'],'check_ids':list(target['check_ids']), 'violation_id':target['violation_id'],
        'entity_label_en':target['entity_label_en'],'entity_label_zh':target['entity_label_zh'],
        'label':str(finding.metadata.get('prompt') or target['entity_label_en']),
        'bbox':[region.bbox.x,region.bbox.y,region.bbox.w,region.bbox.h],
        'mask_path':region.mask_path,'confidence':finding.score,'source':source,
        **({'polygon':[list(point) for point in region.polygon.points]} if region.polygon else {})}


def _review_group(candidates, target, source, image_path, qwen, budget, size, digest, audit, seen):
    pending = []
    for finding in candidates:
        try:
            region, geometry = prepare_candidate_mask(
                finding.region, size, target["check_ids"], Path(image_path).parent / "visual_candidate_masks",
            )
        except (ImportError, OSError, ValueError) as exc:
            audit.append({"source": source, "result": "review_error", "error": type(exc).__name__})
            continue
        if region is not finding.region:
            finding = finding.model_copy(update={"region": region})
        valid_score = math.isfinite(finding.score) and 0 <= finding.score <= 1
        row = {"source": source, "score": finding.score if valid_score else None,
               "bbox": finding.region.bbox.model_dump(), **geometry}
        audit.append(row)
        if not geometry.get("valid") or not valid_score:
            row["result"] = "invalid_geometry_or_score"
            continue
        key = geometry["mask_digest"]
        if key in seen:
            row["result"] = "duplicate_mask"
            continue
        seen.add(key)
        if not budget.reserve_review():
            row["result"] = "review_budget_exhausted"
            continue
        candidate_id = hashlib.sha256((digest + key + target["violation_id"]).encode()).hexdigest()[:24]
        try:
            views = _views(image_path, finding.region, target, geometry, digest)
        except Exception as exc:
            row.update(result="review_error", error=type(exc).__name__)
            continue
        row.update(candidate_id=candidate_id, views=views)
        pending.append((finding, geometry, row))

    def review_target(rows):
        # A context crop boundary may lie inside the original image.
        # Use the edge-specific prompt for a batch only when every mask
        # in that batch touches the actual source boundary.
        for _, info, _ in rows:
            x, y, w, h = info["bbox"]
            if x > 0 and y > 0 and x + w < size[0] and y + h < size[1]:
                return target
        return {**target, "touches_image_edge": True}

    batch = getattr(qwen, "verify_visual_candidates", None)
    # Six views in one request caused evidence to leak across candidates in
    # real-model checks. Keep two pairs together and review a third independently.
    batch_size = 2 if callable(batch) and len(pending) >= 2 else 0
    responses = {}
    if batch_size:
        pairs = [{"candidate_id": row["candidate_id"], **row["views"]} for _, _, row in pending[:batch_size]]
        try:
            reviewed = batch(pairs, review_target(pending[:batch_size]), timeout_seconds=budget.begin_call())
            if isinstance(reviewed, dict):
                responses = reviewed
        except Exception as exc:
            audit.append({"source": source, "result": "batch_error", "error": type(exc).__name__})
    accepted = []
    for index, (finding, geometry, row) in enumerate(pending):
        key = row["candidate_id"]
        batched = index < batch_size
        result = responses.get(key) if batched else None
        row["batched"] = batched
        if not isinstance(result, dict) or result.get("candidate_id") != key:
            if batched and not budget.reserve_review():
                row["result"] = "review_budget_exhausted"
                continue
            try:
                views = row["views"]
                result = qwen.verify_visual_candidate(
                    views["context_path"], views["object_path"], review_target([pending[index]]), candidate_id=key,
                    timeout_seconds=budget.begin_call(),
                )
            except Exception as exc:
                row.update(result="review_error", error=type(exc).__name__)
                continue
        if not isinstance(result, dict) or result.get("candidate_id") != key:
            row["result"] = "review_error"
            continue
        evidence = _accept_review(finding, geometry, row, result, target, source, image_path, size, digest)
        if evidence:
            accepted.append(evidence)
    return accepted


def _accept_review(sam_finding, geometry, row, result, target, source, image_path, size, digest):
    key = geometry["mask_digest"]
    candidate_id = row["candidate_id"]
    row["review"] = deepcopy(result)
    accepted=(result.get('is_target') is True and not result.get("review_error")
        and result.get('coverage')=='complete' and result.get('background') in ('none','minor')
        and isinstance(result.get('confidence'),(int,float)) and not isinstance(result.get('confidence'),bool)
        and math.isfinite(result['confidence']) and .5 <= result['confidence'] <= 1.)
    if accepted and (measure(sam_finding.region,*size).get('mask_digest') != key or image_digest(image_path) != digest):
        row['result']='candidate_changed_during_review'
        return None
    row['result']='accepted' if accepted else 'rejected_or_uncertain'
    if not accepted:
        return None
    # Model review is associated with exactly these immutable pixels, not proof
    # from a previous context-only answer. No refinement is performed afterwards.
    evidence=_candidate(sam_finding,target,source)
    evidence.update(visual_region_accepted=True,review_required=False,localization_status='localized_by_sam3_mask',
        visual_mask_digest=key,visual_source_image_digest=digest,region_geometry=geometry,
        candidate_region_verification={'scope':'candidate_mask','candidate_id':candidate_id,
            'mask_digest':key,'source_image_digest':digest,'accepted':True,'review':deepcopy(result)},
        mask_area=geometry['mask_area'],boundary_status='complete',sam3_localization_finalized=True)
    return evidence


def _complete_candidates(items, audit):
    """Only already-accepted complete targets can supersede an accepted submask.

    Never rank an unchecked scene/hand mask by its area. Spatially separate
    instances survive. This is not a class-specific gun heuristic.
    """
    kept=[]
    ordered=sorted(items,key=lambda item:item['mask_area'],reverse=True)
    for item in ordered:
        with Image.open(item['mask_path']) as source:
            pixels=source.convert('L').point(lambda value:255 if value else 0)
        nested=False
        for other in kept:
            with Image.open(other['mask_path']) as source:
                outer=source.convert('L').point(lambda value:255 if value else 0)
            overlap=ImageChops.multiply(pixels,outer).histogram()[255]
            if overlap/max(1,item['mask_area']) >= .98:
                audit.append({'result':'superseded_by_reviewed_complete_target','mask_digest':item['visual_mask_digest'],
                              'selected_mask_digest':other['visual_mask_digest']})
                nested=True;break
        if not nested:kept.append(item)
    return kept



def _bounded_candidates(candidates, audit, source):
    """Keep the existing three-review bound and reserve a whole-object hypothesis.

    Size only selects a hypothesis for semantic review; it never authorizes a
    mask. Use the same rule for text and geometry discovery.
    """
    candidates = sorted(candidates, key=lambda item: item.score if math.isfinite(item.score) else -1., reverse=True)
    if len(candidates) <= 3:
        return candidates, False
    audit.append({'source': source, 'result': 'candidate_budget_exhausted', 'candidate_count': len(candidates)})
    largest = max(range(len(candidates)), key=lambda index: candidates[index].region.bbox.w * candidates[index].region.bbox.h)
    indices = [0, 1, 2 if largest < 3 else largest]
    return [candidates[index] for index in indices], True


def localize(sam3, qwen, image_path, metadata, *, workers=3):
    metadata=deepcopy(metadata)
    targets=metadata.get('visual_targets') or []
    if not targets:
        metadata.update(evidence_regions=[],localized_violations=[],visual_localization_audit={})
        return metadata
    with Image.open(image_path) as image:size=image.size
    digest=image_digest(image_path)
    duration=min(float(getattr(sam3,'_timeout_seconds',180.)),float(getattr(qwen,'_timeout_seconds',120.)))
    budget=Budget(time.monotonic()+duration)
    prompts=[]
    for target in targets:
        for text in target['sam_prompt_texts'][:3]:
            entry={'category':target['category'],'text':text,'threshold':sam3._confidence_threshold}
            if entry not in prompts:prompts.append(entry)
    # One shared full-image text request, reusing SAM3's existing feature cache.
    text_error=''
    try:
        findings=sam3.detect_exact_prompts(image_path,prompts,preserve_candidates=True,timeout_seconds=budget.remaining())
    except Exception as exc:
        findings=[];text_error=type(exc).__name__

    def run(target):
        audit=[];seen=set();accepted=[]
        if text_error:audit.append({'source':'text','result':'request_error','error':text_error})
        candidates=[item for item in findings if item.region is not None and item.category==target['category']
            and str(item.metadata.get('prompt') or '').lower() in target['sam_prompt_texts']]
        candidates, unexamined = _bounded_candidates(candidates, audit, 'text')
        accepted.extend(_review_group(
            candidates, target, 'sam3_text', image_path, qwen, budget, size, digest, audit, seen,
        ))
        if not accepted and target.get('rough_bbox') and budget.remaining()>0:
            box=target['rough_bbox']
            try:
                geometric=sam3.detect_with_boxes(image_path,[{'prompt_id':target['violation_id'],'category':target['category'],
                    'bbox':{'x':box[0],'y':box[1],'w':box[2],'h':box[3]},'threshold':sam3._confidence_threshold}],
                    max_candidates=8,timeout_seconds=budget.remaining())
                geometric = [item for item in geometric if item.region is not None]
                geometric, box_unexamined = _bounded_candidates(geometric, audit, 'box')
                unexamined = unexamined or box_unexamined
                accepted.extend(_review_group(
                    geometric, target, 'sam3_box', image_path, qwen, budget, size, digest, audit, seen,
                ))
            except Exception as exc:
                audit.append({'source':'box','result':'request_error','error':type(exc).__name__})
        elif not accepted:
            audit.append({'source':'box','result':'missing_hint_or_time_budget'})
        accepted=_complete_candidates(accepted,audit)
        unexamined = unexamined or any(
            row.get('result') in {'review_budget_exhausted', 'review_error', 'candidate_changed_during_review'}
            or (row.get('result') == 'accepted' and row.get('requires_hole_review'))
            or bool((row.get('review') or {}).get('review_error')) for row in audit)
        summary={'violation_id':target['violation_id'],'check_ids':target['check_ids'],
                 'review_required':not bool(accepted) or unexamined,'localization_status':'localized_by_sam3_mask' if accepted else 'unlocalized'}
        return target['violation_id'],accepted,summary,audit

    # Preserve the existing bound on localization workers, not shared-Qwen concurrency.
    with ThreadPoolExecutor(max_workers=max(1,min(workers,len(targets)))) as pool:
        outcomes=list(pool.map(run,targets))
    selected=[];by_digest={};summaries=[];audits={}
    for target_id,items,summary,audit in outcomes:
        summaries.append(summary);audits[target_id]=audit
        for item in items:
            key=item['visual_mask_digest']
            if key in by_digest:
                existing=by_digest[key]
                existing['check_ids']=list(dict.fromkeys(existing['check_ids']+item['check_ids']))
                existing.setdefault('source_target_ids',[existing['violation_id']]).append(target_id)
            else:
                selected.append(item);by_digest[key]=item
    metadata.update(evidence_regions=selected,localized_violations=summaries,visual_localization_audit=audits,
        sam3_localized=bool(selected),sam3_localized_count=len(selected),visual_review_calls=budget.calls,
        visual_review_attempts=budget.reviews,
        visual_localization_budget_seconds=duration,
        review_required=bool(metadata.get('review_required')) or any(item['review_required'] for item in summaries))
    return metadata
