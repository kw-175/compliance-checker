"""Evidence identity preserves every distinct object/occurrence for display."""
import pytest

from common.adapters import deduplicate_evidence_units, picture_finding_to_evidence
from common.enums import Modality
from common.evidence import AudioTimeSpan, EvidenceUnit, ImageRegion, TextSpan, VideoTimeRegion
from picture.domain.enums import FindingType
from picture.domain.models import PictureFinding


def evidence(**kwargs):
    defaults = dict(modality=Modality.VIDEO, category="pii", sub_category="face",
                    source_id="video-1", doc_id="doc-1", confidence=.7)
    return EvidenceUnit(**{**defaults, **kwargs})


def video(x=10, frame="frame-1", start=0):
    return VideoTimeRegion(start_ms=start, end_ms=start + 1000, frame_id=frame,
                           region=ImageRegion(x=x, y=20, w=30, h=40))


@pytest.mark.parametrize("change", [
    {"source_id": "video-2"}, {"doc_id": "doc-2"}, {"modality": Modality.PICTURE},
    {"category": "safety"}, {"sub_category": "badge"},
    {"video_region": video(x=80)}, {"video_region": video(frame="frame-2")},
    {"video_region": video(start=2000)},
])
def test_distinct_source_object_or_category_is_not_dropped(change):
    first = evidence(video_region=video())
    second = evidence(**{**{"video_region": video()}, **change})
    assert deduplicate_evidence_units([first, second]) == [first, second]


@pytest.mark.parametrize("extra", [
    {"video_region": video()}, {"image_region": ImageRegion(x=10, y=10, w=20, h=20)},
    {"audio_span": AudioTimeSpan(start_ms=0, end_ms=1000)},
])
def test_ocr_text_offsets_do_not_hide_other_location_dimensions(extra):
    first = evidence(text_span=TextSpan(start=0, end=11), **extra)
    second = evidence(text_span=TextSpan(start=0, end=11))
    assert len(deduplicate_evidence_units([first, second])) == 2


def test_two_video_targets_survive_even_with_identical_ocr_offsets():
    items = [evidence(text_span=TextSpan(start=0, end=11), video_region=video(x=x)) for x in (10, 80)]
    assert deduplicate_evidence_units(items) == items


def test_missing_locations_do_not_merge_unrelated_picture_findings():
    findings = [PictureFinding(finding_type=FindingType.TEXT_PII, category="phone_number",
        score=.9, metadata={"char_start": offset, "char_end": offset + 11}) for offset in (0, 12)]
    items = [picture_finding_to_evidence(f) for f in findings]
    assert len(deduplicate_evidence_units(items)) == 2
    # Repeated delivery of the same ID is still one finding.
    assert len(deduplicate_evidence_units([items[0], items[0].model_copy(deep=True)])) == 1


def test_exact_duplicate_keeps_best_confidence_and_original_order_without_mutation():
    low = evidence(video_region=video(), confidence=.4, metadata={"provider_data": [1]})
    other = evidence(video_region=video(x=80))
    high = evidence(video_region=video(), confidence=.9)
    snapshot = low.model_dump()
    assert deduplicate_evidence_units([low, other, high]) == [high, other]
    assert low.model_dump() == snapshot
    assert deduplicate_evidence_units([low, low.model_copy()]) == [low]


def test_region_shape_is_part_of_identity():
    rectangle = ImageRegion(x=0, y=0, w=10, h=10)
    triangle = rectangle.model_copy(update={"polygon_points": [(0, 0), (10, 0), (5, 10)]})
    items = [evidence(image_region=shape) for shape in (rectangle, triangle)]
    assert len(deduplicate_evidence_units(items)) == 2


def test_source_and_document_are_separate_key_fields():
    span = TextSpan(start=0, end=11)
    first = evidence(source_id="a|b", doc_id="c", text_span=span)
    second = evidence(source_id="a", doc_id="b|c", text_span=span)
    assert len(deduplicate_evidence_units([first, second])) == 2


def test_empty_evidence():
    assert deduplicate_evidence_units([]) == []
