"""Compact OCR consumers retain exact text, blocks and evidence coordinates."""
import json

import pytest

from picture.domain.models import BBox, OCRLayoutResult, OCRTextBlock
from picture.providers import text_compliance as tc


def ocr_for(texts):
    return OCRLayoutResult(text_blocks=[
        OCRTextBlock(text=text, bbox=BBox(x=20, y=20 + index * 50, w=200, h=40), confidence=.95)
        for index, text in enumerate(texts)
    ], metadata={"image_width": 1000, "image_height": 1000})


@pytest.mark.parametrize("texts", [[], [""], ["姓名：张文博"], [" 姓名：张文博\n电话：13900001234 ", "", "第二页"],
                                  ["中文😀e\u0301", "  ", "A\r\nB\tC"], ["相同文本", "相同文本"]])
def test_compact_index_is_equal_without_unused_character_dictionaries(texts):
    ocr = ocr_for(texts)
    original = ocr.model_dump()
    full = tc._build_ocr_audit_index(ocr)
    compact = tc._build_ocr_audit_index(ocr, include_offsets=False)
    assert compact == {**full, "offset_map": []}
    assert "".join(entry["char"] for entry in full["offset_map"]) == full["text"]
    assert [entry["index"] for entry in full["offset_map"]] == list(range(len(full["text"])))
    assert ocr.model_dump() == original


def test_package_and_region_mapping_use_compact_mode_without_changing_evidence(tmp_path, monkeypatch):
    phone = "13900001234"
    ocr = ocr_for([phone, phone])
    baseline = tc._build_ocr_audit_index(ocr)
    calls = []
    original = tc._build_ocr_audit_index

    def compact_only(value, *, include_offsets=True):
        calls.append(include_offsets)
        assert not include_offsets
        return original(value, include_offsets=include_offsets)

    monkeypatch.setattr(tc, "_build_ocr_audit_index", compact_only)
    package = tc._write_ocr_text_package(ocr, run_id="test", work_dir=tmp_path)
    record = json.loads(package.read_text(encoding="utf-8"))
    assert record["text"] == baseline["text"]
    assert tc._build_ocr_block_spans(ocr) == baseline["block_spans"]
    layout = [json.loads(line) for line in (package.parent / "ocr_layout_blocks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["text"], r["start"], r["end"]) for r in layout] == [
        (r["text"], r["start"], r["end"]) for r in baseline["block_spans"]]
    regions = [tc._map_text_to_region(phone, ocr, start=start, end=start + 11) for start in (0, 12)]
    assert regions[0].bbox.y < regions[1].bbox.y
    # 映射器直接复用无逐字字典的实例索引，不要求通过旧包装器重复构建。
    assert calls == [False, False]


def test_empty_pipeline_does_not_build_a_character_map_or_call_a_model(tmp_path, monkeypatch):
    original = tc._build_ocr_audit_index
    calls = []

    def compact_only(value, *, include_offsets=True):
        calls.append(include_offsets)
        assert not include_offsets
        return original(value, include_offsets=include_offsets)

    monkeypatch.setattr(tc, "_build_ocr_audit_index", compact_only)
    assert tc.run_text_pipeline_for_ocr(ocr_for([]), profile="privacy_only", run_id="empty", work_dir=tmp_path) == []
    assert calls == [False]
