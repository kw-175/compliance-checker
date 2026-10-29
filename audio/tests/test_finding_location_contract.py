"""Display-ready audio findings must carry their timeline precision."""
from types import SimpleNamespace

import pytest

from audio.config.settings import Settings
from audio.models.schemas import TranscriptUnit
from audio.text_api_bridge import AudioTextApiBridgeExecutor

PHONE = "13900001234"


@pytest.fixture
def executor(tmp_path):
    return AudioTextApiBridgeExecutor(settings=Settings(_env_file=None, work_dir=tmp_path),
                                     run_id="location", output_dir=tmp_path / "run")


def source_document(executor, granularity="segment", speakers=("", "")):
    units = [TranscriptUnit(unit_id=f"unit-{i}", source_id="source", text=PHONE,
        start_time=start, end_time=start + 1, speaker_id=speaker,
        metadata={"timestamp_granularity": granularity})
        for i, (start, speaker) in enumerate(zip((1., 5.), speakers))]
    return executor._build_source_documents(units, [SimpleNamespace(source_id="source", path="sample.wav")])[0]


def findings():
    return [{"finding_id": f"finding-{i}", "risk_type": "phone_number", "policy_tag": "pii.phone_number",
        "severity": "high", "confidence": .9, "span": {"text": PHONE, "start": offset, "end": offset + 11}}
        for i, offset in enumerate((0, 12))]


@pytest.mark.parametrize("chain", ["privacy", "content"])
def test_repeated_values_remain_distinct_in_display_findings(executor, chain):
    doc = source_document(executor)
    records = [{"doc_id": "source", "status": "flagged", "findings": findings()}]
    if chain == "privacy":
        view = executor._build_privacy_view({"source": doc}, records, [], {})
    else:
        view = executor._build_content_view({"source": doc}, records)
    items = view["findings"] + view["supplemental_findings"]
    assert len(items) == 2
    assert [(item["start_time"], item["end_time"]) for item in items] == [(1., 2.), (5., 6.)]
    assert [item["unit_ids"] for item in items] == [["unit-0"], ["unit-1"]]
    for item in items:
        assert item["mapping_status"] == "mapped"
        assert item["mapping_precision"] == "segment"
        assert item["timestamp_granularity"] == "segment"
        assert item["mapping_note"]
        assert item["speaker_id"] == ""  # No diarization is not multiple speakers.
        assert doc["text"][item["start"]:item["end"]] == item["text"]


@pytest.mark.parametrize("granularity", ["whole_audio", "whole_audio_reference"])
@pytest.mark.parametrize("origin", ["text", "speech_fallback"])
def test_coarse_mapping_is_preserved_for_both_finding_origins(executor, granularity, origin):
    doc = source_document(executor, granularity)
    if origin == "text":
        item = executor._map_finding(finding=findings()[0], source_doc=doc, source_id="source", replacement="<PHONE>")
    else:
        item = executor._speech_privacy_item(source_doc=doc, source_id="source", risk_type="phone_number",
            policy_tag="pii.phone_number", severity="high", confidence=.9, start=0, end=11, text=PHONE)
    assert item["mapping_status"] == "mapped"
    assert item["mapping_precision"] == "coarse"
    assert item["timestamp_granularity"] == granularity
    assert "linearly projected" in item["mapping_note"]


def test_unmapped_text_finding_stays_visible_without_invented_time(executor):
    item = executor._map_finding(finding=findings()[0], source_doc=None, source_id="source", replacement="")
    assert item["mapping_status"] == "unmapped"
    assert item["mapping_precision"] == "unmapped"
    assert item["start_time"] is None and item["end_time"] is None
    assert item["unit_ids"] == [] and item["speaker_id"] == ""
    assert item["text"] == PHONE


@pytest.mark.parametrize("speakers,expected", [(("", ""), ""), (("a", "a"), "a"), (("a", "b"), "multiple")])
def test_speaker_summary_matches_available_diarization(executor, speakers, expected):
    doc = source_document(executor, speakers=speakers)
    overlap = executor._locate_span(doc, 0, len(doc["text"]))
    assert overlap["speaker_id"] == expected
    assert overlap["unit_ids"] == ["unit-0", "unit-1"]
