"""Regressions at the ASR/text boundary. No GPU or network required."""

from pathlib import Path

import pytest

from audio.config.settings import Settings
from audio.models.schemas import ASRSegment, TranscriptUnit
from audio.steps import c1_asr_transcribe, c1c_alignment
from audio.text_api_bridge import AudioTextApiBridgeExecutor, _apply_redactions, _read_jsonl, _write_jsonl


@pytest.fixture
def bridge(tmp_path):
    return AudioTextApiBridgeExecutor(Settings(_env_file=None, work_dir=tmp_path), "speech", tmp_path / "run")


def run_case(bridge, monkeypatch, text, *, operator="CMP_001", options=None, decision="allow", issue=None):
    def asr(records, settings):
        return [
            ASRSegment(
                source_id=records[0].source_id, text=part, start_time=i * 4, end_time=(i + 1) * 4,
                engine_name="qwen3-asr-vllm", language="Chinese",
                metadata={"timestamp_granularity": "chunk", "confidence_source": "unavailable",
                          "unresolved_asr": issue},
            ) for i, part in enumerate(text)
        ]

    def submit(path, *args):
        row = _read_jsonl(path)[0]
        disposition = "P4" if decision == "reject" else "P0"
        policy = bridge.output_dir / "policy.jsonl"
        _write_jsonl([{"doc_id": row["doc_id"], "disposition_level": disposition,
                       "unified_decision": decision, "trust_level": "full"}], policy)
        return {"decision": decision, "metadata": {"artifact_paths": {"policy": str(policy)}}}

    monkeypatch.setattr(c1_asr_transcribe, "run", asr)
    monkeypatch.setattr(bridge, "_run_text_api", submit)
    return bridge.execute([str(Path(__file__).parent / "fixtures/sample_audio.wav")],
                          operator_id=operator, dataset_name="test", config_overrides=options)


def test_spoken_number_crosses_a_decoder_cut(bridge, monkeypatch):
    report = run_case(bridge, monkeypatch, ["联系电话为幺三八，零零", "幺三、八零零零。"])
    assert (report["decision"], report["conclusion"], report["is_compliant"]) == ("review", "review", False)
    assert report["training_eligibility"] == "restricted"
    assert report["total_findings"] == report["total_risk_records"] == 1
    hit = report["findings"][0]
    assert hit["speech_normalized_value"] == "13800138000"
    assert len(hit["normalized_digit_offsets"]) == 11
    assert len(hit["unit_ids"]) == 2
    risk = report["risk_records"][0]
    assert hit["finding_id"] == risk["finding_id"]
    assert hit["text"] == report["transcript_views"][0]["text"][hit["start"]:hit["end"]]
    assert hit["text"] not in report["redaction_views"][0]["redacted_text"]
    assert report["audio_redaction_spans"][0]["metadata"]["finding_ids"] == [hit["finding_id"]]
    assert report["audio_redaction_spans"][0]["metadata"]["mapping_precision"] == "coarse"
    assert report["audio_policy_decisions"][0]["text_policy_decision"]["unified_decision"] == "allow"
    assert report["audio_policy_decisions"][0]["unified_decision"] == "review"
    assert report["audio_audit_package"][0]["risk_record_count"] == 1
    assert report["audio_annotation_package"][0]["risk_records"][0]["finding_id"] == hit["finding_id"]


@pytest.mark.parametrize("operator,options", [
    ("CMP_002", {}), ("CMP_001", {"privacy_target_types": ["email"]}),
    ("CMP_008", {"privacy_operator_ids": ["PII_004"]}),
    ("CMP_008", {"disabled_operator_ids": ["PII_002"]}),
])
def test_speech_rules_respect_requested_scope(bridge, monkeypatch, operator, options):
    report = run_case(bridge, monkeypatch, ["电话幺三八零零幺三八零零零"], operator=operator, options=options)
    assert report["is_compliant"] and report["total_findings"] == 0
    assert report["audio_redaction_spans"] == []


def test_speech_email_preserves_reject(bridge, monkeypatch):
    report = run_case(bridge, monkeypatch, ["邮箱 test 艾特 example 点 com。"], decision="reject")
    assert report["findings"][0]["speech_normalized_value"] == "test@example.com"
    assert report["overall_disposition"] == "P4" and report["decision"] == "reject"
    assert report["training_eligibility"] == "exclude"


def test_quality_failure_and_empty_source_cannot_pass(bridge, monkeypatch):
    report = run_case(bridge, monkeypatch, ["声音", ""], issue="missing")
    assert not report["is_compliant"] and report["decision"] == "review"
    assert report["trust_level"] == "degraded"
    assert report["summary"]["asr_quality"]["sources"][0]["avg_confidence"] is None
    empty = bridge.execute([], operator_id="CMP_008", dataset_name="empty")
    assert not empty["is_compliant"] and empty["decision"] == "review"


def test_word_alignment_matches_occurrence_and_rejects_mismatches(bridge):
    unit = TranscriptUnit(source_id="s", text="二，二！", start_time=5, end_time=8,
                          metadata={"timestamp_granularity": "chunk"})
    doc = bridge._build_source_documents([unit], [])[0]
    segment = doc["segments"][0]
    words = [{"text": "二", "start": .1, "end": .4}, {"text": "二", "start": 1, "end": 1.4}]
    segment["word_spans"] = c1c_alignment.word_spans(segment, words)
    result = bridge._locate_span(doc, 2, 3)
    assert (result["start_time"], result["end_time"], result["timestamp_granularity"]) == (6, 6.4, "forced_alignment")
    for bad in [words[:1], words[::-1], [*words[:1], dict(words[1], text="一")], [*words[:1], dict(words[1], end=9)]]:
        assert not c1c_alignment.word_spans(segment, bad)


def test_overlapping_audio_and_text_targets_do_not_leave_tails():
    targets = [{"start": 3, "end": 10, "replacement": "<A>"}, {"start": 7, "end": 13, "replacement": "<B>"}]
    assert _apply_redactions("pre1234567890end", targets) == "pre<A>end"


def test_unavailable_aligner_means_no_render(bridge, monkeypatch):
    import httpx

    requested = []

    def unavailable(url, **kwargs):
        requested.extend(kwargs["json"]["windows"])
        raise httpx.ConnectError("offline")

    monkeypatch.setenv("COMPLIANCE_RESOURCE_DIR", str(bridge.output_dir / "locks"))
    monkeypatch.setattr(c1c_alignment.httpx, "post", unavailable)
    bridge.settings.audio_risk_alignment_enabled = True
    bridge.settings.audio_redaction_enabled = True
    bridge.settings.qwen_asr_endpoint = "http://localhost:19011/transcribe"
    report = run_case(bridge, monkeypatch, ["电话幺三八零零幺三八零零零。", "普通语音。"])
    assert len(requested) == 1
    assert report["findings"][0]["mapping_precision"] == "coarse"
    assert report["redacted_audio"] == []
    assert bridge._local_artifact_paths()["redacted_audio"].with_suffix(".skipped.json").exists()


def test_ordinary_chunk_continuation_preserves_source_offsets(bridge):
    units = [
        TranscriptUnit(source_id="s", start_time=i, end_time=i + 1, text=text,
                       metadata={"timestamp_granularity": "chunk"})
        for i, text in enumerate(["老师提醒大家不要", "传播这条谣言。", "第二件事。"])
    ]
    doc = bridge._build_source_documents(units, [])[0]
    assert doc["text"] == "老师提醒大家不要传播这条谣言。\n第二件事。"
    for segment in doc["segments"]:
        assert doc["text"][segment["text_start"]:segment["text_end"]] == segment["text"]


def test_missing_text_policy_requires_review(bridge):
    doc = bridge._build_source_documents(
        [TranscriptUnit(source_id="s", start_time=0, end_time=2, text="课本", confidence=.95)], [],
    )
    governance = bridge._load_text_governance_artifacts({})
    bridge._prepare_audio_evidence("CMP_008", {}, doc, governance)
    decision = governance["policy"][0]
    assert decision["unified_decision"] == "review" and decision["trust_level"] == "degraded"
    assert "missing_text_policy" in decision["reason_codes"]


@pytest.mark.parametrize("kind, raw, value, display", [
    ("phone_number", "幺三八零零幺三八零零零", "13800138000", "13800138000"),
    ("student_id", "B二零三杠二零二六", "2032026", "B203-2026"),
    ("id_card", "幺一零一零一", "110101", "110101"),
])
def test_normalize_nested_speech_attributes_with_source_offsets(bridge, kind, raw, value, display):
    text = "开头" + raw + "，邮箱a 艾特 test 点 com。"
    doc = {"source_id": "s", "text": text, "segments": []}
    findings = []
    for key, spelling, fields in [
        (kind, raw, {"attributes": {"speech_normalized_value": value}}),
        ("email", "a 艾特 test 点 com", {"speech_normalized_value": "a@test.com"}),
    ]:
        start = text.index(spelling)
        hit = {"finding_id": key, "risk_type": key, "span": {
            "text": spelling, "start": start, "end": start + len(spelling)}, **fields}
        findings.append(bridge._map_finding(finding=hit, source_doc=doc, source_id="s", replacement=""))
    assert findings[0]["speech_normalized_value"] == display
    assert len(findings[0]["normalized_digit_offsets"]) == len(value)
    view, = bridge._build_transcript_views([doc], findings)
    assert view["original_text"] == view["text"] == text
    assert view["display_text"] == f"开头{display}，邮箱a@test.com。"
    for edit, finding in zip(view["normalization_spans"], findings, strict=True):
        assert view["display_text"][edit["display_start"]:edit["display_end"]] == finding["speech_normalized_value"]
        assert text[edit["start"]:edit["end"]] == finding["text"]


def test_spoken_id_with_hyphen_without_text_detection(bridge, monkeypatch):
    report = run_case(bridge, monkeypatch, ["学号是B二零三杠二零二六。"])
    assert report["findings"][0]["speech_normalized_value"] == "B203-2026"
    assert report["transcript_views"][0]["display_text"] == "学号是B203-2026。"


def test_numbered_address_preserves_street_name(bridge, monkeypatch):
    report = run_case(bridge, monkeypatch, ["家庭地址是三里路十六号七栋八百零四。"])
    assert report["transcript_views"][0]["display_text"] == "家庭地址是三里路16号7栋804。"
