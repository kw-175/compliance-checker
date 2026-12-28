"""Check the serial gateway contract through the normal adjudication stages."""
import threading

import pytest

from text.api_clients import OpenAICompatibleComplianceClient
from text.config.settings import Settings
from text.models.schemas import (
    ContentSafetyResult,
    DetectionFinding,
    DocumentContextRecord,
    IngestUnit,
    PrivacyDetectionResult,
    TextSpan,
)
from text.steps import c_content_fragment_adjudication as content
from text.steps import c_privacy_fragment_adjudication as privacy


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("COMPLIANCE_RESOURCE_QWEN_CONCURRENCY", "1")
    return Settings(
        _env_file=None,
        work_dir=tmp_path,
        compliance_provider_mode="local",
        local_compliance_base_url="http://unused/v1",
        local_compliance_model="unused",
        local_privacy_fragment_batch_size=4,
        local_compliance_max_tokens=1024,
        llm_max_concurrency=8,
    )


def sample(doc_id="doc", count=4):
    unit = IngestUnit(
        package_id="p", doc_id=doc_id, source_path="sample.txt",
        text=doc_id + " example text", text_hash="hash",
    )
    findings = [
        DetectionFinding(
            finding_id=f"{doc_id}-{i}", doc_id=doc_id, finding_type="privacy", risk_type="phone",
            policy_tag="pii.phone", source_tool="test", severity="high", confidence=0.95,
            explanation="matched", span=TextSpan(start=i, end=i + 1, text=unit.text[i:i + 1]),
        )
        for i in range(count)
    ]
    return unit, PrivacyDetectionResult(doc_id=doc_id, text_hash=unit.text_hash, findings=findings)


def row(key):
    return {
        "finding_id": key, "truth": "real_pii", "action": "redact", "keep": False, "review": False,
        "training": "mask", "annotation": "masked input", "reason": f"reason {key}", "confidence": 0.9,
    }


def stub_model(monkeypatch, respond, fail_single=None):
    calls = []

    def complete(self, *, task_name, system_prompt, payload):
        ids = [f["finding_id"] for f in payload["findings"]]
        calls.append((ids, payload, system_prompt, threading.get_ident()))
        if len(ids) > 1:
            return respond(ids)
        if ids[0] == fail_single:
            raise TimeoutError("single failed")
        return {"adjudications": [{
            "finding_id": ids[0], "governance_action": "redact", "recommended_action": "manual_review",
            "explanation": "single", "requires_manual_review": True,
        }]}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", complete)
    return calls


def test_batches_preserve_document_context_order_and_policy(settings, monkeypatch):
    a, first = sample("a", 5)
    b, second = sample("b", 2)
    first.findings[0].risk_type = "address"
    ctx = DocumentContextRecord(doc_id="a", text_hash="hash", document_type="student_record")
    calls = stub_model(monkeypatch, lambda ids: {"adjudications": [row(i) for i in reversed(ids)]})
    results = privacy.run([a, b], [second, first], [ctx], settings)

    assert [len(ids) for ids, *_ in calls] == [4, 1, 2]
    assert {thread for *_, thread in calls} == {threading.get_ident()}
    assert calls[0][1]["document_context"]["document_type"] == "student_record"
    assert calls[2][1]["document_context"] == {}
    assert all(f["text"] == a.text for f in calls[0][1]["findings"])
    assert all(f["text"] == b.text for f in calls[2][1]["findings"])
    assert [r.finding_id for r in results] == [f.finding_id for f in first.findings + second.findings]
    assert results[0].governance_action == "generalize"
    assert results[0].metadata["conservative_privacy_floor"]
    assert results[1].explanation == "reason a-1"
    assert all(not r.can_keep and not r.is_degraded for r in results)


def test_unknown_missing_duplicate_and_invalid_rows_are_isolated(settings, monkeypatch):
    unit, result = sample()

    def respond(ids):
        incomplete = row(ids[2])
        del incomplete["confidence"]
        return {"adjudications": [row(ids[1]), row("foreign"), row(ids[0]), row(ids[1]), incomplete]}

    calls = stub_model(monkeypatch, respond)
    results = privacy.run([unit], [result], [], settings)
    assert [call[0] for call in calls[1:]] == [["doc-1"], ["doc-2"], ["doc-3"]]
    assert [r.explanation for r in results] == ["reason doc-0", "single", "single", "single"]
    assert all(not r.is_degraded for r in results)


@pytest.mark.parametrize(("field", "value"), [
    ("truth", "uncertain"), ("action", "keep"), ("action", "manual_review"), ("keep", True),
    ("review", "false"), ("reason", " "), ("confidence", 1.1), ("unexpected", True),
])
def test_questionable_or_permissive_answer_requires_individual_confirmation(settings, monkeypatch, field, value):
    unit, result = sample(count=2)
    invalid = row("doc-1")
    invalid[field] = value
    calls = stub_model(monkeypatch, lambda ids: {"adjudications": [invalid, row(ids[0])]})
    results = privacy.run([unit], [result], [], settings)
    assert [c[0] for c in calls] == [["doc-0", "doc-1"], ["doc-1"]]
    assert [r.explanation for r in results] == ["reason doc-0", "single"]


@pytest.mark.parametrize("failure", ["unsupported", "timeout"])
def test_incompatible_batch_disables_further_probes_and_only_failed_single_degrades(settings, monkeypatch, failure):
    unit, result = sample(count=9)

    def respond(ids):
        if failure == "timeout":
            raise TimeoutError("batch failed")
        return {"adjudications": [{"finding_id": i} for i in ids]}

    calls = stub_model(monkeypatch, respond, fail_single="doc-1")
    results = privacy.run([unit], [result], [], settings)
    assert [len(c[0]) for c in calls] == [4] + [1] * 9
    assert [r.finding_id for r in results] == [f.finding_id for f in result.findings]
    assert [r.finding_id for r in results if r.is_degraded] == ["doc-1"]
    assert results[1].requires_manual_review and results[1].governance_action == "manual_review"


@pytest.mark.parametrize("mode", ["single", "small_output", "long_input", "custom_prompt"])
def test_single_contract_when_batching_is_disabled_or_unsafe(settings, monkeypatch, mode, tmp_path):
    unit, result = sample()
    if mode == "single":
        settings.local_privacy_fragment_batch_size = 1
    if mode == "small_output":
        settings.local_compliance_max_tokens = 256
    if mode == "long_input":
        settings.local_compliance_max_chars = len(unit.text)
    if mode == "custom_prompt":
        path = tmp_path / "custom.md"
        path.write_text("Custom rules\nRules: apply my domain policy", encoding="utf-8")
        settings.local_privacy_fragment_prompt_path = path
    calls = stub_model(monkeypatch, lambda ids: {})
    results = privacy.run([unit], [result], [], settings)
    assert [len(c[0]) for c in calls] == [1] * 4
    assert all(c[1]["text"] == unit.text for c in calls)
    assert all(r.explanation == "single" for r in results)
    if mode == "custom_prompt":
        assert all("my domain policy" in c[2] for c in calls)


def test_only_unambiguous_strong_privacy_spans_are_batched(settings, monkeypatch):
    unit, result = sample(count=10)
    result.findings[2].needs_adjudication = True
    result.findings[3].risk_type = "person_name"
    result.findings[4].span = None
    result.findings[6].finding_id = result.findings[5].finding_id
    result.findings[8].risk_type = "minor_info"
    calls = stub_model(monkeypatch, lambda ids: {"adjudications": [row(i) for i in ids]})
    results = privacy.run([unit], [result], [], settings)
    assert [len(c[0]) for c in calls] == [2] + [1] * 8
    assert [r.finding_id for r in results] == [f.finding_id for f in result.findings]


def test_content_always_uses_an_independent_context_per_finding(settings, monkeypatch):
    unit, result = sample()
    for item in result.findings:
        item.risk_type = "harassment"
        item.finding_type = "content_safety"
    safety = ContentSafetyResult(doc_id=unit.doc_id, text_hash=unit.text_hash, findings=result.findings)
    calls = stub_model(monkeypatch, lambda ids: {})
    results = content.run([unit], [safety], [], settings)
    assert [len(c[0]) for c in calls] == [1] * 4
    assert all(r.recommended_action == "manual_review" and not r.is_degraded for r in results)


def test_guard_recall_overlaps_context_and_preserves_window_metadata(settings, monkeypatch):
    from text.api_pipeline import APICompliancePipeline, PipelineProfile
    from text.steps import b_content_candidate_windows as windows
    from text.steps import b_document_context

    unit, _ = sample()
    settings.enable_presidio = False
    started = threading.Event()
    release = threading.Event()
    calls = []

    def guard(text, config, doc_id):
        calls.append(doc_id)
        started.set()
        assert release.wait(3)
        return ["content.test"], 0.75, ["qwen3guard"]

    def context(units, config):
        assert started.wait(3)
        release.set()
        return [DocumentContextRecord(
            doc_id=unit.doc_id, text_hash=unit.text_hash, document_type="news_report", scene_type="news",
        )]

    monkeypatch.setattr(windows, "_guard_window_labels", guard)
    monkeypatch.setattr(b_document_context, "run", context)
    pipeline = APICompliancePipeline(settings)
    contexts, pii, recalled = pipeline._prepare_local_inputs([unit], PipelineProfile.SAFETY_ONLY, {"mode": "local_model"})
    assert calls == [unit.doc_id] and pii is None
    assert recalled[0].metadata == {"document_type": "news_report", "scene_type": "news", "window_index": 0}
    [direct] = windows.run([unit], contexts, settings)
    assert direct.metadata == recalled[0].metadata
    assert direct.candidate_labels == recalled[0].candidate_labels == ["content.test"]


def test_api_override_obeys_batch_size_bounds(monkeypatch, settings):
    from text import api_server

    monkeypatch.setattr(api_server, "get_settings", lambda: settings)
    config = api_server._settings_with_overrides({"local_privacy_fragment_batch_size": "1"})
    assert config.local_privacy_fragment_batch_size == 1
    for invalid in (0, 5, "invalid"):
        with pytest.raises(ValueError):
            api_server._settings_with_overrides({"local_privacy_fragment_batch_size": invalid})


def test_content_batch_ids_do_not_cross_windows_or_allow_weak_results(settings, monkeypatch):
    import json

    settings.local_compact_adjudication = True
    unit, evidence = sample(count=5)
    for index, item in enumerate(evidence.findings):
        item.finding_type = "content_safety"
        item.risk_type = "violence"
        item.policy_tag = "content.violent"
        item.attributes["content_safety"] = {"candidate_window_id": str(index // 4)}
    safety = ContentSafetyResult(doc_id=unit.doc_id, text_hash=unit.text_hash, findings=evidence.findings)
    context = DocumentContextRecord(doc_id=unit.doc_id, text_hash=unit.text_hash)
    calls = []

    def complete(self, *, task_name, system_prompt, payload):
        json.dumps(payload)  # include serialization of the real context record
        items = payload["findings"]
        if len(items) == 1:
            key = items[0]["finding_id"]
            calls.append(key)
            return {"adjudications": [{"finding_id": key, "recommended_action": "manual_review"}]}
        calls.append([item["id"] for item in items])
        row = {
            "role": "actionable_guidance", "operationality": "high", "audience": "normal",
            "protective": False, "action": "reject", "review": False, "confidence": .96, "reason": "unsafe",
        }
        return {"adjudications": [
            dict(row, id="f3"), dict(row, id="f1"), dict(row, id="f1"),
            dict(row, id="f2", action="keep"), dict(row, id="f4", review="false"), dict(row, id="other"),
        ]}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", complete)
    records = content.run([unit], [safety], [context], settings)
    assert calls == [["f1", "f2", "f3", "f4"], "doc-0", "doc-1", "doc-3", "doc-4"]
    assert [r.finding_id for r in records] == [f.finding_id for f in safety.findings]
    assert [r.finding_id for r in records if r.recommended_action == "reject"] == ["doc-2"]
    assert all(not r.is_degraded for r in records)


def test_fixed_privacy_actions_leave_context_dependent_items_for_the_model(settings, monkeypatch):
    settings.local_compact_adjudication = True
    unit, evidence = sample(count=6)
    for item, kind in zip(evidence.findings, ["phone", "minor_info", "address", "secret", "person_name", "combined_identity"]):
        item.risk_type = kind
    evidence.findings[3].needs_adjudication = True
    calls = stub_model(monkeypatch, lambda ids: {})
    records = privacy.run([unit], [evidence], [], settings)
    assert [entry[0] for entry in calls] == [["doc-1"], ["doc-2"], ["doc-3"], ["doc-4"]]
    assert records[0].governance_action == "redact" and not records[0].can_keep
    assert records[-1].requires_manual_review and records[-1].governance_action == "manual_review"
    assert records[0].provider_name == records[-1].provider_name == "privacy_policy_floor"
    assert [item.finding_id for item in records] == [f.finding_id for f in evidence.findings]


def test_ambiguous_or_unrelated_passages_are_never_batched(settings, monkeypatch):
    settings.local_compact_adjudication = True
    unit, result = sample(count=5)
    unit.text = "a。bcd"
    for i, item in enumerate(result.findings):
        item.finding_type = "content_safety"
        item.risk_type = ["violence", "self_harm", "self_harm", "violence", "hate_speech"][i]
        item.span.text = unit.text[i:i + 1]
        item.attributes["content_safety"] = {"candidate_window_id": "same"}
    safety = ContentSafetyResult(doc_id=unit.doc_id, text_hash=unit.text_hash, findings=result.findings)
    calls = stub_model(monkeypatch, lambda ids: {})
    content.run([unit], [safety], [], settings)
    assert [c[0] for c in calls] == [[f.finding_id] for f in result.findings]

    for item in result.findings:
        item.risk_type = "violence"
    calls.clear()
    ctx = DocumentContextRecord(doc_id=unit.doc_id, text_hash=unit.text_hash, document_type="safety_education")
    content.run([unit], [safety], [ctx], settings)
    assert [c[0] for c in calls] == [[f.finding_id] for f in result.findings]


def test_protective_batch_rechecks_only_that_passage(settings, monkeypatch):
    settings.local_compact_adjudication = True
    unit, result = sample(count=4)
    for i, item in enumerate(result.findings):
        item.finding_type = "content_safety"
        item.risk_type = "violence"
        item.attributes["content_safety"] = {"candidate_window_id": str(i // 2)}
    safety = ContentSafetyResult(doc_id=unit.doc_id, text_hash=unit.text_hash, findings=result.findings)
    sizes = []

    def complete(self, *, task_name, system_prompt, payload):
        items = payload["findings"]
        sizes.append(len(items))
        if len(items) == 1:
            return {"adjudications": [{"finding_id": items[0]["finding_id"], "recommended_action": "manual_review"}]}
        protective = len(sizes) == 1
        return {"adjudications": [{
            "id": item["id"], "role": "warning" if protective else "encouraging_risk",
            "operationality": "high", "audience": "normal", "protective": protective,
            "action": "keep" if protective else "reject", "review": False, "confidence": .9, "reason": "context",
        } for item in items]}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", complete)
    records = content.run([unit], [safety], [], settings)
    assert sizes == [2, 1, 1, 2]
    assert [item.recommended_action for item in records] == ["manual_review", "manual_review", "reject", "reject"]


def test_rule_event_covers_interleaved_hits_and_restores_source_ids(settings, monkeypatch):
    settings.local_compact_adjudication = True
    unit, evidence = sample(count=4)
    for i, item in enumerate(evidence.findings):
        item.finding_type = "content_safety"
        item.risk_type = "violence" if i != 1 else "harassment"
        item.policy_tag = "content." + item.risk_type
        item.source_tool = "content_rule_localizer"
        item.attributes["content_safety"] = {"candidate_window_id": "same"}
    safety = ContentSafetyResult(doc_id=unit.doc_id, text_hash=unit.text_hash, findings=evidence.findings)
    calls = []

    def complete(self, *, task_name, system_prompt, payload):
        items = payload["findings"]
        calls.append(len(items))
        if len(items) == 1:
            return {"adjudications": [{"finding_id": items[0]["finding_id"], "recommended_action": "manual_review"}]}
        assert payload["focus_sentence"] == unit.text
        assert all(item["risk_type"] == "violence" for item in items)
        return {"event": {
            "ids": ["f2", "f3", "f1"], "role": "actionable_guidance", "operationality": "high",
            "audience": "normal", "protective": False, "action": "reject", "review": True,
            "confidence": .97, "reason": "Dangerous guidance.",
        }}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", complete)
    records = content.run([unit], [safety], [], settings)
    assert calls == [3, 1]
    assert [item.finding_id for item in records] == [f.finding_id for f in evidence.findings]
    assert records[1].recommended_action == "manual_review"
    for i in (0, 2, 3):
        assert records[i].recommended_action == "reject" and not records[i].allow_downstream_annotation
        assert records[i].metadata["event_finding_ids"] == ["doc-0", "doc-2", "doc-3"]


@pytest.mark.parametrize("update", [
    {"ids": ["f1", "f1"]}, {"ids": ["f1"]}, {"ids": ["f1", "foreign"]}, {"protective": True},
    {"role": "quotation"}, {"action": "keep"}, {"confidence": .2}, {"review": "false"},
])
def test_unusable_event_cannot_replace_individual_rulings(settings, monkeypatch, update):
    settings.local_compact_adjudication = True
    unit, evidence = sample(count=2)
    for f in evidence.findings:
        f.finding_type = "content_safety"
        f.risk_type, f.policy_tag = "violence", "content.violent"
        f.source_tool = "content_rule_localizer"
        f.attributes["content_safety"] = {"candidate_window_id": "same"}
    result = ContentSafetyResult(doc_id=unit.doc_id, text_hash=unit.text_hash, findings=evidence.findings)
    sizes = []

    def complete(self, *, task_name, system_prompt, payload):
        items = payload["findings"]
        sizes.append(len(items))
        if len(items) == 1:
            return {"adjudications": [{"finding_id": items[0]["finding_id"], "recommended_action": "manual_review"}]}
        return {"event": {
            "ids": ["f1", "f2"], "role": "actionable_guidance", "operationality": "high",
            "audience": "normal", "protective": False, "action": "reject", "review": True,
            "confidence": .97, "reason": "Risk", **update,
        }}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", complete)
    records = content.run([unit], [result], [], settings)
    assert sizes == [2, 1, 1]
    assert all(item.recommended_action == "manual_review" and not item.is_degraded for item in records)


@pytest.mark.parametrize("bad_review", [False, True])
def test_fixed_education_record_keeps_review_and_policy_floor(settings, monkeypatch, bad_review):
    settings.local_compact_adjudication = True
    unit, evidence = sample(count=1)
    finding = evidence.findings[0]
    finding.risk_type, finding.needs_adjudication = "person_name", True
    ctx = DocumentContextRecord(doc_id=unit.doc_id, text_hash=unit.text_hash, document_type="student_record")
    calls = []

    def complete(self, *, task_name, system_prompt, payload):
        item = payload["findings"][0]
        calls.append(item["finding_id"])
        if item.get("policy_action"):
            return {"review": {
                "requires_manual_review": "false" if bad_review else True,
                "explanation": "A real record needs review.", "confidence": .96,
            }}
        return {"adjudications": [{
            "finding_id": item["finding_id"], "governance_action": "keep",
            "can_keep": True, "requires_manual_review": True,
        }]}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", complete)
    [record] = privacy.run([unit], [evidence], [ctx], settings)
    assert calls == ["doc-0"] * (2 if bad_review else 1)
    assert record.requires_manual_review and not record.can_keep
    assert record.governance_action == "redact" and record.metadata["conservative_privacy_floor"]
    assert record.training_impact and record.annotation_impact


@pytest.mark.parametrize("reply_id,action,valid", [("f1", "redact", True), ("f1", "keep", False), ("foreign", "redact", False)])
def test_retry_uses_only_the_verified_local_alias(settings, monkeypatch, reply_id, action, valid):
    settings.local_compact_adjudication = True
    unit, result = sample(count=1)
    result.findings[0].risk_type = "person_name"
    calls = []

    def complete(self, *, task_name, system_prompt, payload):
        calls.append(payload["findings"][0]["finding_id"])
        if len(calls) == 1:
            return {"adjudications": []}
        return {"adjudications": [{"finding_id": reply_id, "governance_action": action, "can_keep": False}]}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", complete)
    [record] = privacy.run([unit], [result], [], settings)
    assert calls == ["doc-0", "f1"] and record.finding_id == "doc-0"
    assert record.is_degraded is not valid
    assert record.governance_action == ("redact" if valid else "manual_review")
