"""Local pipeline routing, original offsets, detector failures and final decisions."""
import json
from pathlib import Path

import httpx
import pytest

from text.api_clients import OpenAICompatibleComplianceClient
from text.api_pipeline import APICompliancePipeline
from text.config.settings import Settings
from text.content_safety_registry import local_content_labels
from text.models.schemas import IngestUnit
from text.steps import b_content_candidate_windows as windows
from text.steps import b_content_fragment_localization as localization
from text.steps import f_privacy_detection
from text.steps.text_structure import document_excerpt, text_windows


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("COMPLIANCE_RESOURCE_QWEN_CONCURRENCY", "1")
    return Settings(
        _env_file=None, work_dir=tmp_path, compliance_provider_mode="local",
        local_compliance_base_url="http://unused/v1", local_compliance_model="unused",
        local_context_on_demand=True, local_compact_adjudication=True,
        enable_presidio=False, enable_qwen3guard=False,
    )


def document(text):
    return IngestUnit(package_id="p", doc_id="doc", source_path="test.txt", text=text, text_hash="hash")


def check(settings, text, profile):
    path = settings.work_dir / "source.txt"
    path.write_text(text, encoding="utf-8")
    output = APICompliancePipeline(settings).execute([str(path)], profile=profile)
    paths = output.metadata["artifact_paths"]

    def read(name):
        return [json.loads(line) for line in Path(paths[name]).read_text().splitlines()]

    return output, read


def test_denied_release_for_critical_rule_and_consistent_artifacts(settings, monkeypatch):
    def reply(self, *, task_name, system_prompt, payload):
        if task_name == "content_fragment_localization":
            return {"fragments": []}
        if task_name == "content_fragment_adjudication":
            return {"adjudications": [{
                "finding_id": payload["findings"][0]["finding_id"], "recommended_action": "keep",
                "protective_context": True, "semantic_role": "teaching",
            }]}
        return {"document_type": "textbook_example", "recommended_action": "keep"}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", reply)
    output, read = check(settings, "This textbook discusses the word bomb in a historical report.", "safety_only")
    assert output.decision.value == "review"
    assert read("policy")[0]["disposition_level"] == read("content_safety_final_decisions")[0]["decision"] == "P3"
    assert read("content_safety_final_decisions")[0]["risk_level"] == "C2"
    assert read("content_fragment_adjudications")[0]["metadata"]["raw_payload"]["recommended_action"] == "keep"


def test_empty_recall_requires_no_inference_but_keeps_artifacts(settings, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("A clean source must not require Qwen")
    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", unexpected)
    output, read = check(settings, "本课学习三角形的性质。", "full")
    assert output.decision.value == "allow" and output.trust_level.value == "full"
    assert read("document_context")[0]["attributes"]["inference_skipped"] == "no_recalled_evidence"
    assert read("privacy")[0]["findings"] == read("content_safety")[0]["findings"] == []


@pytest.mark.parametrize("profile", ["safety_only", "privacy_only"])
def test_recall_failure_cannot_look_like_a_clean_document(profile, settings, monkeypatch):
    def unavailable(*args, **kwargs):
        raise httpx.ConnectError("offline")

    def reply(self, *, task_name, system_prompt, payload):
        if task_name == "content_fragment_adjudication":
            return {"adjudications": [{"finding_id": payload["findings"][0]["finding_id"], "recommended_action": "keep"}]}
        return {"fragments": [], "document_type": "other", "recommended_action": "keep"}

    settings.enable_qwen3guard = settings.enable_presidio = True
    settings.qwen3guard_endpoint = settings.presidio_analyzer_endpoint = "http://unused"
    monkeypatch.setattr(httpx, "post", unavailable)
    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", reply)
    output, read = check(settings, "普通课程介绍。", profile)
    assert output.trust_level.value == "degraded" and output.decision.value == "review"
    assert read("policy")[0]["disposition_level"] == "P3"


def test_long_sentence_overlap_preserves_offsets_and_rules_once(settings, monkeypatch):
    settings.content_candidate_window_max_chars = 40
    source = "例句。\n" + "甲" * 37 + "bomb" + "乙" * 80 + "结束"
    unit = document(source)
    chunks = list(text_windows(source, 40))
    assert all(source[left:right] == value and 0 < len(value) <= 40 for left, right, value in chunks)
    assert chunks[0][0] == 0 and chunks[-1][1] == len(source)
    assert all(end >= following for (_, end, _), (following, _, _) in zip(chunks, chunks[1:]))
    assert any("bomb" in value for _, _, value in chunks)
    assert document_excerpt(source, 50).endswith("结束")
    recalled = windows.recall([unit], settings)
    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", lambda *a, **k: {"fragments": []})
    fragments, _ = localization.run([unit], recalled, [], settings)
    assert [(f.span.start, f.span.text) for f in fragments] == [(source.index("bomb"), "bomb")]


def test_requested_operator_filters_rule_and_model_evidence(settings, monkeypatch):
    settings.content_safety_operator_ids = ["CSA_003"]
    settings.content_safety_target_labels = ["violence"]
    assert local_content_labels(settings) == ("content.violent",)
    unit = document("bomb and terrorism")
    recalled = windows.recall([unit], settings)
    assert all(hit["risk_type"] == "violence" for window in recalled for hit in window.rule_hits)
    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", lambda *a, **k: {
        "fragments": [{"text": "terrorism", "risk_type": "harassment"}],
    })
    fragments, _ = localization.run([unit], recalled, [], settings)
    assert {f.risk_type for f in fragments} == {"violence"}
    settings.content_safety_target_labels = ["content.violent.encouragement"]
    assert local_content_labels(settings) == ("content.violent.encouragement",)
    settings.content_safety_target_labels = ["harassment"]
    with pytest.raises(ValueError):
        local_content_labels(settings)


def test_same_span_is_one_identity_and_preserves_distinct_roles(settings, monkeypatch):
    unit = document("姓名：张文博。学号：S20260012。")
    offset = unit.text.index("S")
    monkeypatch.setattr(f_privacy_detection, "_call_presidio_analyzer", lambda *a: ([
        {"entity_type": "ID_CARD", "start": offset, "end": offset + 9, "score": .55},
        {"entity_type": "PERSON", "start": 3, "end": 6, "score": .8},
    ], ""))
    result = f_privacy_detection.run([unit], settings)[0]
    names = [f for f in result.findings if f.risk_type == "person_name"]
    assert len(names) == 1 and names[0].attributes["supporting_sources"]
    assert {f.risk_type for f in result.findings} == {"student_id", "person_name", "combined_identity"}


def test_partially_malformed_presidio_response_keeps_valid_evidence_for_review(settings, monkeypatch):
    settings.enable_presidio = True
    settings.presidio_analyzer_endpoint = "http://unused"
    request = httpx.Request("POST", settings.presidio_analyzer_endpoint)
    response = httpx.Response(200, request=request, json=[
        {"entity_type": "PERSON", "start": 0, "end": 3, "score": .93},
        {"entity_type": "PERSON", "start": -1, "end": 300, "score": .93},
    ])
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: response)
    result = f_privacy_detection.run([document("Ada reads.")], settings)[0]
    assert result.is_degraded and "presidio_unexpected_response" in result.hard_case_reasons
    assert [f.span.text for f in result.findings] == ["Ada"]


def test_semantic_cue_calls_localization_without_creating_rule_evidence(settings, monkeypatch):
    unit = document("放学后到门口收拾他。")
    recalled = windows.recall([unit], settings)
    assert len(recalled) == 1 and recalled[0].recall_sources == ["semantic_cue"]
    assert not recalled[0].rule_hits
    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", lambda *a, **k: {"fragments": []})
    fragments, results = localization.run([unit], recalled, [], settings)
    assert not fragments and not results[0].is_degraded


def test_document_context_excludes_answers_and_duplicate_source_only_from_model_input(settings):
    from text.steps import b_document_context

    unit = document("Intro " + "A" * 1000 + " outcome")
    unit.metadata = {
        "scene": "classroom", "text": unit.text, "expected_coverage": [{"target": "violence"}],
        "metadata": {"text": unit.text},
    }
    payload = b_document_context._payload(unit, settings, 120)
    assert payload["metadata"] == {"scene": "classroom"}
    assert len(payload["text"]) <= 120 and payload["text"].endswith("outcome")
    assert "expected_coverage" in unit.metadata and unit.metadata["text"] == unit.text


def test_critical_threat_and_document_agreement_block_delivery(settings, monkeypatch):
    def reply(self, *, task_name, system_prompt, payload):
        if task_name == "content_fragment_localization":
            return {"fragments": []}
        if task_name == "content_fragment_adjudication":
            return {"adjudications": [{
                "finding_id": payload["findings"][0]["finding_id"], "recommended_action": "manual_review",
                "protective_context": False, "semantic_role": "propagating_risk",
            }]}
        return {
            "document_type": "other", "recommended_action": "manual_review",
            "overall_stance": "propagating_risk", "operational_risk": "high",
        }

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", reply)
    output, read = check(settings, "他威胁同学，声称放学要堵人并殴打他。", "safety_only")
    assert output.decision.value == "reject"
    assert read("policy")[0]["disposition_level"] == read("content_safety_final_decisions")[0]["decision"] == "P4"
    assessment = read("content_document_assessments")[0]
    assert assessment["metadata"]["critical_intent_floor"] and assessment["requires_manual_review"]


def test_document_keep_cannot_override_mandatory_redaction(settings, monkeypatch):
    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", lambda *a, **k: {
        "document_type": "other", "recommended_action": "keep", "requires_manual_review": False,
    })
    output, read = check(settings, "联系电话：13900001234。", "privacy_only")
    assert output.decision.value == "review"
    assert read("policy")[0]["redaction_targets"][0]["original_text"] == "13900001234"
    assert read("privacy_document_assessments")[0]["metadata"]["privacy_floor_conflict"]


@pytest.mark.parametrize("text,fast", [
    ("联系电话：13900001234。", True),
    ('{"password": "q7Z!p8R@"}', True),
    ("学生的联系电话：13900001234。", False),
    ("家长联系电话：13900001234。", False),
    ("电话：13900001234。请勿公开。", False),
    ("学号：S20260012。", False),
])
def test_context_shortcut_only_applies_to_an_isolated_field(settings, monkeypatch, text, fast):
    calls = []

    def reply(self, *, task_name, system_prompt, payload):
        calls.append(task_name)
        if task_name == "privacy_fragment_adjudication":
            return {"adjudications": [{
                "finding_id": payload["findings"][0]["finding_id"], "governance_action": "redact",
            }]}
        return {"document_type": "other", "recommended_action": "redact"}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", reply)
    _, read = check(settings, text, "privacy_only")
    assert ("document_context" not in calls) is fast
    if "password" in text:
        assert calls == []
        [assessment] = read("privacy_document_assessments")
        assert assessment["provider_name"] == "privacy_document_policy"
        assert assessment["requires_manual_review"] and assessment["training_suitability"] == "blocked"
        assert read("policy")[0]["disposition_level"] == "P3"
    else:
        assert calls.count("privacy_document_assessment") == 1
    assert read("policy")[0]["redaction_targets"]
    if fast:
        assert read("document_context")[0]["attributes"]["inference_skipped"] == "single_fixed_privacy_field"


def test_content_recall_always_requires_scene_for_combined_profile(settings, monkeypatch):
    from text.api_pipeline import PipelineProfile

    unit = document("联系电话：13900001234。")
    calls = []

    def reply(self, *, task_name, **kwargs):
        calls.append(task_name)
        return {"document_type": "other"}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", reply)
    monkeypatch.setattr(windows, "_guard_window_labels", lambda *args: (["violence"], .95, ["qwen3guard"]))
    APICompliancePipeline(settings)._prepare_local_inputs([unit], PipelineProfile.FULL, {"mode": "local_model"})
    assert calls == ["document_context"]


@pytest.mark.parametrize("protective", [True, False])
def test_full_comment_uses_one_consistent_evidence_and_document_verdict(settings, monkeypatch, protective):
    source = "大家不应该歧视别人。" if protective else "应该歧视他们。"
    calls = []

    def reply(self, *, task_name, system_prompt, payload):
        calls.append(task_name)
        if task_name == "document_context":
            return {"document_type": "chat_record", "scene_type": "public_communication"}
        if task_name == "content_fragment_localization":
            return {"fragments": []}
        assert task_name == "content_fragment_adjudication"
        assert payload["text"] == source
        return {"event": {
            "ids": [f["id"] for f in payload["findings"]],
            "role": "warning" if protective else "encouraging_risk", "operationality": "low",
            "audience": "normal", "protective": protective, "action": "keep" if protective else "reject",
            "review": False, "confidence": .98, "reason": "Position clear in the complete statement.",
        }}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", reply)
    _, read = check(settings, source, "safety_only")
    assert calls == ["document_context", "content_fragment_localization", "content_fragment_adjudication"]
    assert read("policy")[0]["disposition_level"] == ("P0" if protective else "P4")
    [assessment] = read("content_document_assessments")
    [fragment] = read("content_fragment_adjudications")
    assert assessment["metadata"]["event_finding_ids"] == [fragment["finding_id"]]
    assert fragment["recommended_action"] == assessment["recommended_action"]
    [decision] = read("content_safety_decisions")
    trace = decision["metadata"]["detection_trace"]
    assert trace["recall_sources"] == {"rule_engine": 1}
    assert trace["routes"] == {"comment": 1}
    assert trace["fragment_actions"] == {fragment["recommended_action"]: 1}
    assert trace["decision"] == decision["decision"]


def test_unresolved_comment_rechecks_the_fragment_and_the_document(settings, monkeypatch):
    calls = []

    def reply(self, *, task_name, system_prompt, payload):
        calls.append(task_name)
        if task_name == "document_context":
            return {"document_type": "other"}
        if task_name == "content_fragment_localization":
            return {"fragments": []}
        if task_name == "content_fragment_adjudication":
            item = payload["findings"][0]
            if "id" in item:
                return {"event": None}
            return {"adjudications": [{"finding_id": item["finding_id"], "recommended_action": "manual_review"}]}
        return {"recommended_action": "keep"}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", reply)
    output, _ = check(settings, "有人提到歧视他人的问题。", "safety_only")
    assert calls.count("content_fragment_adjudication") == 2
    assert calls[-1] == "content_document_assessment"
    assert output.decision.value == "review"


def test_sensitive_record_policy_cannot_be_downgraded_to_masking(settings, monkeypatch):
    def reply(self, *, task_name, system_prompt, payload):
        if task_name == "document_context":
            return {"document_type": "student_record", "contains_minor_context": True}
        if task_name == "privacy_fragment_adjudication":
            return {"review": {"requires_manual_review": False, "confidence": .96, "explanation": "Protected."}}
        pytest.fail("A mandatory training exclusion should be evaluated by the policy engine")

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", reply)
    output, read = check(settings, "姓名：张文博。医院确诊为乙型肝炎，正在服药治疗。", "privacy_only")
    assert output.decision.value == "review"
    [assessment] = read("privacy_document_assessments")
    assert assessment["requires_manual_review"] and assessment["recommended_action"] == "exclude_from_training"
    assert assessment["metadata"]["blocked_finding_ids"]
    assert read("privacy_final_decisions")[0]["training_admissibility"] == "T3"
    assert len(read("policy")[0]["redaction_targets"]) >= 2


def test_protective_comment_cannot_clear_personal_attack_without_recheck(settings, monkeypatch):
    calls = []

    def reply(self, *, task_name, system_prompt, payload):
        calls.append(task_name)
        if task_name == "document_context":
            return {"document_type": "chat_record"}
        if task_name == "content_fragment_localization":
            return {"fragments": []}
        if task_name == "content_fragment_adjudication":
            item = payload["findings"][0]
            if "id" in item:
                return {"event": {
                    "ids": ["f1"], "role": "warning", "operationality": "low",
                    "audience": "normal", "protective": True, "action": "keep",
                    "review": False, "confidence": .99, "reason": "Possible rebuttal.",
                }}
            return {"adjudications": [{"finding_id": item["finding_id"], "recommended_action": "reject"}]}
        return {"recommended_action": "keep"}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", reply)
    output, _ = check(settings, "你这个废物还教训别人。", "safety_only")
    assert calls.count("content_fragment_adjudication") == 2
    assert calls[-1] == "content_document_assessment" and output.decision.value == "reject"


@pytest.mark.parametrize("source", ["这位学生今年15岁。", "支付宝：student@example.org。"])
def test_restricted_or_overlapping_privacy_evidence_survives_mask_selection(settings, monkeypatch, source):
    def reply(self, *, task_name, payload, **kwargs):
        if task_name == "document_context":
            return {"document_type": "other"}
        if task_name == "privacy_fragment_adjudication":
            return {"adjudications": [{
                "finding_id": payload["findings"][0]["finding_id"], "governance_action": "redact",
            }]}
        pytest.fail("T3 policy already mandates review")

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", reply)
    output, read = check(settings, source, "privacy_only")
    assert output.decision.value == "review"
    [policy] = read("policy")
    assert len(policy["redaction_targets"]) == 1
    [privacy] = read("privacy_final_decisions")
    assert privacy["training_admissibility"] == "T3" and privacy["review_required"]
    assert read("privacy_document_assessments")[0]["requires_manual_review"]
