"""Evidence identity, event partitioning and long-document coverage on the local path."""
from collections import Counter

import pytest

from text.api_clients import OpenAICompatibleComplianceClient
from text.config.settings import Settings
from text.models.schemas import ContentCandidateWindowRecord, DocumentContextRecord, IngestUnit
from text.steps import b_content_candidate_windows as windows
from text.steps import b_content_fragment_localization as localize
from text.steps import c_content_fragment_adjudication as adjudicate
from text.steps import d_content_document_assessment as assess
from text.steps.fragment_batch import _resolved_events


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None, work_dir=tmp_path, compliance_provider_mode="local",
        local_compliance_base_url="http://unused/v1", local_compliance_model="test",
        enable_qwen3guard=False, enable_presidio=False, local_compact_adjudication=True,
        local_compliance_max_tokens=1024,
    )


def document(text):
    return IngestUnit(package_id="p", doc_id="doc", source_path="test.txt", text=text, text_hash="hash")


def candidate(text, start=0):
    return ContentCandidateWindowRecord(
        doc_id="doc", start=start, end=start + len(text), text=text, recall_sources=["qwen3guard"],
    )


def test_sentence_and_occurrence_disambiguate_repeated_quotes():
    text = "老师提醒：别说‘你是废物’。小王却说‘你是废物，你是废物’。"
    window = candidate(text, 17)
    phrase = "你是废物"
    last = 17 + text.rindex(phrase)
    matches = localize._align_fragment(window, phrase, None, None)
    assert len(matches) == 3
    assert localize._align_fragment(window, phrase, 2, 2) == [(last, last + len(phrase))]
    assert localize._align_fragment(window, phrase, 1, 2) == []
    assert localize._align_fragment(window, phrase, 3, None) == []
    assert localize._align_fragment(window, phrase, 2, True) == []


def test_cross_boundary_recall_owns_only_the_core(settings, monkeypatch):
    prefix = "他每天单独放学。"
    body = "等他落单再动手。"
    settings.content_candidate_window_max_chars = len(prefix) + 4
    unit = document(prefix + body)
    calls = []

    def guard(text, *_):
        calls.append(text)
        if "单独放学。" in text and "等他" in text:
            return ["violence"], .95, ["qwen3guard"]
        return [], 0., []

    monkeypatch.setattr(windows, "_guard_window_labels", guard)
    monkeypatch.setattr(windows, "recall_content_rules", lambda *_: [])
    [window] = windows.recall([unit], settings)
    assert len(calls) == 3 and window.text == body and window.start == len(prefix)
    assert "cross_sentence" in window.recall_sources
    assert localize._align_fragment(window, "放学", None, None) == []

    def locate(self, *, task_name, system_prompt, payload):
        assert payload["candidate_window"]["before"].endswith("放学。")
        return {"fragments": [{"text": "等他落单", "sid": 1, "risk_type": "violence"}]}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", locate)
    [fragment], [result] = localize.run([unit], [window], [], settings)
    assert fragment.span.start == len(prefix)
    assert not result.is_degraded


def test_guard_reuses_only_successful_literal_results_within_one_source(settings, monkeypatch):
    text = "本周阅读课。"
    settings.content_candidate_window_max_chars = len(text)
    calls = []

    def guard(*_):
        calls.append(True)
        return ([], 0., ["guard_unavailable"]) if len(calls) == 1 else ([], .99, [])

    monkeypatch.setattr(windows, "_guard_window_labels", guard)
    [failed] = windows.recall([document(text * 4)], settings)
    assert len(calls) == 2 and failed.recall_sources == ["guard_unavailable"]
    assert windows.recall([document(text)], settings) == []
    assert len(calls) == 3


def test_mixed_valid_and_unaligned_evidence_is_not_silently_cleared(settings, monkeypatch):
    unit = document("老师说不能打人。")
    window = candidate(unit.text)
    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", lambda *_a, **_k: {
        "fragments": [{"text": "不能打人", "sid": 1, "risk_type": "violence"}, {"text": "invented"}],
    })
    [fragment], [result] = localize.run([unit], [window], [], settings)
    assert fragment.is_degraded and result.is_degraded
    assert window.metadata["unaligned"] == 1
    assert "unaligned_evidence" in result.hard_case_reasons


def event(ids, **updates):
    return {
        "ids": ids, "role": "encouraging_risk", "action": "exclude_from_training",
        "operationality": "medium", "audience": "normal", "review": True, "confidence": .95,
        "protective": False, "reason": "Encourages abuse.", **updates,
    }


def evidence(settings, monkeypatch):
    unit = document("赶他走，排挤他。小张也告诉他别去。")
    items = [
        {"sid": 1, "event": 1, "text": "赶他走", "risk_type": "hate_speech"},
        {"sid": 1, "event": 1, "text": "排挤他", "risk_type": "harassment"},
        {"sid": 2, "event": 2, "text": "别去", "risk_type": "harassment"},
    ]
    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", lambda *_a, **_k: {"fragments": items})
    _, [result] = localize.run([unit], [candidate(unit.text)], [], settings)
    return unit, result


def test_only_unresolved_evidence_is_rechecked(settings, monkeypatch):
    unit, result = evidence(settings, monkeypatch)
    calls = []

    def respond(self, *, task_name, system_prompt, payload):
        calls.append(len(payload["findings"]))
        if len(payload["findings"]) > 1:
            assert len(payload["focus"]) == 2
            return {"events": [event(["f2", "f1"])], "unresolved": ["f3"]}
        item = payload["findings"][0]
        assert item["span"]["text"] == "别去"
        return {"adjudications": [{"finding_id": item["finding_id"], "recommended_action": "keep"}]}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", respond)
    records = adjudicate.run([unit], [result], [], settings)
    assert calls == [3, 1]
    assert [r.finding_id for r in records] == [f.finding_id for f in result.findings]
    assert [r.metadata["route"] for r in records] == ["event", "event", "individual_recheck"]
    assert [r.recommended_action for r in records] == ["exclude_from_training", "exclude_from_training", "keep"]


@pytest.mark.parametrize("response", [
    {"events": [event(["f1", "f2", "f3"])], "unresolved": []},
    {"events": [event(["f1", "f2"])], "unresolved": ["f1", "f3"]},
    {"events": [event(["f1", "f2"])], "unresolved": ["unknown", "f3"]},
    {"events": [event(["f1", "f2"])], "unresolved": []},
    {"events": [event(["f1", "f2"], action="keep")], "unresolved": ["f3"]},
    {"events": [event(["f1", "f2"], protective=True)], "unresolved": ["f3"]},
    {"events": [event(["f1", "f2"], confidence=.5)], "unresolved": ["f3"]},
])
def test_foreign_missing_ambiguous_or_permissive_event_requires_recheck(settings, monkeypatch, response):
    _, result = evidence(settings, monkeypatch)
    by_id = {f"f{i}": f for i, f in enumerate(result.findings, 1)}
    assert _resolved_events(response, by_id) == {}


def test_late_incident_is_represented_after_many_identical_events(settings, monkeypatch):
    unit, result = evidence(settings, monkeypatch)
    base, other, _ = result.findings
    items = [base.model_copy(update={"finding_id": str(i)}) for i in range(70)] + [other]
    result.findings = items
    ctx = DocumentContextRecord(doc_id="doc", text_hash="hash", document_type="news_report")

    def respond(self, *, task_name, system_prompt, payload):
        item = payload["findings"][0]
        action = "reject" if item["span"]["text"] == other.span.text else "keep"
        return {"adjudications": [{"finding_id": item["finding_id"], "recommended_action": action}]}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", respond)
    records = adjudicate.run([unit], [result], [ctx], settings)
    data = assess._payload(unit, result, records, ctx, 1300, summarize_events=True)
    assert data["event_count"] == 71
    assert data["event_actions_by_risk"]["hate_speech"] == Counter(keep=70)
    assert data["event_actions_by_risk"]["harassment"] == Counter(reject=1)
    assert any("排挤他" in sample["evidence"] for sample in data["content_findings"])
    assert len(data["content_findings"]) < 10


def test_read_only_neighbour_cannot_poison_the_window(settings, monkeypatch):
    core = "你们一起去堵他。"
    after = "与此无关的记录。"
    window = candidate(core)
    window.metadata["context"] = {"after": after}
    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", lambda *_a, **_k: {
        "fragments": [
            {"sid": 1, "text": "去堵他", "risk_type": "violence"},
            {"sid": 2, "text": after, "risk_type": "harassment"},
        ],
    })
    [fragment], [result] = localize.run([document(core + after)], [window], [], settings)
    assert window.metadata["context_only"] == 1
    assert fragment.span.text == "去堵他" and not result.is_degraded


def test_independent_classifier_is_additive_and_only_sees_uncovered_text(settings, monkeypatch):
    texts = ["指向具体对象的暗示。", "已有独立证据。", "天气很好。"]
    units = [document(text).model_copy(update={"doc_id": str(i)}) for i, text in enumerate(texts)]

    def classify(pending, selected):
        assert pending == [texts[0], texts[2]]
        return {texts[0]: .95}

    def guard(text, *_):
        if text == texts[1]:
            return ["violence"], .95, ["qwen3guard"]
        return [], .99, []

    monkeypatch.setattr(windows, "_guard_window_labels", guard)
    monkeypatch.setattr(windows, "offensive_candidates", classify)
    candidates = windows.recall(units, settings)
    assert [c.doc_id for c in candidates] == ["0", "1"]
    assert [c.recall_sources for c in candidates] == [["cold_classifier"], ["qwen3guard"]]
    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", lambda *_a, **_k: {"fragments": []})
    [fragment], results = localize.run(units, candidates, [], settings)
    assert fragment.doc_id == "1" and fragment.is_degraded
    assert not results[0].findings and not results[0].is_degraded


def test_classifier_never_loads_for_unrelated_operator_or_unconfigured_path(monkeypatch):
    from text.engines.content_semantic_recall import offensive_candidates

    monkeypatch.delenv("COMPLIANCE_COLD_MODEL_DIR", raising=False)
    assert offensive_candidates(["中文样本"], ()) == {}
    monkeypatch.setenv("COMPLIANCE_COLD_MODEL_DIR", "/missing")
    assert offensive_candidates(["中文样本"], ("content.violent",)) == {}
    assert offensive_candidates(["English sample"], ()) == {}


def test_exact_single_alias_is_required_on_recheck(settings, monkeypatch):
    unit, result = evidence(settings, monkeypatch)
    result.findings = result.findings[:1]
    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", lambda *_a, **_k: {
        "adjudications": [{"finding_id": "other", "recommended_action": "keep"}],
    })
    [record] = adjudicate.run([unit], [result], [], settings)
    assert record.is_degraded
    assert record.finding_id == result.findings[0].finding_id
    assert record.recommended_action != "keep"


def test_long_source_reuses_guard_connection_without_changing_window_inputs(settings, monkeypatch):
    settings.enable_qwen3guard = True
    settings.qwen3guard_endpoint = "http://unused/moderate"
    settings.content_candidate_window_max_chars = 10
    unit = document("一段普通的介绍。第二段也很平常。第三段继续阅读。")
    sent = []

    def post(self, url, *, json, timeout):
        sent.append((self, json["text"]))
        return windows.httpx.Response(
            200, request=windows.httpx.Request("POST", url), json={"safety": "safe", "score": .99},
        )

    monkeypatch.setattr(windows.httpx.Client, "post", post)
    assert windows.recall([unit], settings) == []
    assert len(sent) == 3
    assert "".join(value for _, value in sent) == unit.text
    assert len({id(client) for client, _ in sent}) == 1 and sent[0][0].is_closed


@pytest.mark.parametrize("retry_found", [False, True])
def test_empty_guard_localization_gets_one_bounded_recheck(settings, monkeypatch, retry_found):
    unit = document("作者在说明一种偏见。")
    window = candidate(unit.text)
    prompts = []

    def respond(self, *, task_name, system_prompt, payload):
        prompts.append(system_prompt)
        if len(prompts) == 2 and retry_found:
            return {"fragments": [{"text": "一种偏见", "sid": 1, "risk_type": "hate_speech"}]}
        return {"fragments": []}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", respond)
    [fragment], [result] = localize.run([unit], [window], [], settings)
    assert len(prompts) == 2 and prompts[0] != prompts[1]
    assert bool(window.metadata["localization_recheck"])
    assert result.is_degraded is not retry_found
    assert fragment.span.text == ("一种偏见" if retry_found else unit.text)


def test_distinct_speakers_cannot_share_one_verdict_by_phrase(settings, monkeypatch):
    text = "老师劝阻说不要讲‘你是废物’。\n有人转头对他骂‘你是废物’。"
    unit = document(text)
    hits = [
        {"text": "你是废物", "sid": i, "event": 1, "risk_type": "harassment"} for i in [1, 2]
    ]
    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", lambda *_a, **_k: {"fragments": hits})
    _, [result] = localize.run([unit], [candidate(text)], [], settings)
    [first, second] = result.findings
    joint = {"events": [event(["f1", "f2"])], "unresolved": []}
    assert _resolved_events(joint, {"f1": first, "f2": second}) == {}
    for finding, speaker in [(first, "老师"), (second, "有人")]:
        data = adjudicate._payload(unit, finding, None, 4800, compact=True)
        assert data["text"].startswith(speaker)
        span = data["findings"][0]["span"]
        assert data["text"][span["start"]:].startswith(span["text"])


def test_localization_recovers_only_spacing_with_original_offsets():
    window = candidate("甲。OpenAI 课程。乙。", 20)
    assert localize._align_fragment(window, "OpenAI课程", 2, None) == [(22, 31)]
    assert localize._align_fragment(window, "OpenAI 课 程", 2, None) == [(22, 31)]
    assert localize._align_fragment(window, "OpenAI 课表", 2, None) == []
    assert localize._align_fragment(window, "课程", 1, None) == []


def test_ordinary_comment_keeps_the_original_localization_contract(settings, monkeypatch):
    unit = document("有人说这是一种偏见。")
    context = DocumentContextRecord(doc_id=unit.doc_id, text_hash=unit.text_hash, document_type="other")
    window = candidate(unit.text)
    calls = []

    def respond(self, *, task_name, system_prompt, payload):
        calls.append(task_name)
        if task_name == "content_fragment_localization":
            assert payload["candidate_window"]["text"] == unit.text
            assert "sentences" not in payload["candidate_window"]
            return {"fragments": [{"text": "偏见", "risk_type": "hate_speech"}]}
        assert payload["text"] == unit.text and payload["document_context"]["document_type"] == "other"
        assert payload["findings"][0]["risk_type"] == "hate_speech"
        return {"event": event(["f1"], role="discussion", operationality="low",
                               protective=True, action="keep", review=False, confidence=.98)}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", respond)
    _, results = localize.run([unit], [window], [context], settings)
    [record] = adjudicate.run([unit], results, [context], settings)
    assert calls == ["content_fragment_localization", "content_fragment_adjudication"]
    assert record.recommended_action == "keep"


@pytest.mark.parametrize("changes, indexed", [
    ({}, True), ({"strictness": "strict"}, False), ({"scenario": "other"}, False),
    ({"custom_policy": "请复核"}, False), ({"extra_rule": 1}, False),
])
def test_standard_workbench_retains_events_without_bypassing_policy(settings, monkeypatch, changes, indexed):
    settings.content_safety_custom_policy_config = {
        "scenario": "education_dataset", "strictness": "standard", "custom_policy": "", **changes,
    }
    calls = []

    def capture(self, **kwargs):
        calls.append("sentences" in kwargs["payload"]["candidate_window"])
        return {"fragments": [{"text": "讨论"}]}

    monkeypatch.setattr(OpenAICompatibleComplianceClient, "complete_json", capture)
    text = "班会讨论。"
    localize.run([document(text)], [candidate(text)], [], settings)
    assert calls == [indexed]


def test_unique_whitespace_recovery_never_guesses_ambiguous_locations():
    assert localize._align_fragment(candidate("看 AI 课"), "看AI课", None, None) == [(0, 6)]
    assert localize._align_fragment(candidate("看 AI 课，看 AI 课"), "看AI课", None, None) == []
