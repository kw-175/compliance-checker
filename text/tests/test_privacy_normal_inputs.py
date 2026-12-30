"""Normal-input regressions; no remote model or gateway required."""
import hashlib

import pytest

from text.api_steps import api_privacy_detection
from text.config.settings import Settings
from text.models.schemas import IngestUnit
from text.steps import f_privacy_detection


def unit(text):
    return IngestUnit(run_id="normal", package_id="normal", doc_id="doc", source_path="normal.txt",
                      text=text, text_hash=hashlib.sha256(text.encode()).hexdigest(), language="zh")


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, work_dir=tmp_path, enable_presidio=False,
                    compliance_provider_mode="local", local_compliance_base_url="http://unused/v1",
                    local_compliance_model="unused")


def detect(text, settings):
    result = api_privacy_detection.run([unit(text)], settings)[0]
    assert not result.is_degraded
    for finding in result.findings:
        if finding.span:
            assert text[finding.span.start:finding.span.end] == finding.span.text
    return result.findings


@pytest.mark.parametrize("text,kind,operator", [
    ("姓名：张文博。", "person_name", "PII_001"),
    ("联系电话：13900001234。", "phone_number", "PII_002"),
    ("邮箱：wenbo@example.com。", "email", "PII_002"),
    ("微信号：wenbo_2026。", "social_account", "PII_002"),
    ("身份证：110101199001011234。", "id_card", "PII_003"),
    ("家庭住址：示例市育才路18号2栋301室。", "address", "PII_004"),
    ("学号：S20260012。", "student_id", "PII_005"),
    ("姓名：张文博。数学85分，英语90分。", "education_record", "PII_005"),
    ("姓名：张文博。本次测验得了八十五分，在全班排第七。", "education_record", "PII_005"),
    ("我本次考试得了八十五分。", "education_record", "PII_005"),
    ("家长联系电话：13900001234。", "parent_contact", "PII_006"),
    ("监护人邮箱：wenbo@example.com。", "parent_contact", "PII_006"),
    ("银行卡号：4111111111111111。", "bank_card", "PII_007"),
    ("支付宝：wenbo@example.com。", "payment_account", "PII_007"),
    ("姓名：张文博。医院确诊为乙型肝炎，正在服药治疗。", "medical_record", "PII_008"),
    ("我被医生诊断为糖尿病。", "medical_record", "PII_008"),
    ("系统登录密码：B7!rK2@mQ9", "secret", "PII_009"),
    ("密码是 q7Z!p8R@", "secret", "PII_009"),
    ('{"password": "q7Z!p8R@"}', "secret", "PII_009"),
    ("API Key：sk-demoABCDEFGH123456", "secret", "PII_009"),
    ("姓名：张文博。电话：13900001234。地址：示例市育才路18号。", "combined_identity", "PII_010"),
    ("这位学生今年15岁。", "minor_info", "PII_011"),
])
@pytest.mark.parametrize("single", [False, True])
def test_ordinary_items_survive_full_and_single_selection(text, kind, operator, single, settings):
    if single:
        settings = settings.model_copy(update={"privacy_operator_ids": [operator]})
    assert kind in {f.risk_type for f in detect(text, settings)}


@pytest.mark.parametrize("age", ["0", "7", "15", "17", "七", "十", "十五", "十七"])
def test_minor_age(age, settings):
    assert "minor_info" in {f.risk_type for f in detect(f"今年{age}岁。", settings)}


@pytest.mark.parametrize("age", ["18", "35", "99", "105", "十八", "三十五", "一百零五", "18.5"])
def test_adult_age_is_not_a_minor_suffix(age, settings):
    assert "minor_info" not in {f.risk_type for f in detect(f"这位员工今年{age}岁。", settings)}


@pytest.mark.parametrize("text", [
    "三角形的内角和为180度。", "请翻到课本第十二页。", "密码必须包含数字和字母。",
    "密码：********", "password: required", "password: redacted",
    "医院确诊为乙型肝炎后一般需要治疗，这是医学知识。",
    "数学85分可以达到这次测试的录取线。",
])
def test_plain_controls(text, settings):
    assert not detect(text, settings)


def test_family_label_survives_gateway_phone_and_no_double_identity(settings, monkeypatch):
    text = "姓名：张文博。家长联系电话：13900001234。"
    start = text.index("139")
    monkeypatch.setattr(f_privacy_detection, "_call_presidio_analyzer", lambda *a: ([
        {"entity_type": "PHONE_NUMBER", "start": start, "end": start + 11, "score": .99}
    ], ""))
    settings = settings.model_copy(update={"privacy_combination_threshold": 3})
    findings = detect(text, settings)
    assert "parent_contact" in {f.risk_type for f in findings}
    assert "combined_identity" not in {f.risk_type for f in findings}
    selected = detect(text, settings.model_copy(update={"privacy_operator_ids": ["PII_006"]}))
    assert {f.risk_type for f in selected} == {"parent_contact"}


def test_external_default_payload_stays_minimal_but_selection_is_forwarded(settings):
    settings = settings.model_copy(update={"compliance_provider_mode": "api", "api_compliance_base_url": "http://unused/v1", "api_compliance_model": "unused"})
    assert set(api_privacy_detection._request_payload(unit("普通文本"), settings, None)) == {"language", "text"}
    selected = settings.model_copy(update={"privacy_operator_ids": ["PII_006"]})
    assert api_privacy_detection._request_payload(unit("普通文本"), selected, None)["target_entity_types"] == ["family_contact", "guardian_contact", "parent_contact"]


@pytest.mark.parametrize("text", [
    "我国介绍如何诊断为乙型肝炎以及治疗。",
    "其他课程介绍医院确诊为乙型肝炎后的处理。",
])
def test_pronoun_substrings_are_not_personal_context(text, settings):
    assert not detect(text, settings)


def test_family_email_is_one_combination_attribute(settings):
    findings = detect("姓名：张文博。家庭住址：示例市育才路18号。监护人邮箱：wenbo@example.com。", settings)
    assert {"person_name", "address", "parent_contact", "combined_identity"} <= {f.risk_type for f in findings}


def test_privacy_recall_overlaps_context_and_runs_once(tmp_path, settings, monkeypatch):
    import threading
    from text.api_pipeline import APICompliancePipeline
    from text.steps import b_document_context

    started = threading.Event()
    release = threading.Event()
    calls = []
    original = f_privacy_detection.run

    def recall(units, config):
        calls.append("recall")
        started.set()
        assert release.wait(3)
        return original(units, config)

    def context(units, config):
        assert started.wait(3)
        release.set()
        return [b_document_context._heuristic_context(item) for item in units]

    source = tmp_path / "ordinary.txt"
    source.write_text("这里是一段普通的教学材料。")
    monkeypatch.setattr(f_privacy_detection, "run", recall)
    monkeypatch.setattr(b_document_context, "run", context)
    settings.enable_presidio = True
    monkeypatch.setattr(f_privacy_detection, "_call_presidio_analyzer", lambda *a: ([], ""))
    pipeline = APICompliancePipeline(settings)
    pipeline.execute([str(source)], profile="privacy_only")
    assert calls == ["recall"]


@pytest.mark.parametrize("workers, budget", [(1, 8), (8, 1)])
def test_fragment_concurrency_respects_request_and_preserves_order(settings, monkeypatch, workers, budget):
    import threading
    from text.steps import c_privacy_fragment_adjudication as stage

    sample = unit("电话：13900001234，邮箱：sample@example.org。")
    result = api_privacy_detection.run([sample], settings)[0]
    ids = [f.finding_id for f in result.findings]
    assert len(ids) >= 2

    threads = []

    def complete(self, *, task_name, system_prompt, payload):
        threads.append(threading.get_ident())
        assert len(payload["findings"]) == 1
        finding_id = payload["findings"][0]["finding_id"]
        if finding_id == ids[0]:
            raise RuntimeError("one failed request")
        return {"adjudications": [{"finding_id": finding_id, "governance_action": "redact"}]}

    monkeypatch.setattr(stage.OpenAICompatibleComplianceClient, "complete_json", complete)
    monkeypatch.setenv("COMPLIANCE_LLM_MAX_CONCURRENCY", "8")
    monkeypatch.setenv("COMPLIANCE_RESOURCE_QWEN_CONCURRENCY", str(budget))
    settings.llm_max_concurrency = workers
    rows = stage.run([sample], [result], [], settings)
    assert set(threads) == {threading.get_ident()}
    assert [r.finding_id for r in rows] == ids
    assert [r.is_degraded for r in rows] == [True] + [False] * (len(ids) - 1)

    from common.enums import TrustLevel
    from text.steps import i_policy_decision

    [policy] = i_policy_decision.run([sample], [], [], settings, privacy_fragment_adjudications=rows)
    assert policy.trust_level == TrustLevel.DEGRADED


@pytest.mark.parametrize("number", ["1234 56 78 90", "+44 20 7946 1234", "987-654-3210"])
def test_grouped_contact_requires_phone_context(settings, number):
    findings = detect(f"Send messages to {number}.", settings)
    assert any(f.risk_type in {"phone", "phone_number"} and f.span.text == number for f in findings)
    assert not any(f.risk_type == "phone_number" for f in detect("Section 1234 56 78 90.", settings))


@pytest.mark.parametrize("lead,first", [
    ("The address is ", "123 Example Street"),
    ("Mail it to ", "P.O. Box 42 Test Office"),
])
def test_postal_block_preserves_offsets_and_stops_at_next_field(settings, lead, first):
    address = first + "\r\n Apt. 204\r\n Springfield\r\n Illinois 62701"
    source = lead + address + "\r\nPhone: 555-0100"
    findings = detect(source, settings)
    assert [f.span.text for f in findings if f.risk_type == "address"] == [address]
    assert not any("Phone:" in f.span.text for f in findings if f.span)


def test_address_does_not_consume_following_sentences(settings):
    findings = detect("Address: 123 Example Street\nPlease contact me tomorrow.", settings)
    assert [f.span.text for f in findings if f.risk_type == "address"] == ["123 Example Street"]


def test_messaging_number_is_not_an_extra_social_identity(settings, monkeypatch):
    text = "Send messages to 123 456 789"
    start = text.index("123")
    monkeypatch.setattr(f_privacy_detection, "_call_presidio_analyzer", lambda *args: ([
        {"entity_type": "QQ_NUMBER", "start": start, "end": len(text), "score": .8},
    ], ""))
    assert [f.risk_type for f in detect(text, settings)] == ["phone_number"]


@pytest.mark.parametrize("line", ["Springfield, IL 62701", "APO AE 09123", "New York, NY 10001-1234"])
def test_postal_code_continuation_stops_before_trailing_prose(settings, monkeypatch, line):
    street = "Example Road"
    address = street + "\n" + line
    source = address + " after the event."
    monkeypatch.setattr(f_privacy_detection, "_call_presidio_analyzer", lambda *args: ([
        {"entity_type": "LOCATION", "start": 0, "end": len(street), "score": .9},
    ], ""))
    assert [f.span.text for f in detect(source, settings) if f.risk_type == "address"] == [address]


def test_spoken_name_boundary_and_student_id(settings, monkeypatch):
    sample = "林小明这个孩子，学号B二零三杠二零二六。"
    monkeypatch.setattr(f_privacy_detection, "_call_presidio_analyzer", lambda *_: (
        [{"start": 0, "end": 1, "entity_type": "PERSON", "score": 0.85}], ""))
    settings.enable_presidio = True
    items = f_privacy_detection.run([unit(sample)], settings)[0].findings
    assert [f.span.text for f in items if f.risk_type == "person_name"] == ["林小明"]
    assert next(f for f in items if f.risk_type == "student_id").attributes["speech_normalized_value"] == "B203-2026"


def test_class_does_not_absorb_the_teacher_name(settings):
    items = detect("初二三班班主任张小明。", settings)
    assert [f.span.text for f in items if f.risk_type == "minor_info"] == ["初二三班"]


@pytest.mark.parametrize("label,number", [
    ("订餐电话", "8674321"),
    ("门店电话：", "86743210"),
    ("服务热线 ", "8674321"),
    ("座机：", "86743210"),
    ("固定电话\n", "8674321"),
    ("联系电话：", "010-86743210"),
    ("订餐电话", "0312-8674321"),
    ("电话", "01086743210"),
    ("电话：", "13900001234"),
    ("手机号：", "幺三九零零零零幺二三四"),
])
@pytest.mark.parametrize("suffix", ["", "\n19\n19"])
def test_phone_span_survives_other_rules(settings, label, number, suffix):
    text = f"示例店\n{label}{number}{suffix}"
    phones = [f for f in detect(text, settings) if f.risk_type == "phone_number"]
    assert [f.span.text for f in phones] == [number]
    assert phones[0].redaction_suggestion == "<PHONE>"


@pytest.mark.parametrize("text", [
    "订单号：8674321", "学号86743210", "验证码8674321", "20261229", "8674321",
    "电话咨询，订单号86743210", "电话：867432", "电话：8674321X", "电话：86743210A",
])
def test_local_phone_needs_direct_contact_label_and_whole_number(settings, text):
    assert not any(f.risk_type == "phone_number" for f in detect(text, settings))


def test_local_phone_respects_operator_selection(settings):
    text = "订餐电话：8674321"
    assert not detect(text, settings.model_copy(update={"privacy_operator_ids": ["PII_001"]}))
    selected = detect(text, settings.model_copy(update={"privacy_operator_ids": ["PII_002"]}))
    assert [f.span.text for f in selected] == ["8674321"]


@pytest.mark.parametrize("label,value", [
    ("客服热线", "6938124"), ("总机", "32458102"), ("服务专线", "5836-9001"),
    ("Tel.", "256 9012"), ("PHONE", "43215678"), ("电 话", "2873061"),
])
def test_contact_labels_are_independent_of_merchant_or_layout(settings, label, value):
    text = f"临时公告\n{label}：\n{value}\n批号 93826419"
    hits = [f.span.text for f in detect(text, settings) if f.risk_type == "phone_number"]
    assert hits == [value]


@pytest.mark.parametrize("line", ["hotel 7654321", "电话未填写，编号7654321", "客服编号 23459671",
                                  "取件号：3678-2230", "专线车次 2345891"])
def test_similar_numbers_are_not_labeled_contacts(settings, line):
    assert not any(f.risk_type == "phone_number" for f in detect(line, settings))
