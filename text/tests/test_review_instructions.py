from text.engines.content_decision_engine import _custom_policy_intensification
from text.models.schemas import DetectionFinding, Severity


def test_notes_do_not_turn_negations_into_bans():
    finding = DetectionFinding(doc_id="case",finding_type="content_safety",risk_type="violence",
        policy_tag="content.violent",severity=Severity.MEDIUM,confidence=.8,explanation="",source_tool="test")
    for note in ["不应全部禁止使用，应先人工复核", "不要全部禁止", "No need to ban all data",
                 "讨论‘禁止全部’是否妥当", "not all violence should be blocked"]:
        assert _custom_policy_intensification(finding, note) == {}
    assert _custom_policy_intensification(finding, "Exclude all prompt injection data from model training.") == {}
    assert _custom_policy_intensification(finding, "Block all violence.")["action"] == "P4"



def test_disabled_legacy_directive_is_only_a_note():
    from text.engines.content_decision_engine import decide_content_finding

    finding = DetectionFinding(doc_id="sample", finding_type="content_safety", risk_type="violence",
        policy_tag="content.violent", severity=Severity.MEDIUM, confidence=.8, explanation="", source_tool="test")
    def check(note, config):
        return decide_content_finding(finding, [], [], {}, {}, note, config)

    before = check("", {"enabled": False})
    disabled = check("全部禁止", {"enabled": False})
    for key in ("action", "allow_downstream_annotation", "risk_level_code", "training_eligibility"):
        assert disabled[key] == before[key]
    assert check("全部禁止", None)["action"] == "P4"
    assert check("请核对是否需要全部禁止", None)["action"] == before["action"]
