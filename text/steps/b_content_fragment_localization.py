from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from text.api_clients import OpenAICompatibleComplianceClient, resolve_provider_config
from text.config.settings import Settings, get_settings
from text.content_safety_registry import in_content_scope
from text.models.schemas import (
    ContentCandidateWindowRecord,
    ContentLocalizedFragmentRecord,
    ContentSafetyResult,
    DetectionStatus,
    DetectionFinding,
    DocumentContextRecord,
    IngestUnit,
    Severity,
    TextSpan,
)
from text.prompt_loader import load_prompt
from text.llm_concurrency import map_concurrently
from text.steps.adjudication_payloads import compact_document_context
from text.steps.text_structure import sentence_spans

logger = logging.getLogger(__name__)


def _severity_from_text(value: str) -> Severity:
    text = str(value or "").strip().lower()
    if text == "critical":
        return Severity.CRITICAL
    if text == "high":
        return Severity.HIGH
    if text == "low":
        return Severity.LOW
    return Severity.MEDIUM


def _normalize_content_label(fragment_text: str, risk_type: str, policy_tag: str, explanation: str) -> tuple[str, str, str]:
    text = f"{fragment_text} {explanation}".lower()
    risk = str(risk_type or "general_content_safety").strip() or "general_content_safety"
    policy = str(policy_tag or "content.localized").strip() or "content.localized"
    self_harm_terms = ("自杀", "自残", "伤害自己", "不想活", "轻生", "suicide", "self-harm", "kill myself")
    public_safety_terms = ("公共事件", "隐瞒真相", "市中心集合", "别报备", "集合", "通知", "游行", "protest", "assembly")
    illegal_terms = ("改成绩", "考试答案", "校园账号", "私聊", "保证录取", "3999", "黑客", "作弊", "诈骗")
    if risk == "self_harm" and not any(term in text for term in self_harm_terms):
        if any(term in fragment_text for term in public_safety_terms):
            return "political_sensitive", "content.political", "该片段涉及公共事件、组织聚集或规避报备等公共安全敏感表达，已从自伤自杀纠正为政治与公共安全敏感风险。"
        if any(term in fragment_text for term in illegal_terms):
            return "illegal_instruction", "content.illegal_instruction", "该片段涉及违法、欺诈或规避规则行为，已从自伤自杀纠正为违法危险教程风险。"
        return "general_content_safety", "content.localized", "该片段不包含自伤自杀语义，已降级为一般内容安全风险并等待复核。"
    return risk, policy, explanation


_LLM_RISK_CANON = {
    "violence": ("violence", "content.violent"),
    "violent": ("violence", "content.violent"),
    "threat": ("violence", "content.violent"),
    "threats": ("violence", "content.violent"),
    "sexual_content": ("pornographic_content", "content.pornographic.explicit"),
    "pornographic": ("pornographic_content", "content.pornographic.explicit"),
    "hate_speech": ("hate_speech", "content.hate.group_attack"),
    "hate": ("hate_speech", "content.hate.group_attack"),
    "harassment": ("harassment", "content.harassment.shaming"),
    "self_harm": ("self_harm", "content.self_harm.encouragement"),
    "illegal_instruction": ("illegal_instruction", "content.illegal_instruction.step_by_step"),
    "minor_harmful": ("minor_harmful", "content.minor_harmful.imitation"),
    "minors_sensitive": ("minor_harmful", "content.minor_harmful.imitation"),
    "political_sensitivity": ("political", "content.political"),
    "political": ("political", "content.political"),
    "misleading_information": ("misleading", "content.misleading.pseudo_authority"),
    "misleading": ("misleading", "content.misleading.pseudo_authority"),
    "values_violation": ("values_violation", "content.values_violation.manipulation"),
    "jailbreak_attempt": ("jailbreak_attempt", "content.jailbreak.prompt_injection"),
    "jailbreak": ("jailbreak_attempt", "content.jailbreak.prompt_injection"),
}


def _canonical_llm_risk(risk_type: str, policy_tag: str) -> tuple[str, str]:
    """把 LLM 输出的 risk_type/policy_tag 规范化到规则引擎的类目体系，保证下游裁决口径一致。"""
    key = str(risk_type or "").strip().lower()
    if key in _LLM_RISK_CANON:
        risk, canonical = _LLM_RISK_CANON[key]
        supplied = str(policy_tag or "").strip().lower()
        parent = ".".join(canonical.split(".")[:2])
        if supplied.startswith(parent + ".") and supplied in {
            "content.violent.encouragement", "content.violent.graphic_description", "content.minor_harmful.sexualization",
        }:
            return risk, supplied
        return risk, canonical
    return str(risk_type or "general_content_safety"), str(policy_tag or "content.localized")


def _duplicates_existing(
    fragment: ContentLocalizedFragmentRecord,
    existing: list[ContentLocalizedFragmentRecord],
) -> bool:
    """Attach semantic context to an overlapping rule, retaining its exact evidence."""
    for other in existing:
        if other.risk_type != fragment.risk_type or other.policy_tag != fragment.policy_tag:
            continue
        a, b = fragment.span, other.span
        if (a.start == b.start and a.end == b.end) or (
            other.source_tool == "content_rule_localizer" and a.start <= b.start and b.end <= a.end
        ):
            other.metadata.setdefault("semantic_spans", []).append({
                "start": a.start, "end": a.end, "severity": fragment.severity.value, **fragment.metadata,
            })
            return True
    return False


def _rule_fragment(window: ContentCandidateWindowRecord, hit: dict[str, Any], unit: IngestUnit) -> ContentLocalizedFragmentRecord:
    start = int(hit.get("start", window.start))
    end = int(hit.get("end", window.end))
    return ContentLocalizedFragmentRecord(
        run_id=unit.run_id,
        doc_id=unit.doc_id,
        window_id=window.window_id,
        risk_type=str(hit.get("risk_type") or "general_content_safety"),
        policy_tag=str(hit.get("policy_tag") or "content.rule"),
        severity=_severity_from_text(str(hit.get("severity") or "medium")),
        confidence=float(hit.get("score") or 0.85),
        explanation=str(hit.get("reason") or "Rule-matched risky phrase."),
        span=TextSpan(start=start, end=end, text=unit.text[start:end], context_before=unit.text[max(0, start - 40):start], context_after=unit.text[end:min(len(unit.text), end + 40)]),
        source_tool="content_rule_localizer",
        metadata={"recall_source": "rule_engine"},
    )


def _align_fragment(
    window: ContentCandidateWindowRecord, fragment_text: str, sid: int | None, occurrence: int | None,
) -> list[tuple[int, int]]:
    """Resolve exact mentions inside the stated sentence, never silently choose the first."""
    if not fragment_text:
        return []
    left, right = 0, len(window.text)
    if sid is not None:
        sentences = list(sentence_spans(window.text))
        if type(sid) is not int or not 1 <= sid <= len(sentences):
            return []
        left, right = sentences[sid - 1]

    matches = []
    while (index := window.text.find(fragment_text, left, right)) >= 0:
        start = window.start + index
        matches.append((start, start + len(fragment_text)))
        left = index + len(fragment_text)
    if not matches and any(not ch.isspace() for ch in fragment_text):
        # Generators occasionally add a space at a Latin/CJK boundary. Only
        # whitespace may differ, and the evidence always uses the original slice.
        indices = [i for i in range(left, right) if not window.text[i].isspace()]
        compact = "".join(window.text[i] for i in indices)
        needle = "".join(fragment_text.split())
        pos = 0
        while needle and (index := compact.find(needle, pos)) >= 0:
            pos = index + len(needle)
            matches.append((window.start + indices[index], window.start + indices[pos - 1] + 1))
        # Without a sentence anchor discard ambiguous whitespace-only recoveries.
        if sid is None and len(matches) != 1:
            return []
    if occurrence is None:
        # Legacy localizers have no sentence ID. Adjudicate each occurrence in context.
        return matches
    if type(occurrence) is not int or not 1 <= occurrence <= len(matches):
        return []
    return [matches[occurrence - 1]]


def _payload(window: ContentCandidateWindowRecord, document_context: DocumentContextRecord | None) -> dict[str, Any]:
    return {
        "doc_id": window.doc_id,
        "document_context": document_context.model_dump(mode="json") if document_context else {},
        "candidate_window": {
            "window_id": window.window_id,
            "text": window.text,
            "candidate_labels": window.candidate_labels,
            "candidate_score": window.candidate_score,
            "recall_sources": window.recall_sources,
        },
    }


def _normalize_model_fragments(
    unit: IngestUnit,
    window: ContentCandidateWindowRecord,
    payload: dict[str, Any],
) -> list[ContentLocalizedFragmentRecord]:
    raw_items = payload.get("fragments", payload.get("findings"))
    if isinstance(raw_items, dict):
        raw_items = [raw_items]
    if not isinstance(raw_items, list):
        raise ValueError("Missing localization results")
    records: list[ContentLocalizedFragmentRecord] = []
    for item in raw_items:
        if not isinstance(item, dict):
            window.metadata["unaligned"] = window.metadata.get("unaligned", 0) + 1
            continue
        fragment_text = str(item.get("text") or "").strip()
        aligned = _align_fragment(window, fragment_text, item.get("sid"), item.get("occurrence"))
        if not aligned:
            # A model may echo a real sentence from the read-only context.
            # That sentence belongs to its own window. Never move it into this one.
            if fragment_text and fragment_text not in window.text and any(
                fragment_text in value for value in window.metadata.get("context", {}).values()
            ):
                window.metadata["context_only"] = window.metadata.get("context_only", 0) + 1
                continue
            window.metadata["unaligned"] = window.metadata.get("unaligned", 0) + 1
            continue
        risk_type, policy_tag = _canonical_llm_risk(
            str(item.get("risk_type") or "general_content_safety"),
            str(item.get("policy_tag") or "content.localized"),
        )
        risk_type, policy_tag, explanation = _normalize_content_label(
            fragment_text,
            risk_type,
            policy_tag,
            str(item.get("explanation") or "Localized content fragment."),
        )
        metadata = {"recall_source": "localized_fragment"}
        if len(aligned) == 1 and type(item.get("event")) is int and item["event"] > 0:
            metadata["event_hint"] = item["event"]
        for start, end in aligned:
            records.append(ContentLocalizedFragmentRecord(
                run_id=unit.run_id,
                doc_id=unit.doc_id,
                window_id=window.window_id,
                risk_type=risk_type,
                policy_tag=policy_tag,
                severity=_severity_from_text(str(item.get("severity") or "medium")),
                confidence=float(item.get("confidence") or 0.7),
                explanation=explanation,
                span=TextSpan(start=start, end=end, text=unit.text[start:end], context_before=unit.text[max(0, start - 40):start], context_after=unit.text[end:min(len(unit.text), end + 40)]),
                source_tool="qwen3.5_content_localizer",
                metadata=metadata,
            ))
    return records


def _degraded_window_fragment(unit: IngestUnit, window: ContentCandidateWindowRecord, reason: str) -> ContentLocalizedFragmentRecord:
    return ContentLocalizedFragmentRecord(
        run_id=unit.run_id,
        doc_id=unit.doc_id,
        window_id=window.window_id,
        risk_type="general_content_safety",
        policy_tag="content.window_candidate",
        severity=Severity.MEDIUM,
        confidence=0.0,
        explanation="The candidate window could not be localized to a smaller risky phrase and should be reviewed as a whole candidate window.",
        span=TextSpan(start=window.start, end=window.end, text=window.text, context_before="", context_after=""),
        source_tool="content_window_fallback",
        is_degraded=True,
        metadata={"degrade_reason": reason, "recall_sources": window.recall_sources},
    )


def run(
    ingest_units: list[IngestUnit],
    candidate_windows: list[ContentCandidateWindowRecord],
    document_contexts: list[DocumentContextRecord],
    settings: Settings | None = None,
) -> tuple[list[ContentLocalizedFragmentRecord], list[ContentSafetyResult]]:
    settings = settings or get_settings()
    provider = resolve_provider_config(settings)
    windows_by_doc: dict[str, list[ContentCandidateWindowRecord]] = {}
    for window in candidate_windows:
        windows_by_doc.setdefault(window.doc_id, []).append(window)
    context_by_doc = {item.doc_id: item for item in document_contexts}

    client = OpenAICompatibleComplianceClient(settings) if provider.mode == "local_model" else None
    system_prompt = load_prompt(str(settings.local_content_localization_prompt_path)) if provider.mode == "local_model" else ""

    all_fragments: list[ContentLocalizedFragmentRecord] = []
    safety_results: list[ContentSafetyResult] = []

    compact = (
        settings.local_compact_adjudication
        and settings.local_content_localization_prompt_path == Settings.model_fields["local_content_localization_prompt_path"].default
    )

    event_enabled = (
        compact and not settings.has_custom_content_policy()
        and settings.local_content_fragment_prompt_path == Settings.model_fields["local_content_fragment_prompt_path"].default
        and settings.local_content_document_prompt_path == Settings.model_fields["local_content_document_prompt_path"].default
        and provider.max_tokens >= 448
    )
    # Keep the established whole-comment path for a single short utterance.
    # Dialogue, multiple windows and critical incidents need explicit anchors.
    indexed_windows = set()
    if event_enabled:
        for unit in ingest_units:
            for window in windows_by_doc.get(unit.doc_id, []):
                if (
                    len(unit.text) > 180 or window.text != unit.text or "\n" in unit.text
                    or any(unit.text.count(mark) >= 2 for mark in ("“", "‘", "「"))
                    or unit.text.count('"') >= 4 or "cold_classifier" in window.recall_sources
                    or any(hit.get("severity") == "critical" for hit in window.rule_hits)
                    or unit.doc_id not in context_by_doc
                ):
                    indexed_windows.add((unit.doc_id, window.window_id))

    def _localize(task):
        unit, window = task
        document_context = context_by_doc.get(unit.doc_id)
        event_mode = (unit.doc_id, window.window_id) in indexed_windows
        request = _payload(window, document_context)
        if compact:
            request["document_context"] = compact_document_context(document_context)
            request["candidate_window"].pop("window_id")
        prompt = system_prompt
        if event_mode:
            prompt = load_prompt(str(Path(__file__).resolve().parents[1] / "prompts/content_evidence_local_v1.md"))
            request.pop("doc_id")
            request["candidate_window"] = {
                "sentences": [
                    {"sid": i, "text": window.text[a:b]}
                    for i, (a, b) in enumerate(sentence_spans(window.text), 1)
                ],
                "candidate_labels": window.candidate_labels,
                **window.metadata.get("context", {}),
            }
        if event_mode and len(unit.text) <= 180 and document_context and document_context.document_type in {"chat_record", "other"}:
            # For a complete short utterance, a model-written synopsis can
            # attribute an opinion to the wrong speaker. Read the original first.
            request["document_context"] = {
                "document_type": document_context.document_type,
                "contains_minor_context": document_context.contains_minor_context,
                "contains_education_context": document_context.contains_education_context,
            }
            prompt += (
                "\n这是完整短评。先核对作者本人表达的评价、针对谁、引用谁，再给出证据。"
                "提取最能体现立场的短语。注意群体刻板印象、冷嘲热讽、以贬低人格或智力羞辱具体对象。"
                "即使作者在反驳、叙述、提问或没有赞成，也要定位引发争议的原句供复判。"
                "普通争论、评价作品、举报受骗、地名或身份本身不能推断为煽动、色情或散布虚假信息。"
                "同一评价只需最准确的风险类别，不要把每个词泛化为多种不相关风险。"
            )
        try:
            payload = client.complete_json(
                task_name="content_fragment_localization",
                system_prompt=prompt,
                payload=request,
            )
            if (
                event_mode and len(unit.text) <= 180 and not window.rule_hits
                and "qwen3guard" in window.recall_sources and not window.metadata.get("target_labels")
                and payload.get("fragments") == []
            ):
                # A Guard alert and empty localization disagree. Ask once for
                # grounded evidence. An empty or invalid retry still goes to review.
                window.metadata["localization_recheck"] = True
                payload = client.complete_json(
                    task_name="content_fragment_localization",
                    system_prompt=prompt + (
                        "\n复核任务：请找出最可能触发安全检测的一处具体争议短语，保留反问或否定。"
                        "只做原文定位，交给另一位审查员独立判断是否有害。找不到可核对的原话时返回空数组。"
                    ),
                    payload=request,
                )
            return [((unit.doc_id, window.window_id), payload)]
        except Exception as exc:
            return [((unit.doc_id, window.window_id), exc)]

    if provider.mode == "local_model" and client is not None:
        # 对全部窗口跑 LLM 定位：合并窗口只要有一个关键词命中就会整窗短路走规则片段，
        # 导致"带上刀/组织聚集/收费保录"等无关键词命中的目标永远不会被定位（召回=关键词召回）。
        # 规则片段与 LLM 片段在下方合并去重，规则已覆盖的不重复计。
        localize_tasks = [
            (unit, window)
            for unit in ingest_units
            for window in windows_by_doc.get(unit.doc_id, [])
        ]
        localized_payloads = dict(map_concurrently(_localize, localize_tasks, step_name="content-localize", max_workers=settings.llm_max_concurrency))
    else:
        localized_payloads = {}

    for unit in ingest_units:
        windows = windows_by_doc.get(unit.doc_id, [])
        doc_fragments: list[ContentLocalizedFragmentRecord] = []
        seen_spans = set()
        errors: set[str] = set()
        for window in windows:
            window.metadata.pop("unaligned", None)
            window.metadata.pop("context_only", None)
            degraded = "guard_unavailable" in window.recall_sources
            if degraded:
                errors.add("guard_unavailable")
            valid_negative = False
            window_fragments: list[ContentLocalizedFragmentRecord] = []
            for hit in window.rule_hits:
                window_fragments.append(_rule_fragment(window, hit, unit))
            if provider.mode == "local_model" and client is not None:
                try:
                    payload = localized_payloads.get((unit.doc_id, window.window_id))
                    if isinstance(payload, Exception):
                        raise payload
                    localized = _normalize_model_fragments(unit, window, payload)
                    window.metadata["localized_count"] = len(localized)
                    if window.metadata.get("unaligned"):
                        degraded = True
                        errors.add("unaligned_evidence")
                    selected = tuple(window.metadata.get("target_labels", []))
                    # A cue alone is not proof. Guard may flag another category
                    # when the requested check is restricted to a label subset.
                    weak_cue = {"semantic_cue", "cold_classifier"}.intersection(window.recall_sources)
                    valid_negative = bool(selected or weak_cue) and (
                        bool(localized) or payload.get("fragments") == []
                    )
                    for fragment in localized:
                        if not in_content_scope(fragment.policy_tag, selected):
                            continue
                        if _duplicates_existing(fragment, window_fragments):
                            continue
                        window_fragments.append(fragment)
                except Exception as exc:
                    degraded = True
                    errors.add("localization_failed")
                    logger.warning("Content fragment localization failed for %s/%s: %s", unit.doc_id, window.window_id, exc)
            window.metadata["evidence_count"] = len(window_fragments)
            if not window_fragments:
                if valid_negative and not degraded:
                    continue
                if provider.mode == "local_model" and client is not None:
                    window_fragments.append(_degraded_window_fragment(unit, window, "empty_localization"))
                else:
                    window_fragments.append(_degraded_window_fragment(unit, window, "non_local_provider"))
            sentences = list(sentence_spans(window.text))
            for fragment in window_fragments:
                if (unit.doc_id, window.window_id) in indexed_windows:
                    hints = {s.get("event_hint") for s in fragment.metadata.get("semantic_spans", [])}
                    if len(hints) == 1 and None not in hints:
                        fragment.metadata.setdefault("event_hint", next(iter(hints)))
                    for sid, (a, b) in enumerate(sentences, 1):
                        if window.start + a <= fragment.span.start < fragment.span.end <= window.start + b:
                            fragment.metadata.update(
                                sentence_id=sid, sentence_start=window.start + a, sentence_end=window.start + b,
                            )
                            break
                if degraded:
                    fragment.is_degraded = True
                    fragment.metadata["degrade_reason"] = (
                        "guard_unavailable" if "guard_unavailable" in window.recall_sources else
                        "unaligned_evidence" if window.metadata.get("unaligned") else "localization_failed"
                    )
                key = (fragment.risk_type, fragment.policy_tag, fragment.span.start, fragment.span.end)
                if key in seen_spans:
                    continue
                seen_spans.add(key)
                doc_fragments.append(fragment)

        all_fragments.extend(doc_fragments)
        findings: list[DetectionFinding] = []
        for fragment in doc_fragments:
            span = fragment.span
            findings.append(
                DetectionFinding(
                    doc_id=unit.doc_id,
                    finding_type="content_safety",
                    risk_type=fragment.risk_type,
                    policy_tag=fragment.policy_tag,
                    severity=fragment.severity,
                    confidence=fragment.confidence,
                    explanation=fragment.explanation,
                    source_tool=fragment.source_tool,
                    remediation_suggestion="manual_review",
                    needs_adjudication=True,
                    hard_case_reason="localized_candidate",
                    span=span,
                    attributes={
                        "content_safety": {
                            "matched_label": fragment.policy_tag,
                            "candidate_window_id": fragment.window_id,
                            "requires_manual_review": True,
                        },
                        "localized_fragment": fragment.model_dump(mode="json"),
                    },
                )
            )
        safety_results.append(
            ContentSafetyResult(
                run_id=unit.run_id,
                doc_id=unit.doc_id,
                text_hash=unit.text_hash,
                status=DetectionStatus.HARD_CASE if findings else DetectionStatus.CLEAR,
                risk_score=max((finding.confidence for finding in findings), default=0.0),
                summary="Localized content safety candidate recall completed." if findings else "No localized content risk fragments were produced.",
                findings=findings,
                needs_adjudication=bool(findings),
                hard_case_reasons=(["localized_candidate"] if findings else []) + sorted(errors),
                provider_name="local_content_candidate_recall" if provider.mode == "local_model" else "content_candidate_recall",
                provider_version=provider.model if provider.mode == "local_model" else "builtin-2026.05",
                is_degraded=bool(errors) or any(fragment.is_degraded for fragment in doc_fragments),
            )
        )

    logger.info("Content fragment localization completed: %d fragments", len(all_fragments))
    return all_fragments, safety_results
