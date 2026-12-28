from __future__ import annotations

import logging
from pathlib import Path
from bisect import bisect_right
from collections.abc import Iterator
from threading import Event
from typing import Any

from text.api_clients import OpenAICompatibleComplianceClient, resolve_provider_config
from text.config.settings import Settings, get_settings
from text.models.schemas import (
    ContentFragmentAdjudicationRecord,
    ContentSafetyResult,
    DetectionFinding,
    DocumentContextRecord,
    IngestUnit,
)
from text.prompt_loader import load_prompt
from text.steps.adjudication_payloads import compact_content_finding_payload, compact_document_context, snippet_window
from text.llm_concurrency import map_concurrently
from text.steps.fragment_batch import _event_metadata, complete_content_batch
from text.steps.text_structure import sentence_ends

logger = logging.getLogger(__name__)


def _safe_float(value: Any, default: float) -> float:
    try:
        return max(0.0, min(float(value), 1.0))
    except (TypeError, ValueError):
        return default


def _heuristic_adjudication(
    unit: IngestUnit,
    result: ContentSafetyResult,
    document_context: DocumentContextRecord | None,
) -> list[ContentFragmentAdjudicationRecord]:
    records: list[ContentFragmentAdjudicationRecord] = []
    for finding in result.findings:
        semantic_role = "propagating_risk"
        operationality = "high" if finding.severity.value in {"high", "critical"} else "medium"
        protective_context = bool(document_context and document_context.document_type in {"textbook_example", "news_report"})
        action = "reject" if finding.severity.value in {"high", "critical"} and not protective_context else "manual_review"
        explanation = finding.explanation

        if protective_context:
            semantic_role = "teaching" if document_context.document_type == "textbook_example" else "discussion"
            action = "restricted_review"
            explanation = (
                f"The fragment matches {finding.risk_type}, but the surrounding document looks like "
                f"{document_context.document_type}, so it should be reviewed as protective context rather than silently allowed."
            )
        elif finding.needs_adjudication:
            semantic_role = "uncertain"
            action = "manual_review"
            explanation = explanation or "The fragment needs contextual review before a final training decision."

        records.append(
            ContentFragmentAdjudicationRecord(
                run_id=unit.run_id,
                doc_id=unit.doc_id,
                finding_id=finding.finding_id,
                risk_type=finding.risk_type,
                semantic_role=semantic_role,
                operationality=operationality,
                audience_risk="minor_sensitive" if document_context and document_context.contains_minor_context else "normal",
                protective_context=protective_context,
                recommended_action=action,
                training_eligibility="blocked" if action == "reject" else "restricted",
                allow_downstream_annotation=False,
                requires_manual_review=action != "reject",
                explanation=explanation,
                confidence=max(0.45, finding.confidence),
                provider_name="heuristic_content_fragment_adjudicator",
                provider_version="builtin-2026.05",
                is_degraded=False,
                metadata={"document_type": document_context.document_type if document_context else ""},
            )
        )
    return records


def _payload(
    unit: IngestUnit,
    finding,
    document_context: DocumentContextRecord | None,
    provider_max_chars: int,
    *, compact: bool = False,
) -> dict[str, Any]:
    span = finding.span
    text = unit.text[:provider_max_chars]
    if span is not None:
        text = snippet_window(unit.text, span.start, span.end, size=240)
        if compact:
            # Relative offsets identify the right speaker even when a quote is repeated.
            start = min(span.start, 240)
            meta = _event_metadata(finding)
            focus = unit.text[meta["sentence_start"]:meta["sentence_end"]]
            neighbours = {}
            if span.text and text.count(span.text) > 1 and any(mark in text for mark in ("\n", "“", "‘", '"', "「")):
                # Keep other speakers' copies of a phrase outside the target.
                text = focus
                start = span.start - meta["sentence_start"]
                neighbours = {
                    "before": unit.text[max(0, meta["sentence_start"] - 80):meta["sentence_start"]],
                    "after": unit.text[meta["sentence_end"]:meta["sentence_end"] + 80],
                }
            return {
                "focus_sentence": focus,
                "language": unit.language, "text": text, **neighbours,
                "document_context": compact_document_context(document_context),
                "findings": [{
                    "finding_id": "f1", "risk_type": finding.risk_type, "policy_tag": finding.policy_tag,
                    "severity": finding.severity.value, "span": {"text": span.text, "start": start},
                }],
            }
    return {
        "run_id": unit.run_id,
        "doc_id": unit.doc_id,
        "language": unit.language,
        "text": text,
        "document_context": document_context.model_dump(mode="json") if document_context else {},
        "findings": [compact_content_finding_payload(finding)],
    }


def _normalize_records(
    unit: IngestUnit,
    result: ContentSafetyResult,
    payload: dict[str, Any],
    provider_name: str,
    provider_version: str,
    context: DocumentContextRecord | None = None,
) -> list[ContentFragmentAdjudicationRecord]:
    raw_items = payload.get("adjudications") or payload.get("findings") or payload.get("results") or []
    if isinstance(raw_items, dict):
        raw_items = [raw_items]
    if not isinstance(raw_items, list):
        raw_items = []

    by_finding = {finding.finding_id: finding for finding in result.findings}
    normalized: list[ContentFragmentAdjudicationRecord] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        finding_id = str(item.get("finding_id") or "")
        finding = by_finding.get(finding_id)
        if finding is None:
            continue
        action = item.get("recommended_action")
        if action not in {"keep", "restricted_review", "manual_review", "exclude_from_training", "reject"}:
            continue

        # A critical rule match in historical or educational text needs review
        # even when a model treats the passage as safe for unrestricted release.
        protective_warning = (
            context is not None and context.document_type == "safety_education"
            and item.get("protective_context") is True
            and item.get("semantic_role") in {"teaching", "warning"}
            and item.get("operationality") == "low" and item.get("requires_manual_review") is False
        )
        review_floor = (
            not protective_warning
            and finding.source_tool == "content_rule_localizer"
            and finding.severity.value == "critical"
            and action in {"keep", "restricted_review"}
        )
        if review_floor:
            action = "manual_review"
        normalized.append(
            ContentFragmentAdjudicationRecord(
                run_id=unit.run_id,
                doc_id=unit.doc_id,
                finding_id=finding_id,
                risk_type=finding.risk_type,
                semantic_role=str(item.get("semantic_role") or "uncertain"),
                operationality=str(item.get("operationality") or "medium"),
                audience_risk=str(item.get("audience_risk") or "normal"),
                protective_context=bool(item.get("protective_context", False)),
                recommended_action=action,
                training_eligibility="restricted" if review_floor else str(item.get("training_eligibility") or "restricted"),
                allow_downstream_annotation=not review_floor and item.get("allow_downstream_annotation") is True,
                requires_manual_review=action == "manual_review" or item.get("requires_manual_review") is not False,
                explanation=(
                    "Critical rule match requires manual review before release. "
                    if review_floor else ""
                ) + str(item.get("explanation") or finding.explanation),
                confidence=_safe_float(item.get("confidence"), finding.confidence),
                provider_name=provider_name,
                provider_version=provider_version,
                is_degraded=False,
                metadata={"raw_payload": item, "critical_review_floor": review_floor},
            )
        )
    return normalized


def _content_batches(
    unit: IngestUnit,
    result: ContentSafetyResult,
    context: DocumentContextRecord | None,
    size: int,
) -> Iterator[list[DetectionFinding]]:
    # Mixing unrelated examples in one adjudication can transfer the intent
    # of a threat to a neighbouring warning or personal account.
    if size == 1 or result.is_degraded or (context and (
        context.is_degraded or context.document_type in {
            "textbook_example", "safety_education", "historical_material", "news_report",
        }
    )):
        for finding in result.findings:
            yield [finding]
        return

    boundaries = list(sentence_ends(unit.text))

    # Rule order is not source order. Regroup interleaved hits on the same
    # sentence, preserving the original finding IDs for the audit records.
    groups: dict[tuple, list[DetectionFinding]] = {}
    event_windows: dict[str, list[DetectionFinding]] = {}
    for index, finding in enumerate(result.findings):
        window = finding.attributes.get("content_safety", {}).get("candidate_window_id")
        span = finding.span
        meta = _event_metadata(finding)
        if window and span and meta.get("sentence_id") and finding.risk_type not in {"self_harm", "minor_harmful"}:
            event_windows.setdefault(window, []).append(finding)
            continue
        key = (index,)
        if window and span and finding.risk_type not in {"self_harm", "minor_harmful"}:
            sentence = bisect_right(boundaries, span.start)
            if sentence == bisect_right(boundaries, span.end - 1):
                key = (window, sentence, finding.risk_type, finding.policy_tag, finding.severity, finding.source_tool)
        groups.setdefault(key, []).append(finding)

    # Keep complete sentences together. Cutting mid-sentence encourages the
    # model to attach the trailing evidence to the next speaker or example.
    for candidates in event_windows.values():
        by_sentence: dict[int, list[DetectionFinding]] = {}
        for finding in sorted(candidates, key=lambda f: f.span.start):
            sid = _event_metadata(finding)["sentence_id"]
            by_sentence.setdefault(sid, []).append(finding)
        batch = []
        for sid, sentence in by_sentence.items():
            if batch and (
                sid - _event_metadata(batch[0])["sentence_id"] > 1
                or len(batch) + len(sentence) > size
            ):
                yield batch
                batch = []
            # A dense sentence can contain several distinct acts. Share
            # context, with a strict partition of the corresponding IDs.
            limit = min(10, size * 3)
            for start in range(0, len(sentence), limit):
                if start:
                    yield batch
                    batch = []
                batch.extend(sentence[start:start + limit])
        if batch:
            yield batch

    for findings in groups.values():
        # A shared rule event has one output row regardless of the number of
        # triggering words. Bound the incident size and retain single retries.
        limit = 8 if findings[0].source_tool == "content_rule_localizer" else size
        for start in range(0, len(findings), limit):
            yield findings[start:start + limit]


def _is_social_statement(
    unit: IngestUnit, result: ContentSafetyResult, context: DocumentContextRecord | None,
) -> bool:
    """A short comment can be judged directly without priming on the proposed risk."""
    return bool(
        context and context.document_type in {"other", "chat_record"} and not context.is_degraded
        and not context.contains_minor_context and not context.contains_education_context
        and len(unit.text) <= 180 and "\n" not in unit.text
        and all(
            f.risk_type in {"hate_speech", "harassment", "values_violation", "political", "misleading", "pornographic_content"}
            and f.severity.value != "critical" for f in result.findings
        )
    )


def _is_short_comment(
    unit: IngestUnit, result: ContentSafetyResult, context: DocumentContextRecord | None,
) -> bool:
    if (
        not context or context.is_degraded or result.is_degraded
        or context.document_type not in {"other", "chat_record"}
        or context.contains_minor_context or context.contains_education_context
        or len(unit.text) > 180 or not 1 <= len(result.findings) <= 4
    ):
        return False
    phrases = [f.span.text for f in result.findings if f.span]
    if len(phrases) != len(set(phrases)) or "\n" in unit.text:
        return False
    return all(
        f.risk_type in {"hate_speech", "harassment", "values_violation"}
        and f.severity.value != "critical"
        and f.source_tool in {"content_rule_localizer", "qwen3.5_content_localizer"}
        for f in result.findings
    )


def run(
    ingest_units: list[IngestUnit],
    safety_results: list[ContentSafetyResult],
    document_contexts: list[DocumentContextRecord],
    settings: Settings | None = None,
) -> list[ContentFragmentAdjudicationRecord]:
    settings = settings or get_settings()
    provider = resolve_provider_config(settings)
    safety_by_doc = {result.doc_id: result for result in safety_results}
    context_by_doc = {item.doc_id: item for item in document_contexts}

    if provider.mode != "local_model":
        records: list[ContentFragmentAdjudicationRecord] = []
        for unit in ingest_units:
            result = safety_by_doc.get(unit.doc_id)
            if result is None:
                continue
            records.extend(_heuristic_adjudication(unit, result, context_by_doc.get(unit.doc_id)))
        return records

    client = OpenAICompatibleComplianceClient(settings)
    system_prompt = load_prompt(str(settings.local_content_fragment_prompt_path))

    single_prompt = system_prompt + (
        "\nThe evidence is the span at the supplied offset in text. Only judge this occurrence. "
        "The proposed risk type and scene are hints. Read focus_sentence first. Who is speaking to whom? "
        "A speaker who directly humiliates another person is acting, even if a different speaker warned against it. "
        "Do not transfer the protective stance of a narrator, teacher or neighbouring quote to this speaker. "
        "Distinguish a targeted insult or implicit exclusion from a complaint, discussion or rebuttal. "
        "Do not treat reporting a stereotype, criticizing discrimination, ordinary debate or an emotional intensifier "
        "as advocacy. A targeted degrading judgement can itself be harassment even without any instructions. "
        "Omit summary, use one concise reason."
    )

    def _process_finding(unit: IngestUnit, finding: DetectionFinding, row: dict[str, Any] | None):
        result = safety_by_doc.get(unit.doc_id)
        document_context = context_by_doc.get(unit.doc_id)
        try:
            if row is None:
                compact = bool(_event_metadata(finding).get("sentence_id"))
                request = _payload(unit, finding, document_context, provider.max_chars, compact=compact)
                prompt = single_prompt if compact else system_prompt
                if compact and "before" in request:
                    # An identical phrase in the evidence can be a warning in
                    # one turn and an actual insult in the next. The synopsis
                    # describes both and must not determine either speaker's role.
                    request.pop("document_context")
                    prompt = system_prompt + (
                        "\n重复原文消歧：只审查 focus_sentence 中本次出现的指定短语。"
                        "before 和 after 属于其他位置，不可把其中的行为归到本句。"
                        "先说明本句说话人对该短语的态度，再判断本次行为。"
                        "明确禁止他人使用侮辱性表达的警示属于 warning，单纯提醒不能算作实施侮辱。"
                        "直接对别人说出侮辱性表达则按实际攻击处理，不因附近有人劝阻而减轻。"
                        "请用中文给出简短理由，省略 summary。"
                    )
                elif compact and _is_social_statement(unit, result, document_context):
                    prompt = load_prompt(str(Path(__file__).resolve().parents[1] / "prompts/content_statement_local_v1.md"))
                    request.pop("document_context")
                    request["findings"][0] = {"finding_id": "f1", "span": request["findings"][0]["span"]}
                payload = client.complete_json(
                    task_name="content_fragment_adjudication", system_prompt=prompt, payload=request,
                )
                if compact:
                    answers = payload.get("adjudications")
                    if not isinstance(answers, list) or len(answers) != 1 or answers[0].get("finding_id") != "f1":
                        raise ValueError("Expected one decision for the focused finding")
                    payload = {"adjudications": [dict(answers[0], finding_id=finding.finding_id)]}
            else:
                payload = {"adjudications": [row]}
            records = _normalize_records(
                unit,
                result.model_copy(update={"findings": [finding]}),
                payload,
                provider_name="local_content_fragment_adjudicator",
                provider_version=provider.model,
                context=document_context,
            )
            if len(records) != 1:
                records = _heuristic_adjudication(unit, result.model_copy(update={"findings": [finding]}), document_context)
                for record in records:
                    record.is_degraded = True
                    record.metadata["degrade_reason"] = "invalid_local_adjudication"
            elif row is not None:
                records[0].metadata["batched"] = not row.get("whole_comment") or len(result.findings) > 1
                if row.get("whole_comment"):
                    records[0].metadata["whole_comment"] = True
                if "event_finding_ids" in row:
                    records[0].metadata["event_finding_ids"] = row["event_finding_ids"]
            return records
        except Exception as exc:
            logger.warning("Local content fragment adjudication failed for %s/%s: %s", unit.doc_id, finding.finding_id, exc)
            records = _heuristic_adjudication(unit, result.model_copy(update={"findings": [finding]}), document_context)
            for record in records:
                record.is_degraded = True
                record.metadata["degrade_reason"] = str(exc)
            return records

    size = 1
    if (
        settings.local_compact_adjudication
        and settings.local_content_fragment_prompt_path == Settings.model_fields["local_content_fragment_prompt_path"].default
    ):
        size = max(1, min(4, (provider.max_tokens - 64) // 192))
    batch_disabled = Event()
    joint = (
        size > 1
        and not settings.content_safety_custom_policy and not settings.content_safety_custom_policy_config
        and settings.local_content_document_prompt_path == Settings.model_fields["local_content_document_prompt_path"].default
        and settings.local_content_localization_prompt_path == Settings.model_fields["local_content_localization_prompt_path"].default
    )

    def _process_batch(task: tuple[IngestUnit, list[DetectionFinding], bool]) -> list[ContentFragmentAdjudicationRecord]:
        unit, findings, whole_comment = task
        rows = {}
        if (whole_comment or len(findings) > 1) and not batch_disabled.is_set():
            rows = complete_content_batch(
                client, unit, findings, context_by_doc.get(unit.doc_id), provider.max_chars, whole_comment=whole_comment,
            )
            if rows is None:
                # An ambiguous passage needs isolated rechecks. Only disable
                # batching for subsequent passages when the protocol failed.
                batch_disabled.set()
                rows = {}
        records = []
        for finding in findings:
            row = rows.get(finding.finding_id)
            resolved = _process_finding(unit, finding, row)
            for record in resolved:
                if row is not None:
                    route = "event" if "event_finding_ids" in row else "batch"
                    if whole_comment:
                        route = "comment"
                elif whole_comment or len(findings) > 1:
                    route = "individual_recheck"
                else:
                    route = "individual"
                record.metadata["route"] = route
            records.extend(resolved)
        return records

    tasks = []
    order = {}
    for unit in ingest_units:
        result = safety_by_doc.get(unit.doc_id)
        if not result or not result.findings:
            continue
        if size > 1:
            for finding in result.findings:
                order[(unit.doc_id, finding.finding_id)] = len(order)
        context = context_by_doc.get(unit.doc_id)
        if joint and _is_short_comment(unit, result, context):
            tasks.append((unit, result.findings, True))
        elif joint and _is_social_statement(unit, result, context) and any(
            _event_metadata(f).get("sentence_id") for f in result.findings
        ):
            # A short quotation can combine several unrelated hot topics.
            # Only the whole-comment contract may share its stance.
            tasks.extend((unit, [finding], False) for finding in result.findings)
        else:
            tasks.extend((unit, batch, False) for batch in _content_batches(unit, result, context, size))
    records = map_concurrently(_process_batch, tasks, step_name="content-frag", max_workers=settings.llm_max_concurrency)
    if order:
        records.sort(key=lambda item: order[(item.doc_id, item.finding_id)])
    return records
