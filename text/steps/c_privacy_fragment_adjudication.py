from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from threading import Event
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from text.api_clients import OpenAICompatibleComplianceClient, resolve_provider_config
from text.config.settings import Settings, get_settings
from text.llm_concurrency import map_concurrently
from text.models.schemas import (
    DetectionFinding,
    DocumentContextRecord,
    IngestUnit,
    PrivacyDetectionResult,
    PrivacyFragmentAdjudicationRecord,
)
from text.prompt_loader import load_prompt
from text.steps.adjudication_payloads import compact_document_context, compact_privacy_finding_payload, snippet_window
from text.steps.fragment_batch import complete_privacy_batch, privacy_batch_size

logger = logging.getLogger(__name__)


STRONG_PRIVACY_TYPES = {
    "address",
    "bank_card",
    "credential",
    "email",
    "guardian_contact",
    "health_record",
    "id_card",
    "medical_record",
    "minor_info",
    "parent_contact",
    "password",
    "phone",
    "phone_number",
    "secret",
    "student_id",
}

STRICT_EDUCATION_DOCUMENT_TYPES = {
    "grade_record",
    "home_school_communication",
    "student_record",
}

GENERALIZE_PRIVACY_TYPES = {
    "address",
    "education_record",
    "medical_record",
    "minor_info",
    "student_id",
}


def _safe_float(value: Any, default: float) -> float:
    try:
        return max(0.0, min(float(value), 1.0))
    except (TypeError, ValueError):
        return default


def _conservative_privacy_action(risk_type: str) -> str:
    if risk_type == "combined_identity":
        return "manual_review"
    if risk_type in GENERALIZE_PRIVACY_TYPES:
        return "generalize"
    return "redact"


def _requires_privacy_floor(
    finding: Any,
    document_context: DocumentContextRecord | None,
) -> bool:
    risk_type = str(getattr(finding, "risk_type", "") or "")
    if risk_type in STRONG_PRIVACY_TYPES or risk_type == "combined_identity":
        return True
    if risk_type == "person_name" and document_context:
        return document_context.document_type in STRICT_EDUCATION_DOCUMENT_TYPES or document_context.contains_minor_context
    return False


def _apply_conservative_privacy_floor(
    record: PrivacyFragmentAdjudicationRecord,
    finding: Any,
    document_context: DocumentContextRecord | None,
) -> PrivacyFragmentAdjudicationRecord:
    if not _requires_privacy_floor(finding, document_context):
        return record
    risk_type = str(getattr(finding, "risk_type", "") or record.risk_type or "")
    action = _conservative_privacy_action(risk_type)
    explanation = record.explanation or getattr(finding, "explanation", "") or (
        f"This {risk_type} span is treated conservatively because it may expose student or personal privacy."
    )
    return record.model_copy(
        update={
            "fragment_truth": "real_pii" if risk_type != "combined_identity" else "uncertain",
            "governance_action": action,
            "can_keep": False,
            "requires_manual_review": bool(record.requires_manual_review or action == "manual_review"),
            "training_impact": record.training_impact or "强隐私片段不得以原始形式进入训练样本。",
            "annotation_impact": record.annotation_impact or "下游标注应使用脱敏或泛化后的文本。",
            "explanation": explanation,
            "metadata": {
                **dict(record.metadata or {}),
                "conservative_privacy_floor": True,
                "document_type": document_context.document_type if document_context else "",
            },
        }
    )


def _heuristic_adjudication(
    unit: IngestUnit,
    result: PrivacyDetectionResult,
    document_context: DocumentContextRecord | None,
) -> list[PrivacyFragmentAdjudicationRecord]:
    records: list[PrivacyFragmentAdjudicationRecord] = []
    for finding in result.findings:
        privacy_context = dict(finding.attributes.get("privacy_context", {}) or {})
        explanation = str(privacy_context.get("context_explanation") or finding.explanation or "")
        fragment_truth = "real_pii"
        action = "redact"
        can_keep = False
        manual_review = bool(finding.needs_adjudication)

        if finding.risk_type == "combined_identity":
            action = "manual_review"
            manual_review = True
            explanation = explanation or "Multiple identity attributes combine into a stronger re-identification risk."
        elif document_context and document_context.document_type == "textbook_example":
            if finding.risk_type == "person_name":
                fragment_truth = "contextual_example"
                action = "manual_review"
                manual_review = True
                explanation = explanation or "The name appears in a textbook-style example, so it needs review before retention."
        elif document_context and document_context.document_type in {"student_record", "grade_record", "home_school_communication"}:
            fragment_truth = "real_pii"
            action = "generalize" if finding.risk_type in {"address", "education_record"} else "redact"
            explanation = explanation or (
                f"This {finding.risk_type} appears in a likely real education record and should not remain in raw form."
            )
        else:
            explanation = explanation or (
                f"The span appears to be {finding.risk_type}; without a clear retention justification it remains in privacy governance."
            )

        records.append(
            _apply_conservative_privacy_floor(
                PrivacyFragmentAdjudicationRecord(
                    run_id=unit.run_id,
                    doc_id=unit.doc_id,
                    finding_id=finding.finding_id,
                    risk_type=finding.risk_type,
                    fragment_truth=fragment_truth,
                    governance_action=action,
                    can_keep=can_keep,
                    requires_manual_review=manual_review,
                    training_impact=privacy_context.get("training_impact") or "Raw privacy data should not directly enter training samples.",
                    annotation_impact=privacy_context.get("annotation_impact") or "Masked or generalized values preserve annotation flow better than raw exposure.",
                    explanation=explanation,
                    confidence=max(0.45, finding.confidence),
                    provider_name="heuristic_privacy_fragment_adjudicator",
                    provider_version="builtin-2026.05",
                    is_degraded=False,
                    metadata={"document_type": document_context.document_type if document_context else ""},
                ),
                finding,
                document_context,
            )
        )
    return records


def _degraded_review_record(
    unit: IngestUnit,
    finding,
    document_context: DocumentContextRecord | None,
    reason: str,
) -> PrivacyFragmentAdjudicationRecord:
    privacy_context = dict(finding.attributes.get("privacy_context", {}) or {})
    return PrivacyFragmentAdjudicationRecord(
        run_id=unit.run_id,
        doc_id=unit.doc_id,
        finding_id=finding.finding_id,
        risk_type=finding.risk_type,
        fragment_truth="uncertain",
        governance_action="manual_review",
        can_keep=False,
        requires_manual_review=True,
        training_impact=privacy_context.get("training_impact") or "Qwen3.5 contextual adjudication did not complete, so this span cannot be cleared for training automatically.",
        annotation_impact=privacy_context.get("annotation_impact") or "The span should be reviewed before any downstream annotation flow uses it.",
        explanation=(
            f"Qwen3.5 contextual adjudication did not complete for this {finding.risk_type} span. "
            "The system kept the recalled privacy evidence and routed it to manual review instead of making a direct compliance judgement."
        ),
        confidence=0.0,
        provider_name="local_privacy_fragment_adjudicator",
        provider_version="degraded",
        is_degraded=True,
        metadata={
            "document_type": document_context.document_type if document_context else "",
            "degrade_reason": reason,
        },
    )


def _payload(
    unit: IngestUnit,
    finding,
    document_context: DocumentContextRecord | None,
    provider_max_chars: int,
) -> dict[str, Any]:
    span = finding.span
    text = unit.text[:provider_max_chars]
    if span is not None:
        text = snippet_window(unit.text, span.start, span.end, size=240)
    return {
        "run_id": unit.run_id,
        "doc_id": unit.doc_id,
        "language": unit.language,
        "text": text,
        "document_context": document_context.model_dump(mode="json") if document_context else {},
        "findings": [compact_privacy_finding_payload(finding)],
    }


def _normalize_records(
    unit: IngestUnit,
    result: PrivacyDetectionResult,
    payload: dict[str, Any],
    provider_name: str,
    provider_version: str,
    document_context: DocumentContextRecord | None = None,
) -> list[PrivacyFragmentAdjudicationRecord]:
    raw_items = payload.get("adjudications") or payload.get("findings") or payload.get("results") or []
    if isinstance(raw_items, dict):
        raw_items = [raw_items]
    if not isinstance(raw_items, list):
        raw_items = []

    by_finding = {finding.finding_id: finding for finding in result.findings}
    normalized: list[PrivacyFragmentAdjudicationRecord] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        finding_id = str(item.get("finding_id") or "")
        finding = by_finding.get(finding_id)
        if finding is None:
            continue
        normalized.append(
            _apply_conservative_privacy_floor(
                PrivacyFragmentAdjudicationRecord(
                    run_id=unit.run_id,
                    doc_id=unit.doc_id,
                    finding_id=finding_id,
                    risk_type=finding.risk_type,
                    fragment_truth=str(item.get("fragment_truth") or "uncertain"),
                    governance_action=str(item.get("governance_action") or "manual_review"),
                    can_keep=bool(item.get("can_keep", False)),
                    requires_manual_review=bool(item.get("requires_manual_review", True)),
                    training_impact=str(item.get("training_impact") or ""),
                    annotation_impact=str(item.get("annotation_impact") or ""),
                    explanation=str(item.get("explanation") or finding.explanation),
                    confidence=_safe_float(item.get("confidence"), finding.confidence),
                    provider_name=provider_name,
                    provider_version=provider_version,
                    is_degraded=False,
                    metadata={"raw_payload": item},
                ),
                finding,
                document_context,
            )
        )
    return normalized


def compact_privacy_enabled(settings: Settings) -> bool:
    return (
        settings.local_compact_adjudication
        and settings.local_privacy_fragment_prompt_path == Settings.model_fields["local_privacy_fragment_prompt_path"].default
    )


def _has_fixed_action(unit: IngestUnit, finding: DetectionFinding) -> bool:
    span = finding.span
    return finding.risk_type == "combined_identity" or (
        finding.risk_type in STRONG_PRIVACY_TYPES
        and finding.risk_type not in {"minor_info", "address", "medical_record", "health_record"}
        and not finding.needs_adjudication
        and span is not None and 0 <= span.start < span.end <= len(unit.text)
        and span.text == unit.text[span.start:span.end]
    )


_FIELD_LABEL = re.compile(
    r"(?:联系电话|手机(?:号码?)?|电话|联系方式|身份证(?:号码?)?|(?:系统|账户|账号)?(?:登录)?密码|口令"
    r"|phone|tel(?:ephone)?|mobile|id(?:[ _-]?card)?|password|passwd|pwd|api[ _-]?key|access[ _-]?token)"
    r"""["']?\s*(?:为|是|[:：=])?""", re.IGNORECASE,
)


def is_single_privacy_field(unit: IngestUnit, result: PrivacyDetectionResult) -> bool:
    """Only a lone, unambiguous field can bypass model-based scene classification."""
    if result.is_degraded or len(result.findings) != 1 or len(unit.text) > 120:
        return False
    if unit.metadata or unit.candidate_profiles or unit.source_type:
        # Package-level information may identify a child, a public reference
        # or an example even when the field itself has no context.
        return False
    finding = result.findings[0]
    if finding.risk_type not in {"phone", "phone_number", "id_card", "secret", "password", "credential"}:
        return False
    if not _has_fixed_action(unit, finding):
        return False
    span = finding.span
    if span is None:
        return False
    prefix = unit.text[:span.start].strip(" \t\n\r{\"'“")
    suffix = unit.text[span.end:].strip(" \t\n\r}\"'”。.")
    return not suffix and (not prefix or _FIELD_LABEL.fullmatch(prefix) is not None)


def _fixed_privacy_decision(
    unit: IngestUnit,
    finding: DetectionFinding,
    context: DocumentContextRecord | None,
) -> PrivacyFragmentAdjudicationRecord | None:
    """Use only actions already enforced unconditionally by the privacy floor."""
    if not _has_fixed_action(unit, finding):
        return None
    action = _conservative_privacy_action(finding.risk_type)
    record = PrivacyFragmentAdjudicationRecord(
        run_id=unit.run_id, doc_id=unit.doc_id, finding_id=finding.finding_id,
        risk_type=finding.risk_type,
        governance_action=action,
        fragment_truth="real_pii" if action != "manual_review" else "uncertain",
        can_keep=False,
        requires_manual_review=action == "manual_review",
        confidence=finding.confidence,
        explanation=f"{finding.risk_type} requires {action} under the conservative privacy policy.",
        provider_name="privacy_policy_floor",
        provider_version="builtin-2026.05",
    )
    return _apply_conservative_privacy_floor(record, finding, context)


class _PrivacyReview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    requires_manual_review: bool
    confidence: float = Field(ge=0, le=1)
    explanation: str = Field(min_length=1)


def _review_fixed_action(
    client: OpenAICompatibleComplianceClient,
    unit: IngestUnit,
    finding: DetectionFinding,
    context: DocumentContextRecord | None,
) -> dict[str, Any] | None:
    """For protected records, ask the model only what the policy leaves open."""
    span = finding.span
    if (
        not context or context.is_degraded or context.document_type not in STRICT_EDUCATION_DOCUMENT_TYPES
        or not _requires_privacy_floor(finding, context)
        or not span or not 0 <= span.start < span.end <= len(unit.text)
        or unit.text[span.start:span.end] != span.text
    ):
        return None

    action = _conservative_privacy_action(finding.risk_type)
    prompt = Path(__file__).resolve().parents[1] / "prompts" / "privacy_review_local_v1.md"
    response = client.complete_json(
        task_name="privacy_fragment_adjudication",
        system_prompt=load_prompt(str(prompt)),
        payload={
            "language": unit.language,
            "document_context": compact_document_context(context),
            "text": snippet_window(unit.text, span.start, span.end),
            "findings": [{
                "finding_id": finding.finding_id,
                "risk_type": finding.risk_type,
                "text": span.text,
                "policy_action": action,
            }],
        },
    )
    try:
        review = _PrivacyReview.model_validate(response.get("review"))
    except ValidationError:
        return None
    if review.confidence < 0.8:
        return None
    return {
        "finding_id": finding.finding_id,
        "governance_action": action,
        "fragment_truth": "real_pii",
        "can_keep": False,
        **review.model_dump(),
    }


def _privacy_batches(
    unit: IngestUnit,
    findings: list[DetectionFinding],
    size: int,
    max_chars: int,
) -> Iterator[list[DetectionFinding]]:
    """Keep input order. Ambiguous evidence always gets a separate model call."""
    if size == 1:
        for finding in findings:
            yield [finding]
        return

    counts = Counter(f.finding_id for f in findings)
    batch = []
    chars = 0
    for finding in findings:
        span = finding.span
        eligible = (
            finding.risk_type in STRONG_PRIVACY_TYPES
            # A minor's age may need human review even with a deterministic masking policy.
            and finding.risk_type != "minor_info"
            and not finding.needs_adjudication
            and finding.doc_id == unit.doc_id
            and bool(finding.finding_id.strip())
            and counts[finding.finding_id] == 1
            and span is not None and 0 <= span.start < span.end <= len(unit.text)
        )
        length = len(snippet_window(unit.text, span.start, span.end)) if eligible else 0
        if batch and (not eligible or len(batch) == size or chars + length > max_chars):
            yield batch
            batch = []
            chars = 0
        if eligible:
            batch.append(finding)
            chars += length
        else:
            yield [finding]
    if batch:
        yield batch


def run(
    ingest_units: list[IngestUnit],
    privacy_results: list[PrivacyDetectionResult],
    document_contexts: list[DocumentContextRecord],
    settings: Settings | None = None,
) -> list[PrivacyFragmentAdjudicationRecord]:
    settings = settings or get_settings()
    provider = resolve_provider_config(settings)
    privacy_by_doc = {result.doc_id: result for result in privacy_results}
    context_by_doc = {item.doc_id: item for item in document_contexts}

    if provider.mode != "local_model":
        records: list[PrivacyFragmentAdjudicationRecord] = []
        for unit in ingest_units:
            result = privacy_by_doc.get(unit.doc_id)
            if result is None:
                continue
            records.extend(_heuristic_adjudication(unit, result, context_by_doc.get(unit.doc_id)))
        return records

    client = OpenAICompatibleComplianceClient(settings)
    system_prompt = load_prompt(str(settings.local_privacy_fragment_prompt_path))
    compact = compact_privacy_enabled(settings)

    def _process_finding(
        unit: IngestUnit,
        finding: DetectionFinding,
        row: dict[str, Any] | None,
    ) -> list[PrivacyFragmentAdjudicationRecord]:
        result = privacy_by_doc.get(unit.doc_id)
        document_context = context_by_doc.get(unit.doc_id)
        try:
            if row is None and compact and not result.is_degraded:
                row = _review_fixed_action(client, unit, finding, document_context)
            if row is None:
                payload = client.complete_json(
                    task_name="privacy_fragment_adjudication",
                    system_prompt=system_prompt,
                    payload=_payload(unit, finding, document_context, provider.max_chars),
                )
            else:
                payload = {"adjudications": [row]}
            records = _normalize_records(
                unit,
                result.model_copy(update={"findings": [finding]}),
                payload,
                provider_name="local_privacy_fragment_adjudicator",
                provider_version=provider.model,
                document_context=document_context,
            )
            if not records and compact and row is None:
                # A model may mistranscribe a long generated ID. Retry just
                # this span with a request-local alias, never by list position.
                request = _payload(unit, finding, document_context, provider.max_chars)
                request["findings"][0]["finding_id"] = "f1"
                retry = client.complete_json(
                    task_name="privacy_fragment_adjudication", system_prompt=system_prompt, payload=request,
                )
                rows = retry.get("adjudications")
                if (
                    isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], dict)
                    and rows[0].get("finding_id") == "f1"
                    and rows[0].get("governance_action") in {"redact", "generalize", "manual_review", "exclude_from_training"}
                    and rows[0].get("can_keep") is False
                ):
                    records = _normalize_records(
                        unit, result.model_copy(update={"findings": [finding]}),
                        {"adjudications": [{**rows[0], "finding_id": finding.finding_id}]},
                        provider_name="local_privacy_fragment_adjudicator",
                        provider_version=provider.model, document_context=document_context,
                    )
            if len(records) != 1:
                records = [_degraded_review_record(unit, finding, document_context, "empty_local_adjudication")]
            return records
        except Exception as exc:
            logger.warning("Local privacy fragment adjudication failed for %s/%s: %s", unit.doc_id, finding.finding_id, exc)
            return [_degraded_review_record(unit, finding, document_context, str(exc))]

    batch_size = privacy_batch_size(settings)
    batch_disabled = Event()

    def _process_batch(task: tuple[IngestUnit, list[DetectionFinding]]) -> list[PrivacyFragmentAdjudicationRecord]:
        unit, findings = task
        if compact and not privacy_by_doc[unit.doc_id].is_degraded:
            record = _fixed_privacy_decision(unit, findings[0], context_by_doc.get(unit.doc_id))
            if record is not None:
                return [record]
        rows = {}
        if len(findings) > 1 and not batch_disabled.is_set():
            rows = complete_privacy_batch(client, unit, findings, context_by_doc.get(unit.doc_id))
            if not rows:
                # Stop scheduling new batch requests if the gateway rejects the format.
                batch_disabled.set()
        records = []
        for finding in findings:
            records.extend(_process_finding(unit, finding, rows.get(finding.finding_id)))
        return records

    tasks = []
    for unit in ingest_units:
        result = privacy_by_doc.get(unit.doc_id)
        if result:
            size = 1 if compact and not result.is_degraded else batch_size
            batches = _privacy_batches(unit, result.findings, size, provider.max_chars)
            tasks.extend((unit, batch) for batch in batches)
    return map_concurrently(_process_batch, tasks, step_name="privacy-frag", max_workers=settings.llm_max_concurrency)
