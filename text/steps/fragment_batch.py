"""Batched evidence for strong privacy identifiers with a fixed policy floor."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from text.api_clients import OpenAICompatibleComplianceClient
from text.config.settings import Settings
from text.models.schemas import DetectionFinding, DocumentContextRecord, IngestUnit
from text.prompt_loader import load_prompt
from text.steps.adjudication_payloads import compact_privacy_finding_payload, snippet_window

logger = logging.getLogger(__name__)
_BATCH_PROMPT = Path(__file__).resolve().parents[1] / "prompts" / "privacy_fragment_batch_local_v1.md"


class _PrivacyRow(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    finding_id: str
    fragment_truth: Literal["real_pii"] = Field(alias="truth")
    governance_action: Literal["redact", "generalize"] = Field(alias="action")
    can_keep: bool = Field(alias="keep")
    requires_manual_review: bool = Field(alias="review")
    confidence: float = Field(ge=0, le=1)
    training_impact: str = Field(alias="training", min_length=1)
    annotation_impact: str = Field(alias="annotation", min_length=1)
    explanation: str = Field(alias="reason", min_length=1)


def privacy_batch_size(settings: Settings) -> int:
    # A custom single-finding prompt may contain its own rules or response schema.
    default_prompt = Settings.model_fields["local_privacy_fragment_prompt_path"].default
    if settings.local_privacy_fragment_prompt_path != default_prompt:
        return 1
    # Reserve room for the JSON envelope and up to 192 output tokens per finding.
    available = (settings.local_compliance_max_tokens - 64) // 192
    return max(1, min(settings.local_privacy_fragment_batch_size, available))


def _validated_rows(response: dict[str, Any], expected: set[str]) -> dict[str, dict[str, Any]]:
    rows = response.get("adjudications")
    if not isinstance(rows, list):
        return {}
    accepted = {}
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        key = row.get("finding_id")
        if not isinstance(key, str) or key not in expected:
            continue
        if key in seen:
            accepted.pop(key, None)
            continue
        seen.add(key)
        try:
            data = _PrivacyRow.model_validate(row)
        except ValidationError:
            continue
        if not data.can_keep:
            accepted[key] = data.model_dump()
    return accepted


def complete_privacy_batch(
    client: OpenAICompatibleComplianceClient,
    unit: IngestUnit,
    findings: list[DetectionFinding],
    context: DocumentContextRecord | None,
) -> dict[str, dict[str, Any]]:
    """Return only unambiguous results. The caller retries missing IDs in isolation."""
    items = []
    for finding in findings:
        span = finding.span
        if span is None:
            return {}
        window = snippet_window(unit.text, span.start, span.end)
        items.append({**compact_privacy_finding_payload(finding), "text": window})
    try:
        response = client.complete_json(
            task_name="privacy_fragment_adjudication",
            system_prompt=load_prompt(str(_BATCH_PROMPT)),
            payload={
                "run_id": unit.run_id,
                "doc_id": unit.doc_id,
                "language": unit.language,
                "document_context": context.model_dump(mode="json") if context else {},
                "findings": items,
            },
        )
        return _validated_rows(response, {finding.finding_id for finding in findings})
    except Exception as exc:
        logger.warning("Privacy batch failed (%s), retrying separately", type(exc).__name__)
        return {}
