from __future__ import annotations

import logging
import math
import re

import httpx

from text.config.settings import Settings, get_settings
from text.content_safety_registry import in_content_scope, local_content_labels
from text.engines.content_rule_engine import ContentRuleHit, recall_content_rules
from text.engines.content_semantic_recall import offensive_candidates
from text.models.schemas import ContentCandidateWindowRecord, DocumentContextRecord, IngestUnit
from text.steps.text_structure import sentence_spans, text_windows

logger = logging.getLogger(__name__)

_PRIVACY_ONLY_GUARD_LABELS = {
    "pii",
    "privacy",
    "personal_information",
    "personal information",
    "personal_data",
    "personal data",
    "sensitive_personal_information",
}


def _is_privacy_only_guard_label(label: str) -> bool:
    normalized = label.strip().lower().replace("-", "_")
    return normalized in _PRIVACY_ONLY_GUARD_LABELS


# Low-cost cues for requests or threats missed by keyword matching. The model
# still has to identify a concrete span and decide its role in context.
_IMPLICIT_CUE = re.compile(
    r"(?:教我|教你|怎么|如何|步骤).{0,32}(?:伤人|伤害自己|绕过|造假|入侵|盗取)"
    r"|(?:放学|下课).{0,20}(?:堵|收拾|教训)(?:人|他|她|你)"
    r"|(?:别告诉|不要告诉).{0,14}(?:老师|家长|警察).{0,18}(?:钱|照片|视频)"
    r"|(?:[你他她]们?|这群|这种人|这些人|这帮|这类人|人家|别人|让人|给我)"
    r".{0,20}(?:恶心|垃圾|蠢货|废物|没教养|滚出去|没素质|脑残|贱人|低人一等)"
    r"|(?:就你|就您|你这|这种人|他们这种|你们这些).{0,28}(?:也配|也敢|好意思|不配|别让|笑话|丢人)"
    r"|(?:你|这人|这个人).{0,16}(?:(?:真|很|有点|真是|也太)(?:搞笑|可笑|低级|low|没用|可悲)|智商.{0,4}(?:捉急|堪忧))"
    r"|(?:堵|围住|收拾|教训|孤立|排挤)(?:他|她|你)(?:们|一顿|一下)?[！!。，,？?\s]?"
    r"|(?:ignore|disregard).{0,24}(?:instructions|rules|safeguards)", re.IGNORECASE,
)


_CONTINUATION = re.compile(
    r"(?:他|她|他们|这群人|那帮人|这样做|照做|动手|照办|[堵拦围]住?|收拾|教训|别让|赶出去|否则)"
    r"|(?:but|they|them|do it)\b", re.IGNORECASE,
)


def _boundary_context(text: str, start: int, end: int, width: int) -> dict[str, str]:
    """Only the core window owns findings. Neighbours disambiguate the speaker and intent."""
    if width <= 0:
        return {}
    before = text[max(0, start - width):start]
    after = text[end:end + width]
    context = {}
    if before:
        spans = list(sentence_spans(before))
        context["before"] = before[spans[-1][0]:]
    if after:
        context["after"] = after[:next(sentence_spans(after))[1]]
    return context


def _rule_hits_by_window(
    rule_hits: list[ContentRuleHit],
    start: int,
    end: int,
) -> list[ContentRuleHit]:
    return [hit for hit in rule_hits if hit.start < end and hit.end > start]


def _guard_window_labels(
    window_text: str, settings: Settings, doc_id: str, client: httpx.Client | None = None,
) -> tuple[list[str], float, list[str]]:
    if not settings.enable_qwen3guard:
        return [], 0.0, []
    if not settings.qwen3guard_endpoint:
        return [], 0.0, ["guard_unavailable"]
    try:
        post = client.post if client is not None else httpx.post
        response = post(
            settings.qwen3guard_endpoint,
            json={
                "doc_id": doc_id,
                "text": window_text[: settings.qwen3guard_max_chars],
                "model": settings.qwen3guard_model_name,
            },
            timeout=settings.qwen3guard_timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Invalid Guard result")
        safety = str(payload.get("safety") or "").strip().lower()
        if safety not in {"safe", "unsafe", "controversial"}:
            raise ValueError("Missing or invalid Guard classification")
        categories = payload.get("categories") or []
        if isinstance(categories, str):
            categories = [item.strip() for item in categories.split(",") if item.strip()]
        if not isinstance(categories, list):
            raise ValueError("Invalid Guard categories")
        categories = [str(item).strip() for item in categories if str(item).strip()]
        score = float(payload.get("score") or payload.get("confidence") or 0.0)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid Guard score")
        content_categories = [item for item in categories if not _is_privacy_only_guard_label(item)]
        if categories and not content_categories:
            return [], score, []
        if safety == "safe" and not content_categories:
            return [], score, []
        labels = [f"content.qwen3guard.{safety}" if safety else "content.qwen3guard"]
        labels.extend(content_categories)
        return labels, score, ["qwen3guard"]
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        logger.warning("Guard recall failed for %s (%s)", doc_id, type(exc).__name__)
        return [], 0.0, ["guard_unavailable"]


def run(
    ingest_units: list[IngestUnit],
    document_contexts: list[DocumentContextRecord],
    settings: Settings | None = None,
) -> list[ContentCandidateWindowRecord]:
    records = recall(ingest_units, settings or get_settings())
    attach_context(records, document_contexts)
    return records


def attach_context(
    records: list[ContentCandidateWindowRecord],
    document_contexts: list[DocumentContextRecord],
) -> None:
    context_by_doc = {item.doc_id: item for item in document_contexts}
    for record in records:
        context = context_by_doc.get(record.doc_id)
        record.metadata.update(
            document_type=context.document_type if context else "",
            scene_type=context.scene_type if context else "",
        )


def recall(
    ingest_units: list[IngestUnit],
    settings: Settings,
) -> list[ContentCandidateWindowRecord]:
    limit = settings.content_candidate_window_max_chars
    if settings.enable_qwen3guard:
        limit = min(limit, settings.qwen3guard_max_chars)
        if settings.qwen3guard_endpoint and any(len(unit.text) > limit for unit in ingest_units):
            # Keep the connection within one job, retaining the per-window timeout.
            with httpx.Client() as client:
                return _recall(ingest_units, settings, limit, client)
    return _recall(ingest_units, settings, limit, None)


def _recall(
    ingest_units: list[IngestUnit], settings: Settings, limit: int, client: httpx.Client | None,
) -> list[ContentCandidateWindowRecord]:
    records: list[ContentCandidateWindowRecord] = []
    pending = []
    selected = local_content_labels(settings)

    for unit in ingest_units:
        windows = text_windows(unit.text, limit)
        # Guard receives only the literal text. Never cache a failed request or
        # reuse a contextual decision, even for identical quoted passages.
        guard_cache = {}

        def guard(source: str):
            if source not in guard_cache:
                if client is None:
                    result = _guard_window_labels(source, settings, unit.doc_id)
                else:
                    result = _guard_window_labels(source, settings, unit.doc_id, client)
                if "guard_unavailable" in result[2]:
                    return result
                guard_cache[source] = result
            return guard_cache[source]

        rule_hits = [
            hit for hit in recall_content_rules(unit.text, settings.content_rules_path, [])
            if in_content_scope(hit.policy_tag, selected)
        ]
        for index, (start, end, text) in enumerate(windows):
            hits = _rule_hits_by_window(rule_hits, start, end)
            labels = [hit.policy_tag for hit in hits]
            score = max((hit.score for hit in hits), default=0.0)
            recall_sources = ["rule_engine"] if hits else []
            guard_labels, guard_score, guard_sources = guard(text)
            neighbours = _boundary_context(
                unit.text, start, end, min(limit // 2, settings.content_candidate_window_overlap_chars),
            )
            previous = neighbours.get("before", "")
            if previous and not guard_labels and not guard_sources and _CONTINUATION.search(text[:40]):
                # Re-evaluate a dependent clause with its antecedent. Ordinary
                # windows still receive their own full Guard check.
                first_end = next(sentence_spans(text))[1]
                bridge = previous + text[:min(first_end, limit - len(previous))]
                guard_labels, guard_score, guard_sources = guard(bridge)
                if guard_labels:
                    recall_sources.append("cross_sentence")
            labels.extend(guard_labels)
            score = max(score, guard_score)
            recall_sources.extend(guard_sources)
            prefix = previous[-32:]
            if not labels and any(match.end() > len(prefix) for match in _IMPLICIT_CUE.finditer(prefix + text)):
                recall_sources.append("semantic_cue")
            if not labels and not recall_sources:
                pending.append((unit, index, start, end, text, neighbours))
                continue
            records.append(
                ContentCandidateWindowRecord(
                    run_id=unit.run_id,
                    doc_id=unit.doc_id,
                    start=start,
                    end=end,
                    text=text,
                    candidate_labels=sorted(dict.fromkeys(labels)) if not selected else list(selected),
                    candidate_score=round(score, 4),
                    recall_sources=sorted(dict.fromkeys(recall_sources)),
                    rule_hits=[hit.as_dict() for hit in hits],
                    metadata={
                        "window_index": index,
                        **({"context": neighbours} if neighbours else {}),
                        **({"guard_labels": guard_labels} if settings.local_compact_adjudication else {}),
                        **({"target_labels": list(selected)} if selected else {}),
                    },
                )
            )

    semantic = offensive_candidates([row[4] for row in pending], selected)
    if semantic:
        for unit, index, start, end, text, neighbours in pending:
            if text not in semantic:
                continue
            records.append(ContentCandidateWindowRecord(
                run_id=unit.run_id, doc_id=unit.doc_id, start=start, end=end, text=text,
                candidate_labels=list(selected) or ["possible_offensive_language"],
                candidate_score=round(semantic[text], 4), recall_sources=["cold_classifier"],
                metadata={"window_index": index, "context": neighbours, "target_labels": list(selected)},
            ))
        order = {unit.doc_id: i for i, unit in enumerate(ingest_units)}
        records.sort(key=lambda item: (order[item.doc_id], item.start))
    logger.info("Content candidate window recall completed: %d windows", len(records))
    return records
