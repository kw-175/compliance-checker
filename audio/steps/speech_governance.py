"""Apply speech-only evidence and ASR uncertainty before audio decisions and delivery."""

from __future__ import annotations

from collections import defaultdict


def add_speech_evidence(governance: dict, findings: list[dict]) -> None:
    """Enrich the in-memory copy. The upstream text service keeps its own verdict."""
    plans = {plan["doc_id"]: plan for plan in governance["redaction_plan"]}
    extra = defaultdict(list)
    for finding in findings:
        doc_id = finding["doc_id"]
        finding_id = finding["finding_id"]
        span = {key: finding[key] for key in ("start", "end", "text", "context_before", "context_after")}
        extra[doc_id].append({**finding, "span": span})
        governance["evidence"].append({
            "doc_id": doc_id,
            "event_id": finding_id,
            "finding_refs": [finding_id],
            "category": "privacy",
            "primary_span": span,
            "risk_type": finding["risk_type"],
            "policy_tag": finding["policy_tag"],
            "severity": finding["severity"],
            "confidence_summary": finding["confidence"],
            "explanation": finding["explanation"],
            "source_tool": finding["source_tool"],
        })
        if doc_id not in plans:
            plans[doc_id] = {"doc_id": doc_id, "redaction_targets": []}
            governance["redaction_plan"].append(plans[doc_id])
        plan = plans[doc_id]
        targets = plan["redaction_targets"]
        plan["input_finding_count"] = plan.get("input_finding_count", len(targets)) + 1
        targets.append({
            "finding_id": finding_id,
            "event_id": finding_id,
            "pii_type": finding["risk_type"],
            "start": finding["start"],
            "end": finding["end"],
            "original_text": finding["text"],
            "replacement": finding["replacement"],
            "source_tool": finding["source_tool"],
        })
        plan["selected_span_count"] = len(targets)
    privacy = {record["doc_id"]: record for record in governance["privacy"]}
    for doc_id, items in extra.items():
        if doc_id not in privacy:
            privacy[doc_id] = {"doc_id": doc_id, "findings": [], "provider_name": "audio_speech_privacy_fallback"}
            governance["privacy"].append(privacy[doc_id])
        record = privacy[doc_id]
        record["findings"].extend(items)
        record["pii_count"] = len(record["findings"])
        record["needs_adjudication"] = True


def apply_audio_policy(documents: list[dict], governance: dict) -> None:
    governance["text_policy"] = governance["policy"]
    by_doc = {record["doc_id"]: record for record in governance["text_policy"]}
    targets_by_doc = {
        plan["doc_id"]: plan["redaction_targets"] for plan in governance["redaction_plan"]
        if plan.get("redaction_targets")
    }
    decisions = []
    for doc in documents:
        doc_id = doc["source_id"]
        original = by_doc.get(doc_id, {})
        decision = {**original, "doc_id": doc_id}
        targets = targets_by_doc.get(doc_id, [])
        speech_ids = [
            item["finding_id"] for item in targets
            if item.get("source_tool") == "audio_speech_privacy_fallback"
        ]
        reasons = []
        if speech_ids:
            reasons.append("speech_privacy_review")
            decision["redaction_targets"] = targets
            decision["evidence_event_ids"] = [*original.get("evidence_event_ids", []), *speech_ids]
        if (original.get("disposition_level") not in {"P0", "P1", "P2", "P3", "P4", "P5"}
                or original.get("unified_decision") not in {"allow", "quarantine", "review", "reject"}):
            reasons.append("missing_text_policy")
            decision["trust_level"] = "degraded"
        quality = doc["asr_quality"]
        if quality["is_degraded"]:
            decision["trust_level"] = "degraded"
        if quality["requires_review"]:
            reasons.append("asr_quality_review")
        if reasons:
            if original.get("disposition_level") in {"P4", "P5"} or original.get("unified_decision") == "reject":
                decision["disposition_level"] = "P5" if original.get("disposition_level") == "P5" else "P4"
                decision["unified_decision"] = "reject"
            else:
                decision.update(disposition_level="P3", unified_decision="review", review_priority="high")
            actions = ["manual_review"]
            if speech_ids:
                actions.append("redact")
            decision["required_actions"] = list(dict.fromkeys([*original.get("required_actions", []), *actions]))
            decision["reason_codes"] = list(dict.fromkeys([*original.get("reason_codes", []), *reasons]))
            decision["explanation"] = "Audio review required for " + ", ".join(reasons)
            decision["summary"] = decision["explanation"]
        decisions.append(decision)
    governance["policy"] = decisions
