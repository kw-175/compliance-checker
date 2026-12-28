from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from text.config.settings import Settings


logger = logging.getLogger(__name__)


@lru_cache(maxsize=8)
def load_label_catalog(path: str) -> dict[str, dict[str, Any]]:
    catalog_path = Path(path)
    if not catalog_path.exists():
        logger.warning("Content safety label catalog not found: %s", catalog_path)
        return {}
    data = yaml.safe_load(catalog_path.read_text(encoding="utf-8")) or {}
    raw_labels = data.get("labels", data)
    if not isinstance(raw_labels, dict):
        logger.warning("Content safety label catalog has invalid shape: %s", catalog_path)
        return {}
    labels: dict[str, dict[str, Any]] = {}
    for label_id, spec in raw_labels.items():
        if isinstance(spec, dict):
            labels[str(label_id)] = spec
    return labels


class ContentSafetySubOperator(BaseModel):
    sub_operator_id: str
    display_name: str
    target_labels: list[str] = Field(default_factory=list)
    description: str = ""
    prompt_profile: str = "default"
    policy_version: str = ""
    decision_source: str = "gpt52_content_safety"
    enabled: bool = True
    aliases: list[str] = Field(default_factory=list)


@lru_cache(maxsize=8)
def load_content_safety_sub_operators(operator_dir: str) -> dict[str, ContentSafetySubOperator]:
    directory = Path(operator_dir)
    operators: dict[str, ContentSafetySubOperator] = {}
    if not directory.exists():
        return operators
    for path in sorted(directory.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            continue
        operator = ContentSafetySubOperator.model_validate(data)
        operators[operator.sub_operator_id] = operator
    return operators


def resolve_selected_sub_operators(
    settings: Settings,
    *,
    label_catalog: dict[str, dict],
) -> list[ContentSafetySubOperator]:
    registry = load_content_safety_sub_operators(str(settings.content_safety_operator_dir))
    enabled = {key: value for key, value in registry.items() if value.enabled}
    if not enabled:
        return []

    requested_ids = [item.strip() for item in settings.content_safety_operator_ids if str(item).strip()]
    if requested_ids:
        selected = [enabled[item] for item in requested_ids if item in enabled]
        if selected:
            return selected

    if settings.content_safety_target_labels:
        selected: list[ContentSafetySubOperator] = []
        for operator in enabled.values():
            operator_aliases = {alias.lower() for alias in operator.aliases}
            operator_aliases.update(label.lower() for label in operator.target_labels)
            for label in settings.content_safety_target_labels:
                normalized = str(label).strip().lower()
                if normalized in operator_aliases:
                    selected.append(operator)
                    break
                spec = label_catalog.get(label, {})
                if str(spec.get("risk_type", "")).lower() in operator_aliases:
                    selected.append(operator)
                    break
        if selected:
            unique: dict[str, ContentSafetySubOperator] = {}
            for operator in selected:
                unique[operator.sub_operator_id] = operator
            return list(unique.values())

    return list(enabled.values())


def local_content_labels(settings: Settings) -> tuple[str, ...]:
    """Resolve selected operators and label aliases before rule and model recall."""
    ids = {value.strip().upper() for value in settings.content_safety_operator_ids if value.strip()}
    targets = {value.strip().lower() for value in settings.content_safety_target_labels if value.strip()}
    if not ids and not targets:
        return ()
    registry = load_content_safety_sub_operators(str(settings.content_safety_operator_dir))
    enabled = {key: op for key, op in registry.items() if op.enabled}
    if ids - enabled.keys():
        raise ValueError("Unknown or disabled content safety operator")
    allowed = {label for key in ids for label in enabled[key].target_labels}
    if not targets:
        if ids == enabled.keys() and len(enabled) == len(registry):
            return ()
        return tuple(sorted(allowed))

    catalog = load_label_catalog(str(settings.content_safety_labels_path))
    aliases = {alias.lower(): key for key, spec in catalog.items() for alias in spec.get("aliases", [])}
    # An operator alias can refer to multiple labels. A more specific target
    # may narrow the selection, but cannot enable another operator.
    labels = set()
    for target in targets:
        matches = {
            label for op in enabled.values() for label in op.target_labels
            if target in op.aliases or target == label
        }
        if not matches:
            tag = aliases.get(target, target)
            if tag in catalog:
                matches.add(tag)
        if not matches or any(not in_content_scope(tag, tuple(allowed)) for tag in matches):
            raise ValueError("Unknown or out-of-scope content safety label: " + target)
        labels.update(matches)
    return tuple(sorted(labels))


def in_content_scope(tag: str, labels: tuple[str, ...]) -> bool:
    return not labels or any(tag == label or tag.startswith(label + ".") for label in labels)
