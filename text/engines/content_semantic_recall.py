"""Optional, CPU-only recall of Chinese abuse missed by the primary detectors."""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from threading import Lock

from text.content_safety_registry import in_content_scope

_HAN = re.compile(r"[\u3400-\u9fff]")
_INFERENCE = Lock()


@lru_cache(maxsize=1)
def _load_model(directory: Path):
    from transformers import BertForSequenceClassification, BertTokenizer

    tokenizer = BertTokenizer.from_pretrained(directory, local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(
        directory, use_safetensors=True, local_files_only=True,
    ).eval()
    return tokenizer, model


def offensive_candidates(texts: list[str], selected: tuple[str, ...]) -> dict[str, float]:
    """A positive score may add a candidate, never assign a policy or authorize release."""
    # Weights are selected only by the deployment, not by per-request overrides.
    path = os.environ.get("COMPLIANCE_COLD_MODEL_DIR")
    if not path or not any(
        in_content_scope(tag, selected) for tag in ("content.hate.group_attack", "content.harassment.shaming")
    ):
        return {}
    pending = list(dict.fromkeys(text for text in texts if _HAN.search(text)))
    if not pending:
        return {}

    import torch

    result = {}
    with _INFERENCE, torch.inference_mode():
        tokenizer, model = _load_model(Path(path))
        for start in range(0, len(pending), 16):
            batch = pending[start:start + 16]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            # thu-coai/roberta-base-cold uses 1 = offensive and 0 = neutral.
            logits = model(**inputs).logits
            if logits.shape != (len(batch), 2) or not torch.isfinite(logits).all():
                raise ValueError("Invalid COLD classifier output")
            scores = logits.softmax(dim=-1)[:, 1].tolist()
            result.update((text, score) for text, score in zip(batch, scores) if score >= 0.5)
    return result
