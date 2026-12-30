"""Short-lived, worker-local reuse of successful inference on identical images."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import os
from threading import Lock
import time
from typing import Any, Callable, TypeVar


T = TypeVar("T")
_LIMIT = max(0, int(os.getenv("PICTURE_IMAGE_CACHE_ENTRIES", "32")))
_REVISION = os.getenv("PICTURE_IMAGE_CACHE_REVISION", "1")
_entries: OrderedDict[tuple, tuple[float, Any]] = OrderedDict()
_lock = Lock()


def infer(
    source: tuple[str, str] | None, provider: object, options: tuple,
    compute: Callable[[], T], reusable: Callable[[T], bool],
) -> tuple[T, bool]:
    """The provider instance pins its configuration. Never reuse job paths or policy."""
    if not source or not _LIMIT:
        return compute(), False
    key = (_REVISION, source, provider, options)
    with _lock:
        entry = _entries.get(key)
        if entry is not None and time.monotonic() - entry[0] < 300:
            _entries.move_to_end(key)
        else:
            entry = None
    if entry is not None:
        return deepcopy(entry[1]), True

    result = compute()
    if reusable(result):
        snapshot = deepcopy(result)
        with _lock:
            _entries[key] = (time.monotonic(), snapshot)
            _entries.move_to_end(key)
            while len(_entries) > _LIMIT:
                _entries.popitem(last=False)
    return result, False
