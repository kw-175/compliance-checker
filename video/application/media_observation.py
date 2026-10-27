"""Observation-only counters for FFmpeg-backed video media operations."""

from __future__ import annotations

from threading import Lock
from typing import Any


class MediaObservation:
    """Thread-safe, privacy-safe counters for the media operation boundary."""

    _OPERATIONS = ("probe", "frame_decode", "native_audio_extract")

    def __init__(self) -> None:
        self._lock = Lock()
        self._source_kind = ""
        self._operations = {
            operation: {
                "attempts": 0,
                "successes": 0,
                "failures": 0,
                "status": "unknown",
                "skip_reason": "",
                "failure_reason": "",
                "source_kind": "",
            }
            for operation in self._OPERATIONS
        }

    def set_source_kind(self, source_kind: str) -> None:
        with self._lock:
            self._source_kind = str(source_kind or "")
            for item in self._operations.values():
                item["source_kind"] = self._source_kind

    def mark_not_applicable(self, operation: str, reason: str) -> None:
        with self._lock:
            item = self._operations.get(operation)
            if item is None:
                return
            item["status"] = "not_applicable"
            item["skip_reason"] = str(reason or "not_applicable")
            item["source_kind"] = self._source_kind

    def mark_skipped(self, operation: str, reason: str) -> None:
        with self._lock:
            item = self._operations.get(operation)
            if item is None:
                return
            item["status"] = "skipped"
            item["skip_reason"] = str(reason or "skipped")
            item["source_kind"] = self._source_kind

    def record_attempt(self, operation: str) -> None:
        with self._lock:
            item = self._operations.get(operation)
            if item is None:
                return
            item["attempts"] += 1
            item["status"] = "in_progress"
            item["skip_reason"] = ""
            item["failure_reason"] = ""
            item["source_kind"] = self._source_kind

    def record_success(self, operation: str) -> None:
        with self._lock:
            item = self._operations.get(operation)
            if item is None:
                return
            item["successes"] += 1
            item["status"] = "observed" if item["failures"] == 0 else "partial"
            item["source_kind"] = self._source_kind

    def record_failure(self, operation: str, reason: str = "operation_failed") -> None:
        with self._lock:
            item = self._operations.get(operation)
            if item is None:
                return
            item["failures"] += 1
            item["status"] = "failed" if item["successes"] == 0 else "partial"
            item["failure_reason"] = str(reason or "operation_failed")
            item["source_kind"] = self._source_kind

    def snapshot(self) -> dict[str, Any]:
        """Return stable JSON data without paths, commands, or request payloads."""
        with self._lock:
            operations = {
                operation: dict(self._operations[operation])
                for operation in self._OPERATIONS
            }
            return {
                "schema": "video.media_observation",
                "version": "1.0",
                "instrumented": True,
                "status": "observed",
                "source_kind": self._source_kind,
                "operations": operations,
            }
