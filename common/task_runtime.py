"""Bounded consumers for TaskStore; lifespan-owned, not request BackgroundTasks.

Namespaces have separate execution budgets: a video waiting on picture/text
never consumes those namespaces' workers. These are task limits, NOT shared
GPU/model limits. All service processes must share the same SQLite database.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable
import uuid

from common.task_store import LeaseLost, TaskRecord, TaskStore

logger = logging.getLogger(__name__)


@dataclass
class ExecutionContext:
    store: TaskStore
    record: TaskRecord
    owner: str
    data: dict[str, Any]

    def publish(self, data: dict[str, Any]) -> None:
        self.store.update(self.record.task_id, self.owner, data)
        self.data = data


class ExecutionFailed(RuntimeError):
    def __init__(self, message: str, code: str = "TASK_EXECUTION_FAILED"):
        super().__init__(message)
        self.code = code


class TaskRuntime:
    def __init__(self, store: TaskStore, handler: Callable[[ExecutionContext], dict[str, Any]], *,
                 poll_seconds: float = .25, retention_seconds: float = 0):
        if poll_seconds <= 0 or retention_seconds < 0:
            raise ValueError("Invalid poll/retention settings")
        self.store, self.handler = store, handler
        self.poll_seconds = poll_seconds
        self.retention_seconds = retention_seconds
        self.owner = uuid.uuid4().hex
        self._stop = threading.Event()
        self._workers: list[threading.Thread] = []
        self._heartbeat_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._active: set[str] = set()
        self._active_lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if any(t.is_alive() for t in self._workers):
                if self._stop.is_set():
                    raise RuntimeError("Previous consumers are still draining")
                return
            if self._heartbeat_thread and self._heartbeat_thread.is_alive():
                raise RuntimeError("Previous heartbeat is still draining")
            self._stop.clear()
            self._workers = [threading.Thread(target=self._consume, daemon=True,
                name=f"{self.store.namespace}-task-{i}") for i in range(self.store.concurrency)]
            for worker in self._workers:
                worker.start()
            self._heartbeat_thread = threading.Thread(target=self._heartbeat, daemon=True,
                name=f"{self.store.namespace}-task-heartbeat")
            self._heartbeat_thread.start()

    def stop(self, timeout: float = 5) -> None:
        """Stop claiming, drain briefly; do not cancel live leases or replay work.

        A handler cannot be forcibly killed safely. If it outlives this call,
        heartbeats continue until it exits; abrupt process death expires leases.
        """
        self._stop.set()
        deadline = time.monotonic() + max(0, timeout)
        for thread in [*self._workers, self._heartbeat_thread]:
            if thread is not None:
                thread.join(max(0, deadline - time.monotonic()))

    def _consume(self) -> None:
        while not self._stop.is_set():
            try:
                record = self.store.claim(self.owner)
                if record is not None:
                    self._execute(record)
                    continue
            except Exception:
                logger.exception("%s task consumer failed", self.store.namespace)
            self._stop.wait(self.poll_seconds)

    def _execute(self, record: TaskRecord) -> None:
        with self._active_lock:
            self._active.add(record.task_id)
        context = ExecutionContext(self.store, record, self.owner, record.data)
        try:
            result = self.handler(context)
            self.store.update(record.task_id, self.owner, result, terminal=True)
        except BaseException as exc:
            # A SystemExit inside a handler must not strand a forever-renewed lease.
            code = exc.code if isinstance(exc, ExecutionFailed) else "TASK_EXECUTION_FAILED"
            try:
                self.store.update(record.task_id, self.owner, context.data, terminal=True,
                                  error_code=code, error=str(exc))
            except LeaseLost:
                logger.warning("Discarded result from expired execution %s", record.task_id)
            except Exception:
                logger.exception("Unable to finish task %s; its lease will expire", record.task_id)
            logger.exception("Task %s failed", record.task_id)
        finally:
            with self._active_lock:
                self._active.discard(record.task_id)

    def _heartbeat(self) -> None:
        next_cleanup = time.monotonic() + 60
        while not self._stop.is_set() or any(t.is_alive() for t in self._workers):
            try:
                with self._active_lock:
                    task_ids = list(self._active)
                self.store.heartbeat(self.owner, task_ids)
                if self.retention_seconds and time.monotonic() >= next_cleanup:
                    self.store.purge(self.retention_seconds)
                    next_cleanup = time.monotonic() + 60
            except Exception:
                logger.exception("%s task heartbeat failed", self.store.namespace)
            # Do not busy-spin while stop is set but a handler is still finishing.
            time.sleep(min(self.store.lease_seconds / 3, .5))


def runtime_store(namespace: str) -> TaskStore:
    """Lazy configuration: imports never create files or start threads."""
    path = os.environ.get("COMPLIANCE_TASK_DB") or str(
        Path(__file__).resolve().parents[1] / ".tmp" / "task-runtime" / "tasks.sqlite3")
    prefix = "COMPLIANCE_TASK_" + namespace.upper()
    return TaskStore(path, namespace,
        concurrency=int(os.environ.get(prefix + "_CONCURRENCY", "2")),
        capacity=int(os.environ.get(prefix + "_CAPACITY", "32")),
        lease_seconds=float(os.environ.get("COMPLIANCE_TASK_LEASE_SECONDS", "60")))
