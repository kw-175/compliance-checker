"""Single-host Linux inference permits, independent of parent/task queue slots.

Locks cover only a caller's active RPC. Killing the caller releases the kernel
lock, but cannot guarantee cancellation of work already accepted by a remote model.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import fcntl
import math
import os
from pathlib import Path
import re
import time
from typing import BinaryIO, Iterator


class ResourceBusy(TimeoutError):
    """The inference resource could not be acquired within the caller's budget."""


class ResourceConfigurationError(RuntimeError):
    """Live callers disagree about the shared resource capacity."""


class ResourcePermit:
    def __init__(self, directory: Path | str, resource: str, *, capacity: int = 1, timeout: float = 300):
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", resource):
            raise ValueError("Invalid inference resource name")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or not 1 <= capacity <= 128:
            raise ValueError("Inference resource capacity must be an integer in 1..128")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Inference resource timeout must be finite and positive")
        self.directory = Path(directory) / resource
        self.resource, self.capacity = resource, capacity
        self.deadline = time.monotonic() + timeout
        self._configuration: BinaryIO | None = None
        self._slot: BinaryIO | None = None
        self._used = False

    def remaining(self) -> float:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise ResourceBusy(f"Inference resource deadline exceeded: {self.resource}")
        return remaining

    def _pause(self) -> None:
        time.sleep(min(.025, self.remaining()))

    def __enter__(self) -> ResourcePermit:
        if self._used:
            raise RuntimeError("Inference permits cannot be reused")
        self._used = True
        try:
            self.remaining()
            self.directory.mkdir(parents=True, exist_ok=True)
            self._configuration = (self.directory / "capacity.lock").open("a+b")
            handle = self._configuration
            while True:
                self.remaining()
                try:
                    # An exclusive lock means no other live holder OR waiter.
                    # Capacity may be changed only while the group is drained.
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    try:
                        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    except BlockingIOError:
                        self._pause()
                        continue
                else:
                    handle.seek(0)
                    if handle.read() != str(self.capacity).encode("ascii"):
                        handle.seek(0)
                        handle.truncate()
                        handle.write(str(self.capacity).encode("ascii"))
                        handle.flush()
                    try:
                        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    except BlockingIOError:
                        self._pause()
                        continue
                # Recheck after downgrade, which is not guaranteed atomic by flock.
                handle.seek(0)
                if handle.read() != str(self.capacity).encode("ascii"):
                    raise ResourceConfigurationError(
                        f"Inference resource capacity differs for {self.resource}; drain and reconfigure all callers"
                    )
                break
            while True:
                self.remaining()
                for index in range(self.capacity):
                    slot = (self.directory / f"slot-{index}.lock").open("a+b")
                    try:
                        fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        slot.close()
                    except BaseException:
                        slot.close()
                        raise
                    else:
                        self._slot = slot
                        self.remaining()
                        return self
                self._pause()
        except BaseException:
            self._close()
            raise

    def _close(self) -> None:
        # Closing releases kernel locks even on exceptions; never unlink live lockfiles.
        try:
            if self._slot is not None:
                self._slot.close()
        finally:
            self._slot = None
            if self._configuration is not None:
                self._configuration.close()
            self._configuration = None

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._close()


def model_capacity(resource: str) -> int:
    """The configured cross-process RPC limit, including callers outside this worker."""
    return int(os.environ.get(f"COMPLIANCE_RESOURCE_{resource.upper()}_CONCURRENCY", "1"))


@contextmanager
def model_permit(resource: str, *, timeout: float) -> Iterator[ResourcePermit]:
    """Resolve shared settings lazily; no filesystem work or threads on import.

    Qwen text, image and clip adapter callers intentionally use the SAME 'qwen'
    group. Apply on ONE side of an adapter, never both caller and backend.
    """
    database = Path(os.environ.get("COMPLIANCE_TASK_DB", "").strip() or
        Path(__file__).resolve().parents[1] / ".tmp/task-runtime/tasks.sqlite3")
    directory = os.environ.get("COMPLIANCE_RESOURCE_DIR", "").strip() or str(database.parent / "resource-locks")
    capacity = model_capacity(resource)
    with ExitStack() as locks:
        # Only the picture and video launch profiles set this sublimit. Wait
        # for it first so queued media calls never occupy shared Qwen slots.
        media_limit = os.environ.get("COMPLIANCE_RESOURCE_QWEN_MEDIA_CONCURRENCY")
        if resource == "qwen" and media_limit:
            media = locks.enter_context(ResourcePermit(
                directory, "qwen_media", capacity=int(media_limit), timeout=timeout,
            ))
            timeout = media.remaining()
        yield locks.enter_context(ResourcePermit(directory, resource, capacity=capacity, timeout=timeout))
