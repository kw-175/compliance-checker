"""Single-host review serialization; artifact IO never holds a SQLite transaction."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
from typing import Iterator

from common.task_store import IdentityConflict, TaskRecord, TaskStore


class ReviewTaskNotFound(LookupError):
    pass


@contextmanager
def completed_task_review(store: TaskStore, task_id: str) -> Iterator[TaskRecord]:
    # Never unlink these files: another process may still hold the old inode.
    lock_dir = store.path.parent / "review-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256((store.namespace + ":" + task_id).encode()).hexdigest()
    with (lock_dir / (name + ".lock")).open("a+b") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise IdentityConflict("Task review is already in progress") from exc
        try:
            record = store.get(task_id)
            if record is None:
                raise ReviewTaskNotFound(task_id)
            if record.state != "completed":
                raise IdentityConflict("Only completed tasks can be reviewed")
            yield record
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
