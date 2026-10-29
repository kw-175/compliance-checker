"""Single-host durable task queue. No model calls, threads, or pickle storage.

All workers use the same local SQLite file. Short write transactions arbitrate
admission/claims across processes; NEVER hold a transaction during inference.
Expired execution leases become failures, not automatic inference replays.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Callable, Iterator


class QueueFull(RuntimeError):
    pass


class IdentityConflict(RuntimeError):
    pass


class LeaseLost(RuntimeError):
    pass


@dataclass(frozen=True)
class TaskRecord:
    task_id: str
    namespace: str
    state: str
    request: dict[str, Any]
    data: dict[str, Any]
    created_at: float
    updated_at: float
    completed_at: float | None
    root_task_id: str
    parent_task_id: str
    owner: str
    lease_until: float | None
    error_code: str
    error: str


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _record(row: sqlite3.Row) -> TaskRecord:
    fields = {name: row[name] for name in TaskRecord.__dataclass_fields__}
    fields["request"] = json.loads(fields["request"])
    fields["data"] = json.loads(fields["data"])
    return TaskRecord(**fields)


def _enable_wal(db: sqlite3.Connection) -> None:
    # A fresh-file journal-mode upgrade can return SQLITE_BUSY immediately,
    # even with a connection busy timeout. Do not silently fall back to DELETE.
    deadline = time.monotonic() + 10
    while True:
        try:
            if db.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal":
                return
            mode = db.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            if mode.lower() != "wal":
                raise RuntimeError(f"Task database requires WAL journal mode, got {mode}")
            return
        except sqlite3.OperationalError as exc:
            # Python 3.10 does not expose sqlite_errorcode on all builds.
            if str(exc) not in {"database is locked", "database table is locked"}:
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            time.sleep(min(.025, remaining))


class TaskStore:
    def __init__(self, path: Path | str, namespace: str, *, concurrency: int = 2,
                 capacity: int = 32, lease_seconds: float = 60,
                 clock: Callable[[], float] = time.time):
        if not namespace or concurrency < 1 or capacity < concurrency or lease_seconds <= 0:
            raise ValueError("Require namespace, concurrency >= 1, capacity >= concurrency, lease > 0")
        self.path = Path(path).resolve()
        self.namespace = namespace
        self.concurrency = concurrency
        self.capacity = capacity
        self.lease_seconds = lease_seconds
        self.clock = clock
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            _enable_wal(db)
            db.executescript("""
                CREATE TABLE IF NOT EXISTS runtime_limits (
                    namespace TEXT PRIMARY KEY, concurrency INTEGER NOT NULL, capacity INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runtime_tasks (
                    namespace TEXT NOT NULL, task_id TEXT NOT NULL,
                    state TEXT NOT NULL CHECK(state IN ('queued','running','completed','failed')),
                    request TEXT NOT NULL, data TEXT NOT NULL, fingerprint TEXT NOT NULL,
                    created_at REAL NOT NULL, updated_at REAL NOT NULL, completed_at REAL,
                    root_task_id TEXT NOT NULL, parent_task_id TEXT NOT NULL DEFAULT '',
                    owner TEXT NOT NULL DEFAULT '', lease_until REAL,
                    error_code TEXT NOT NULL DEFAULT '', error TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY(namespace, task_id)
                );
                CREATE TABLE IF NOT EXISTS runtime_keys (
                    namespace TEXT NOT NULL, scope TEXT NOT NULL, kind TEXT NOT NULL,
                    value TEXT NOT NULL, task_id TEXT NOT NULL,
                    PRIMARY KEY(namespace, scope, kind, value),
                    FOREIGN KEY(namespace, task_id) REFERENCES runtime_tasks(namespace, task_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS runtime_queue ON runtime_tasks(namespace, state, created_at);
                CREATE INDEX IF NOT EXISTS runtime_root ON runtime_tasks(root_task_id, state);
            """)
        with self._transaction() as db:
            self._expire(db)
            limits = db.execute("SELECT concurrency, capacity FROM runtime_limits WHERE namespace=?", (namespace,)).fetchone()
            if limits is not None and tuple(limits) != (concurrency, capacity):
                active = db.execute("SELECT 1 FROM runtime_tasks WHERE namespace=? AND state IN ('queued','running') LIMIT 1", (namespace,)).fetchone()
                if active:
                    raise ValueError("Runtime limits differ: drain active tasks before reconfiguring all workers")
            db.execute("INSERT OR REPLACE INTO runtime_limits VALUES (?,?,?)", (namespace, concurrency, capacity))

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(str(self.path), timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            yield db
        finally:
            db.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def _expire(self, db: sqlite3.Connection) -> None:
        now = self.clock()
        db.execute("""UPDATE runtime_tasks SET state='failed', updated_at=?, completed_at=?,
            owner='', lease_until=NULL, error_code='TASK_INTERRUPTED',
            error='Worker lease expired; interrupted task was not automatically replayed'
            WHERE namespace=? AND state='running' AND lease_until<=?""", (now, now, self.namespace, now))

    def _matching(self, db: sqlite3.Connection, keys: dict[str, str], scope: str) -> sqlite3.Row | None:
        ids = set()
        for kind, value in keys.items():
            if not value:
                continue
            row = db.execute("SELECT task_id FROM runtime_keys WHERE namespace=? AND scope=? AND kind=? AND value=?",
                             (self.namespace, scope, kind, value)).fetchone()
            if row:
                ids.add(row[0])
        if len(ids) > 1:
            raise IdentityConflict("Idempotency keys refer to different existing tasks")
        if not ids:
            return None
        return db.execute("SELECT * FROM runtime_tasks WHERE namespace=? AND task_id=?", (self.namespace, ids.pop())).fetchone()

    def submit(self, task_id: str, request: dict[str, Any], data: dict[str, Any], *,
               keys: dict[str, str] | None = None, scope: str = "", fingerprint: str | None = None,
               root_task_id: str = "", parent_task_id: str = "") -> tuple[TaskRecord, bool]:
        if not isinstance(request, dict) or not isinstance(data, dict):
            raise TypeError("Task request and public data must be JSON objects")
        encoded_request, encoded_data = _json(request), _json(data)
        fingerprint = fingerprint if fingerprint is not None else hashlib.sha256(encoded_request.encode()).hexdigest()
        keys = {k: str(v).strip() for k, v in (keys or {}).items() if str(v).strip()}
        if not task_id:
            raise ValueError("task_id is required")
        with self._transaction() as db:
            self._expire(db)
            existing = self._matching(db, keys, scope)
            if existing is not None:
                if existing["fingerprint"] != fingerprint:
                    raise IdentityConflict("Idempotency key reused with a different request")
                for kind, value in keys.items():
                    db.execute("INSERT OR IGNORE INTO runtime_keys VALUES (?,?,?,?,?)",
                               (self.namespace, scope, kind, value, existing["task_id"]))
                return _record(existing), False
            active = db.execute("SELECT count(*) FROM runtime_tasks WHERE namespace=? AND state IN ('queued','running')", (self.namespace,)).fetchone()[0]
            capacity = db.execute("SELECT capacity FROM runtime_limits WHERE namespace=?", (self.namespace,)).fetchone()[0]
            if active >= capacity:
                raise QueueFull(f"{self.namespace} task capacity reached ({capacity} running + waiting)")
            now = self.clock()
            try:
                db.execute("""INSERT INTO runtime_tasks
                    (namespace,task_id,state,request,data,fingerprint,created_at,updated_at,root_task_id,parent_task_id)
                    VALUES (?,?,'queued',?,?,?,?,?,?,?)""",
                    (self.namespace, task_id, encoded_request, encoded_data, fingerprint, now, now, root_task_id or task_id, parent_task_id))
            except sqlite3.IntegrityError as exc:
                raise IdentityConflict("Task ID already exists") from exc
            for kind, value in keys.items():
                db.execute("INSERT INTO runtime_keys VALUES (?,?,?,?,?)", (self.namespace, scope, kind, value, task_id))
            row = db.execute("SELECT * FROM runtime_tasks WHERE namespace=? AND task_id=?", (self.namespace, task_id)).fetchone()
        return _record(row), True

    def find(self, keys: dict[str, str], *, scope: str = "") -> TaskRecord | None:
        with self._transaction() as db:
            self._expire(db)
            row = self._matching(db, keys, scope)
        return _record(row) if row else None

    def get(self, task_id: str) -> TaskRecord | None:
        with self._transaction() as db:
            self._expire(db)
            row = db.execute("SELECT * FROM runtime_tasks WHERE namespace=? AND task_id=?", (self.namespace, task_id)).fetchone()
        return _record(row) if row else None

    def counts(self) -> dict[str, int]:
        with self._transaction() as db:
            self._expire(db)
            rows = db.execute("SELECT state,count(*) FROM runtime_tasks WHERE namespace=? GROUP BY state", (self.namespace,)).fetchall()
        return {**dict.fromkeys(("queued", "running", "completed", "failed"), 0), **{r[0]: r[1] for r in rows}}

    def summaries(self, limit: int = 50) -> list[dict[str, Any]]:
        if not 1 <= limit <= 500:
            raise ValueError("Summary limit must be between 1 and 500")
        with self._transaction() as db:
            self._expire(db)
            rows = db.execute("""SELECT task_id,state,created_at,completed_at FROM runtime_tasks
                WHERE namespace=? ORDER BY created_at DESC,rowid DESC LIMIT ?""", (self.namespace, limit)).fetchall()
        return [dict(row) for row in rows]

    def claim(self, owner: str) -> TaskRecord | None:
        if not owner:
            raise ValueError("owner is required")
        with self._transaction() as db:
            self._expire(db)
            running = db.execute("SELECT count(*) FROM runtime_tasks WHERE namespace=? AND state='running'", (self.namespace,)).fetchone()[0]
            limit = db.execute("SELECT concurrency FROM runtime_limits WHERE namespace=?", (self.namespace,)).fetchone()[0]
            if running >= limit:
                return None
            row = db.execute("SELECT * FROM runtime_tasks WHERE namespace=? AND state='queued' ORDER BY created_at, rowid LIMIT 1", (self.namespace,)).fetchone()
            if row is None:
                return None
            now = self.clock()
            db.execute("UPDATE runtime_tasks SET state='running',owner=?,lease_until=?,updated_at=? WHERE namespace=? AND task_id=?",
                       (owner, now + self.lease_seconds, now, self.namespace, row["task_id"]))
            row = db.execute("SELECT * FROM runtime_tasks WHERE namespace=? AND task_id=?", (self.namespace, row["task_id"])).fetchone()
        return _record(row)

    def heartbeat(self, owner: str, task_ids: list[str] | None = None) -> int:
        if task_ids == []:
            return 0
        restriction = "" if task_ids is None else " AND task_id IN (" + ",".join("?" for _ in task_ids) + ")"
        with self._transaction() as db:
            now = self.clock()
            return db.execute("""UPDATE runtime_tasks SET lease_until=? WHERE namespace=? AND owner=?
                AND state='running' AND lease_until>?""" + restriction,
                (now + self.lease_seconds, self.namespace, owner, now, *(task_ids or []))).rowcount

    def update(self, task_id: str, owner: str, data: dict[str, Any], *, terminal: bool = False,
               error_code: str = "", error: str = "") -> None:
        if not isinstance(data, dict):
            raise TypeError("Task public data must be a JSON object")
        encoded = _json(data)
        with self._transaction() as db:
            now = self.clock()
            state = ("failed" if error_code else "completed") if terminal else "running"
            changed = db.execute("""UPDATE runtime_tasks SET data=?,state=?,updated_at=?,completed_at=?,error_code=?,error=?,
                owner=CASE WHEN ? THEN '' ELSE owner END, lease_until=CASE WHEN ? THEN NULL ELSE lease_until END
                WHERE namespace=? AND task_id=? AND owner=? AND state='running' AND lease_until>?""",
                (encoded, state, now, now if terminal else None, error_code, error, terminal, terminal,
                 self.namespace, task_id, owner, now)).rowcount
            if not changed:
                raise LeaseLost(f"Task {task_id} no longer belongs to this live execution")

    def amend_completed(self, task_id: str, expected_data: dict[str, Any], data: dict[str, Any]) -> None:
        """Compare-and-swap a human review; never bypass a running owner's lease."""
        if not isinstance(expected_data, dict) or not isinstance(data, dict):
            raise TypeError("Task public data must be a JSON object")
        expected, encoded = _json(expected_data), _json(data)
        with self._transaction() as db:
            changed = db.execute("""UPDATE runtime_tasks SET data=?,updated_at=?
                WHERE namespace=? AND task_id=? AND state='completed' AND data=?""",
                (encoded, self.clock(), self.namespace, task_id, expected)).rowcount
            if not changed:
                raise IdentityConflict("Completed task changed during review")

    def purge(self, retention_seconds: float, *, limit: int = 100) -> int:
        """Explicit retention; remove records/keys, NEVER referenced input/output files.

        Keep every root's terminal records while any associated task is active.
        Cross-service callers must propagate root_task_id for this protection.
        """
        if retention_seconds <= 0 or limit < 1:
            raise ValueError("Positive retention and limit required")
        with self._transaction() as db:
            self._expire(db)
            rows = db.execute("""SELECT t.task_id FROM runtime_tasks t WHERE t.namespace=?
                AND t.state IN ('completed','failed') AND t.completed_at<?
                AND NOT EXISTS (SELECT 1 FROM runtime_tasks a WHERE a.root_task_id=t.root_task_id
                    AND a.state IN ('queued','running')) ORDER BY t.completed_at LIMIT ?""",
                (self.namespace, self.clock() - retention_seconds, limit)).fetchall()
            db.executemany("DELETE FROM runtime_tasks WHERE namespace=? AND task_id=?", [(self.namespace, row[0]) for row in rows])
        return len(rows)
