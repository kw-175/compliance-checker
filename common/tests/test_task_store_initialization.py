"""Fresh shared-database initialization, without model/service dependencies."""
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import sqlite3
import threading

import pytest

from common import task_store
from common.task_store import TaskStore, _enable_wal


def _initialize_together(path, start, output, index):
    try:
        assert start.wait(10)
        store = TaskStore(path, f"service{index}")
        store.submit("first", {}, {})
        output.put((index, store.get("first").state))
    except Exception as exc:
        output.put((index, repr(exc)))


def test_fresh_shared_database_starts_across_six_processes(tmp_path):
    context = mp.get_context("spawn")
    start, output = context.Event(), context.Queue()
    path = str(tmp_path / "fresh.sqlite3")
    workers = [context.Process(target=_initialize_together, args=(path, start, output, index)) for index in range(6)]
    try:
        for worker in workers:
            worker.start()
        start.set()
        results = [output.get(timeout=15) for _ in workers]
        for worker in workers:
            worker.join(10)
            assert worker.exitcode == 0
        assert sorted(results) == [(index, "queued") for index in range(6)]
        with sqlite3.connect(path) as db:
            assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join(5)
        output.close()


def test_real_sqlite_busy_during_wal_upgrade_retries_after_unlock(tmp_path):
    path = str(tmp_path / "locked.sqlite3")
    blocked = threading.Event()
    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute("CREATE TABLE existing (id INTEGER)")
    holder.execute("BEGIN EXCLUSIVE")

    def initialize():
        db = sqlite3.connect(path, timeout=0, isolation_level=None)
        class ObservedConnection:
            def execute(self, sql):
                try:
                    return db.execute(sql)
                except sqlite3.OperationalError:
                    blocked.set()
                    raise
        try:
            _enable_wal(ObservedConnection())
            return db.execute("PRAGMA journal_mode").fetchone()[0]
        finally:
            db.close()

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(initialize)
            try:
                assert blocked.wait(5), "did not exercise a real SQLite lock error"
                assert not result.done()
            finally:
                holder.rollback()
            assert result.result(timeout=5) == "wal"
    finally:
        holder.close()


def test_existing_wal_does_not_request_another_mode_upgrade():
    class AlreadyWal:
        def execute(self, sql):
            assert sql == "PRAGMA journal_mode"
            return self
        def fetchone(self):
            return ("wal",)
    _enable_wal(AlreadyWal())


def test_busy_retry_is_bounded_and_preserves_the_original_error(monkeypatch):
    now, attempts = [0.0], []
    monkeypatch.setattr(task_store.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(task_store.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    error = sqlite3.OperationalError("database is locked")
    class Busy:
        def execute(self, sql):
            attempts.append(sql)
            raise error
    with pytest.raises(sqlite3.OperationalError) as captured:
        _enable_wal(Busy())
    assert captured.value is error
    assert now[0] == 10 and len(attempts) > 1


def test_unrelated_errors_and_non_wal_modes_fail_closed():
    class Broken:
        def execute(self, sql):
            raise sqlite3.OperationalError("attempt to write a readonly database")
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        _enable_wal(Broken())
    class Unsupported:
        def execute(self, sql):
            return self
        def fetchone(self):
            return ("delete",)
    with pytest.raises(RuntimeError, match="requires WAL"):
        _enable_wal(Unsupported())
