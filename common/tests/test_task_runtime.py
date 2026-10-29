"""No real models: cross-process admission, fencing, recovery and bounded workers."""
import multiprocessing as mp
from pathlib import Path
import threading
import time

import pytest

from common.task_runtime import ExecutionFailed, TaskRuntime
from common.task_store import IdentityConflict, LeaseLost, QueueFull, TaskStore


def eventually(fn, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = fn()
        if value:
            return value
        time.sleep(.01)
    pytest.fail("condition not reached before timeout")


def _race(path, action, start, output, number):
    store = TaskStore(path, "text", concurrency=2, capacity=3, lease_seconds=60)
    start.wait(10)
    try:
        if action == "submit":
            record, _ = store.submit(str(number), {"input": number}, {})
        elif action == "duplicate":
            record, _ = store.submit(str(number), {"input": "same"}, {}, keys={"idempotency": "same"})
        else:
            record = store.claim(str(number))
        output.put(record.task_id if record else "none")
    except QueueFull:
        output.put("full")


def _claim_and_crash(path, output):
    store = TaskStore(path, "text", concurrency=1, capacity=3, lease_seconds=10, clock=lambda: 100)
    record = store.claim("dead-process")
    output.put(record.task_id)
    threading.Event().wait(30)


@pytest.mark.parametrize("action", ["submit", "duplicate", "claim"])
def test_atomic_capacity_and_claims_across_real_processes(tmp_path, action):
    path = str(tmp_path / "tasks.db")
    store = TaskStore(path, "text", concurrency=2, capacity=3)
    if action == "claim":
        for i in range(3):
            store.submit(str(i), {}, {})
    context = mp.get_context("spawn")
    start, output = context.Event(), context.Queue()
    workers = [context.Process(target=_race, args=(path, action, start, output, i)) for i in range(6)]
    try:
        for worker in workers:
            worker.start()
        start.set()
        results = [output.get(timeout=15) for _ in workers]
        for worker in workers:
            worker.join(10)
            assert worker.exitcode == 0
        if action == "submit":
            assert results.count("full") == 3
            assert store.counts()["queued"] == 3
        elif action == "duplicate":
            assert len(set(results)) == 1
            assert store.counts()["queued"] == 1
        else:
            assert results.count("none") == 4
            assert len(set(results) - {"none"}) == 2
            assert store.counts()["running"] == 2
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join(5)
        output.close()


def test_idempotency_is_scoped_atomic_and_checked_before_full(tmp_path):
    store = TaskStore(tmp_path / "tasks.db", "text", concurrency=1, capacity=1)
    first, fresh = store.submit("a", {"text": "甲"}, {"status": "pending"}, keys={"id": "same"})
    assert fresh
    duplicate, fresh = store.submit("b", {"text": "甲"}, {}, keys={"id": "same", "platform": "p"})
    assert not fresh and duplicate.task_id == first.task_id
    assert store.find({"platform": "p"}).task_id == "a"
    with pytest.raises(IdentityConflict):
        store.submit("c", {"text": "乙"}, {}, keys={"id": "same"})
    with pytest.raises(QueueFull):
        store.submit("c", {}, {}, keys={"id": "same"}, scope="another-tenant")
    record = store.claim("w")
    store.update(record.task_id, "w", {"result": "甲"}, terminal=True)
    record, _ = store.submit("c", {}, {}, keys={"id": "same"}, scope="another-tenant")
    assert record.task_id == "c"
    other_service = TaskStore(store.path, "image", concurrency=1, capacity=1)
    assert other_service.submit("a", {}, {}, keys={"id": "same"})[1]


def test_conflicting_keys_never_alias_different_tasks(tmp_path):
    store = TaskStore(tmp_path / "tasks.db", "text")
    store.submit("a", {}, {}, keys={"id": "a"})
    store.submit("b", {}, {}, keys={"platform": "b"})
    with pytest.raises(IdentityConflict):
        store.submit("c", {}, {}, keys={"id": "a", "platform": "b"})
    with pytest.raises(IdentityConflict):
        store.submit("a", {}, {})
    assert store.counts()["queued"] == 2


def test_process_death_fails_running_but_preserves_queued_and_completed(tmp_path):
    now = [100.0]
    path = str(tmp_path / "tasks.db")
    store = TaskStore(path, "text", concurrency=1, capacity=3, lease_seconds=10, clock=lambda: now[0])
    store.submit("done", {}, {})
    store.claim("first")
    store.update("done", "first", {"result": {"evidence": ["甲"]}}, terminal=True)
    store.submit("active", {}, {"stage": "ASR"})
    store.submit("queued", {}, {})
    context = mp.get_context("spawn")
    output = context.Queue()
    worker = context.Process(target=_claim_and_crash, args=(path, output))
    worker.start()
    try:
        assert output.get(timeout=10) == "active"
    finally:
        worker.terminate()
        worker.join(5)
        output.close()
    now[0] = 111
    reopened = TaskStore(path, "text", concurrency=1, capacity=3, lease_seconds=10, clock=lambda: now[0])
    assert reopened.get("done").data["result"]["evidence"] == ["甲"]
    assert reopened.get("active").error_code == "TASK_INTERRUPTED"
    assert reopened.get("active").state == "failed"
    assert reopened.claim("new").task_id == "queued"
    assert reopened.heartbeat("dead-process") == 0
    with pytest.raises(LeaseLost):
        reopened.update("active", "dead-process", {"late": "result"}, terminal=True)


def test_progress_lease_fencing_and_reconfiguration(tmp_path):
    now = [0.0]
    store = TaskStore(tmp_path / "tasks.db", "text", concurrency=1, capacity=2, lease_seconds=10, clock=lambda: now[0])
    store.submit("a", {}, {})
    store.claim("w")
    with pytest.raises(ValueError, match="limits differ"):
        TaskStore(store.path, "text", concurrency=2, capacity=3, clock=lambda: now[0])
    with pytest.raises(LeaseLost):
        store.update("a", "other-owner", {})
    store.update("a", "w", {"stage": "OCR"})
    now[0] = 9
    assert store.heartbeat("w", []) == 0
    assert store.heartbeat("w", ["a"]) == 1
    now[0] = 11
    assert store.get("a").state == "running"
    now[0] = 20
    assert store.heartbeat("w") == 0
    with pytest.raises(LeaseLost):
        store.update("a", "w", {}, terminal=True)
    assert store.get("a").data == {"stage": "OCR"}
    TaskStore(store.path, "text", concurrency=2, capacity=3, clock=lambda: now[0])


def test_retention_keeps_active_family_and_never_deletes_artifacts(tmp_path):
    now = [10.0]
    text = TaskStore(tmp_path / "tasks.db", "text", clock=lambda: now[0])
    video = TaskStore(text.path, "video", clock=lambda: now[0])
    artifact = tmp_path / "result.json"
    artifact.write_text("evidence", encoding="utf8")
    text.submit("child", {}, {"artifact": str(artifact)}, keys={"id": "key"}, root_task_id="parent", parent_task_id="parent")
    text.claim("t")
    text.update("child", "t", {"artifact": str(artifact)}, terminal=True)
    video.submit("parent", {}, {})
    now[0] = 200
    assert text.purge(100) == 0
    video.claim("v")
    video.update("parent", "v", {}, terminal=True)
    assert text.purge(100) == 1
    assert text.find({"id": "key"}) is None
    assert artifact.read_text() == "evidence"
    assert video.get("parent") is not None


def test_failed_handler_and_system_exit_release_capacity(tmp_path):
    store = TaskStore(tmp_path / "tasks.db", "text", concurrency=1, capacity=3)
    for name in ("expected", "exit", "success"):
        store.submit(name, {}, {})

    def run(context):
        if context.record.task_id == "expected":
            context.publish({"stage": "last stage"})
            raise ExecutionFailed("unavailable", "DEPENDENCY_UNAVAILABLE")
        if context.record.task_id == "exit":
            raise SystemExit("handler exit")
        return {"result": "done"}

    runtime = TaskRuntime(store, run, poll_seconds=.01)
    runtime.start()
    runtime.start()
    try:
        eventually(lambda: store.counts()["completed"] == 1)
        assert store.get("expected").error_code == "DEPENDENCY_UNAVAILABLE"
        assert store.get("expected").data["stage"] == "last stage"
        assert store.get("exit").state == "failed"
        assert store.get("success").data == {"result": "done"}
    finally:
        runtime.stop()
    assert not any(t.is_alive() for t in runtime._workers)


def test_waiting_video_does_not_block_child_text_namespace(tmp_path):
    text = TaskStore(tmp_path / "tasks.db", "text", concurrency=1, capacity=1)
    video = TaskStore(text.path, "video", concurrency=1, capacity=1)

    def parent(context):
        text.submit("child", {}, {}, root_task_id=context.record.task_id, parent_task_id=context.record.task_id)
        eventually(lambda: text.get("child").state == "completed")
        return {"result": text.get("child").data}

    runtimes = [TaskRuntime(text, lambda c: {"text": "done"}, poll_seconds=.01), TaskRuntime(video, parent, poll_seconds=.01)]
    video.submit("parent", {}, {})
    for runtime in runtimes:
        runtime.start()
    try:
        eventually(lambda: video.get("parent").state == "completed")
        assert video.get("parent").data["result"]["text"] == "done"
    finally:
        for runtime in reversed(runtimes):
            runtime.stop()


def test_stop_keeps_heartbeat_until_live_handler_finishes(tmp_path):
    store = TaskStore(tmp_path / "tasks.db", "text", concurrency=1, capacity=2, lease_seconds=.3)
    entered, release = threading.Event(), threading.Event()

    def slow(context):
        entered.set()
        assert release.wait(5)
        return {"result": "done"}

    runtime = TaskRuntime(store, slow, poll_seconds=.01)
    store.submit("a", {}, {})
    store.submit("b", {}, {})
    runtime.start()
    try:
        assert entered.wait(3)
        runtime.stop(timeout=0)
        with pytest.raises(RuntimeError, match="draining"):
            runtime.start()
        time.sleep(.7)
        assert store.get("a").state == "running"
        assert store.get("b").state == "queued"
    finally:
        release.set()
        runtime.stop()
    assert store.get("a").state == "completed"
    assert store.get("b").state == "queued"


def test_orphan_after_storage_failure_is_not_renewed_forever(tmp_path, monkeypatch):
    store = TaskStore(tmp_path / "tasks.db", "text", concurrency=1, capacity=1, lease_seconds=.2)
    store.submit("a", {}, {})
    finished = threading.Event()

    def broken(*a, **kw):
        finished.set()
        raise RuntimeError("synthetic persistence failure")

    monkeypatch.setattr(store, "update", broken)
    runtime = TaskRuntime(store, lambda c: {}, poll_seconds=.01)
    runtime.start()
    try:
        assert finished.wait(3)
        eventually(lambda: store.get("a").state == "failed")
        assert store.get("a").error_code == "TASK_INTERRUPTED"
    finally:
        runtime.stop()


def test_invalid_data_is_rejected_before_admission(tmp_path):
    store = TaskStore(tmp_path / "tasks.db", "text")
    for data in (None, [], {"score": float("nan")}, {"path": Path("file")}):
        with pytest.raises((TypeError, ValueError)):
            store.submit("a", {}, data)
    assert store.counts()["queued"] == 0
