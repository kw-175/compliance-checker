from concurrent.futures import ThreadPoolExecutor
import multiprocessing
from pathlib import Path
import threading
import time

import pytest

from common.resource_budget import ResourceBusy, ResourceConfigurationError, ResourcePermit, model_permit


def _process_use(directory, start, current, peak, mutex):
    assert start.wait(10)
    with ResourcePermit(directory, "qwen", capacity=2, timeout=10):
        with mutex:
            current.value += 1
            peak.value = max(peak.value, current.value)
        time.sleep(.08)
        with mutex:
            current.value -= 1


def _process_hold(directory, ready):
    with ResourcePermit(directory, "asr", timeout=10):
        ready.set()
        # The parent terminates this process while its permit is held.
        threading.Event().wait(30)


def test_resource_capacity_is_shared_across_spawned_processes(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    start, mutex = ctx.Event(), ctx.Lock()
    current, peak = ctx.Value("i", 0), ctx.Value("i", 0)
    workers = [ctx.Process(target=_process_use, args=(str(tmp_path), start, current, peak, mutex)) for _ in range(6)]
    for worker in workers:
        worker.start()
    start.set()
    try:
        for worker in workers:
            worker.join(15)
            assert worker.exitcode == 0
        assert peak.value == 2 and current.value == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join(5)


def test_threads_obey_same_capacity_and_release_on_exception(tmp_path):
    active, peak = 0, 0
    lock = threading.Lock()
    barrier = threading.Barrier(6)
    def run(index):
        nonlocal active, peak
        barrier.wait(5)
        with pytest.raises(RuntimeError, match="synthetic"):
            with ResourcePermit(tmp_path, "qwen", capacity=2, timeout=5):
                with lock:
                    active += 1
                    peak = max(peak, active)
                time.sleep(.03)
                with lock:
                    active -= 1
                raise RuntimeError("synthetic")
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(run, range(6)))
    assert peak == 2 and active == 0
    with ResourcePermit(tmp_path, "qwen", capacity=2, timeout=1):
        pass


def test_killed_holder_releases_kernel_permit(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Event()
    child = ctx.Process(target=_process_hold, args=(str(tmp_path), ready))
    child.start()
    try:
        assert ready.wait(10)
        with pytest.raises(ResourceBusy):
            with ResourcePermit(tmp_path, "asr", timeout=.06):
                pytest.fail("occupied permit was acquired")
        child.terminate()
        child.join(5)
        assert not child.is_alive()
        with ResourcePermit(tmp_path, "asr", timeout=1):
            pass
    finally:
        if child.is_alive():
            child.terminate()
        child.join(5)


def test_wait_counts_against_rpc_budget_and_different_groups_do_not_block(tmp_path):
    entered, release = threading.Event(), threading.Event()
    def hold():
        with ResourcePermit(tmp_path, "qwen", timeout=3):
            entered.set()
            assert release.wait(3)
    with ThreadPoolExecutor(max_workers=1) as pool:
        holder = pool.submit(hold)
        assert entered.wait(3)
        try:
            with ResourcePermit(tmp_path, "asr", timeout=.2):
                pass
            start = time.monotonic()
            with pytest.raises(ResourceBusy):
                with ResourcePermit(tmp_path, "qwen", timeout=.06):
                    pytest.fail("timeout must occur before RPC")
            assert time.monotonic() - start < 1
            delayed = ResourcePermit(tmp_path, "qwen", timeout=1)
            time.sleep(.04)
        finally:
            release.set()
        holder.result(3)
        with delayed as permit:
            assert 0 < permit.remaining() < .98
        with pytest.raises(RuntimeError, match="cannot be reused"):
            with delayed:
                pass


def test_limit_change_requires_drained_group(tmp_path):
    with ResourcePermit(tmp_path, "qwen", capacity=1, timeout=1):
        with pytest.raises(ResourceConfigurationError, match="drain and reconfigure"):
            with ResourcePermit(tmp_path, "qwen", capacity=2, timeout=1):
                pass
    # No holder/waiter remains, so all callers can now switch to the new capacity.
    with ResourcePermit(tmp_path, "qwen", capacity=2, timeout=1):
        with ResourcePermit(tmp_path, "qwen", capacity=2, timeout=1):
            pass


def test_lazy_shared_environment_configuration(tmp_path, monkeypatch):
    monkeypatch.delenv("COMPLIANCE_RESOURCE_DIR", raising=False)
    monkeypatch.setenv("COMPLIANCE_TASK_DB", str(tmp_path / "db/tasks.sqlite3"))
    monkeypatch.setenv("COMPLIANCE_RESOURCE_QWEN_CONCURRENCY", "2")
    with model_permit("qwen", timeout=1):
        with model_permit("qwen", timeout=1):
            assert (tmp_path / "db/resource-locks/qwen/slot-1.lock").exists()
    alternate = tmp_path / "shared"
    monkeypatch.setenv("COMPLIANCE_RESOURCE_DIR", str(alternate))
    with model_permit("qwen", timeout=1):
        assert (alternate / "qwen/capacity.lock").exists()


@pytest.mark.parametrize("options", [{"capacity": 0}, {"capacity": True}, {"capacity": 129},
    {"timeout": 0}, {"timeout": float("nan")}, {"timeout": float("inf")}, {"resource": "../outside"}])
def test_invalid_configuration_never_creates_files(tmp_path, options):
    with pytest.raises(ValueError):
        ResourcePermit(tmp_path / "absent", **{"resource": "qwen", **options})
    assert not (tmp_path / "absent").exists()


def test_filesystem_errors_fail_closed(tmp_path, monkeypatch):
    def denied(*args, **kwargs):
        raise PermissionError("synthetic lock permission")
    monkeypatch.setattr(Path, "mkdir", denied)
    with pytest.raises(PermissionError, match="synthetic lock permission"):
        with ResourcePermit(tmp_path, "qwen", timeout=1):
            pytest.fail("must not execute unbudgeted")


def test_media_limit_and_text_share_one_qwen_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("COMPLIANCE_RESOURCE_DIR", str(tmp_path))
    monkeypatch.setenv("COMPLIANCE_RESOURCE_QWEN_CONCURRENCY", "3")
    monkeypatch.setenv("COMPLIANCE_RESOURCE_QWEN_MEDIA_CONCURRENCY", "1")
    with model_permit("qwen", timeout=2):
        with pytest.raises(ResourceBusy):
            with model_permit("qwen", timeout=.08):
                pytest.fail("a second media call entered")
        # Text APIs consume the same global budget without the media sublimit.
        monkeypatch.delenv("COMPLIANCE_RESOURCE_QWEN_MEDIA_CONCURRENCY")
        with model_permit("qwen", timeout=2), model_permit("qwen", timeout=2):
            with pytest.raises(ResourceBusy):
                with model_permit("qwen", timeout=.08):
                    pytest.fail("combined limit exceeded")
    monkeypatch.setenv("COMPLIANCE_RESOURCE_QWEN_MEDIA_CONCURRENCY", "1")
    with model_permit("qwen", timeout=1) as permit:
        assert 0 < permit.remaining() <= 1
