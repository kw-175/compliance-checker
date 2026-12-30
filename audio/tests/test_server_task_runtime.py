"""Audio task API contracts with real ASGI/SQLite and no model calls."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading
import time

from fastapi.testclient import TestClient
import pytest

from audio import server
from audio.config.settings import Settings
from common.task_runtime import TaskRuntime
from common.task_store import TaskStore


@pytest.fixture
def env(monkeypatch, tmp_path):
    state = {"settings": Settings(_env_file=None, work_dir=tmp_path / "work", audio_execution_route="api"),
             "calls": [], "gate": None, "error": None}
    monkeypatch.setattr(server, "get_settings", lambda: state["settings"])
    monkeypatch.setenv("COMPLIANCE_TASK_DB", str(tmp_path / "tasks.sqlite3"))
    monkeypatch.setenv("COMPLIANCE_TASK_AUDIO_CONCURRENCY", "1")
    monkeypatch.setenv("COMPLIANCE_TASK_AUDIO_CAPACITY", "2")
    monkeypatch.setattr(server, "TaskRuntime", lambda store, handler: TaskRuntime(store, handler, poll_seconds=.01))

    class Executor:
        def __init__(self, *, settings, run_id, output_dir):
            self.run_id, self.output_dir = run_id, output_dir

        def execute(self, paths, **kwargs):
            state["calls"].append({"run_id": self.run_id, "output_dir": str(self.output_dir),
                                   "paths": paths, **kwargs})
            if state["gate"] is not None:
                assert state["gate"].wait(5), "audio gate not released"
            if state["error"]:
                raise RuntimeError(state["error"])
            return {"decision": "review", "findings": [{"category": "privacy.phone", "start": 1.2, "end": 2.5,
                "mapping_status": "mapped", "mapping_precision": "segment", "timestamp_granularity": "segment"}],
                "review_tasks": [{"id": "review"}], "artifacts": {"report": "report.json"}}

    class LocalPipeline:
        def __init__(self, *, settings):
            pass

        def execute(self, paths):
            executor = Executor(settings=None, run_id=self.run_id, output_dir=self.output_dir)
            return executor.execute(paths, route="local")

    monkeypatch.setattr(server, "AudioTextApiBridgeExecutor", Executor)
    monkeypatch.setattr(server, "AudioCompliancePipeline", LocalPipeline)
    return state


def submit(client, key="one", **extra):
    return client.post("/api/v1/check", json={"input_paths": ["/stable/audio.wav"], "idempotency_key": key, **extra})


def wait_status(client, task_id, expected="completed"):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/status/{task_id}")
        assert response.status_code == 200
        if response.json()["status"] == expected:
            return response.json()
        time.sleep(.01)
    pytest.fail(f"Expected {expected}: {response.json()}")


def test_queue_backpressure_selection_and_lineage(env):
    gate = env["gate"] = threading.Event()
    with TestClient(server.app) as client:
        try:
            response = submit(client, operator_id="CMP_003", root_task_id="root", parent_task_id="parent")
            assert response.status_code == 200
            task_id = response.json()["task_id"]
            wait_status(client, task_id, "running")
            second = submit(client, "two")
            assert second.json()["status"] == "pending"
            assert client.get(f"/api/v1/result/{second.json()['task_id']}").status_code == 202
            duplicate = submit(client, operator_id="CMP_003", root_task_id="root", parent_task_id="parent")
            assert duplicate.json()["task_id"] == task_id
            assert submit(client, operator_id="CMP_004").status_code == 409
            assert submit(client, operator_id="CMP_003", root_task_id="other", parent_task_id="parent").status_code == 409
            rejected = submit(client, "three")
            assert rejected.status_code == 429 and rejected.headers["retry-after"] == "1"
            health = client.get("/api/v1/health").json()
            assert (health["active_tasks"], health["queued_tasks"], health["model_readiness"]) == (1, 1, "not_checked")
            assert len(env["calls"]) == 1
            call = env["calls"][0]
            assert call["operator_id"] == "CMP_003"
            assert call["config_overrides"]["_runtime_root_task_id"] == "root"
            assert call["run_id"] == task_id
            record = server._runtime().store.get(task_id)
            assert (record.root_task_id, record.parent_task_id) == ("root", "parent")
        finally:
            gate.set()
        status = wait_status(client, task_id)
        wait_status(client, second.json()["task_id"])
        assert status["result"] is None  # Existing audio status contract omits large result.
        result = client.get(f"/api/v1/result/{task_id}").json()
        assert result["result_consistency"]["evidence_record_count"] == 1
        assert result["result_consistency"]["review_required"]
        assert result["result"]["findings"][0]["start"] == 1.2
        assert result["result"]["findings"][0]["mapping_precision"] == "segment"
        assert result["effective_request"]["root_task_id"] == "root"
        assert client.get("/api/v1/status/missing").status_code == 404
        assert client.get("/api/v1/result/missing").status_code == 404


def test_completed_audio_result_survives_new_process(env):
    with TestClient(server.app) as client:
        task_id = submit(client).json()["task_id"]
        wait_status(client, task_id)
        expected = client.get(f"/api/v1/result/{task_id}").json()
    script = """
import json, sys
from fastapi.testclient import TestClient
from audio.server import app
with TestClient(app) as client:
    response = client.get('/api/v1/result/' + sys.argv[1])
    assert response.status_code == 200, response.text
    print(json.dumps(response.json()))
"""
    process = subprocess.run([sys.executable, "-c", script, task_id],
        cwd=Path(__file__).resolve().parents[2], text=True, capture_output=True, timeout=20, check=True)
    assert json.loads(process.stdout) == expected
    assert len(env["calls"]) == 1


def test_queue_resume_and_local_route(env):
    with TestClient(server.app) as client:
        server._runtime().stop()
        request = {"config_overrides": {"execution_route": "local"}}
        task_id = submit(client, **request).json()["task_id"]
        assert not env["calls"]
    with TestClient(server.app) as client:
        wait_status(client, task_id)
        assert submit(client, **request).json()["task_id"] == task_id
        assert len(env["calls"]) == 1
        assert env["calls"][0]["route"] == "local"
        assert env["calls"][0]["output_dir"] == str(env["settings"].work_dir / task_id)


def test_failure_persists_without_replay(env):
    env["error"] = "synthetic ASR failure"
    with TestClient(server.app) as client:
        task_id = submit(client).json()["task_id"]
        failed = wait_status(client, task_id, "failed")
        assert failed["error_info"]["code"] == "AUDIO_PIPELINE_FAILED"
        assert client.get(f"/api/v1/result/{task_id}").status_code == 500
    with TestClient(server.app) as client:
        assert submit(client).json()["task_id"] == task_id
        assert wait_status(client, task_id, "failed")["error"] == "synthetic ASR failure"
        assert len(env["calls"]) == 1


def test_expired_audio_task_fails_without_replay(env, monkeypatch, tmp_path):
    now = [100.0]
    monkeypatch.setattr(server, "runtime_store", lambda namespace: TaskStore(tmp_path / "lease.sqlite3", namespace,
        concurrency=1, capacity=2, lease_seconds=3, clock=lambda: now[0]))
    with TestClient(server.app) as client:
        runtime = server._runtime()
        runtime.stop()
        task_id = submit(client).json()["task_id"]
        assert runtime.store.claim("dead-process").task_id == task_id
        now[0] += 4
        assert wait_status(client, task_id, "failed")["error_info"]["code"] == "TASK_INTERRUPTED"
        assert submit(client).json()["task_id"] == task_id
        assert not env["calls"]


def test_settings_drift_rejected_before_asr(env):
    with TestClient(server.app) as client:
        runtime = server._runtime()
        runtime.stop()
        task_id = submit(client).json()["task_id"]
        env["settings"] = env["settings"].model_copy(update={"audio_execution_route": "local"})
        runtime.start()
        assert wait_status(client, task_id, "failed")["error_info"]["code"] == "TASK_CONFIGURATION_CHANGED"
        assert not env["calls"]


def test_upload_content_identity_and_cleanup(env):
    def upload(client, content=b"audio", key="upload", options=None):
        return client.post("/api/v1/check-file", files={"file": ("sample.wav", content)},
            data={"config_overrides": json.dumps(options or {"idempotency_key": key})})

    with TestClient(server.app) as client:
        runtime = server._runtime()
        runtime.stop()
        response = upload(client)
        assert response.status_code == 200
        task_id = response.json()["task_id"]
        original = Path(runtime.store.get(task_id).request["input_paths"][0])
        assert upload(client).json()["task_id"] == task_id
        assert upload(client, b"different").status_code == 409
        assert submit(client, "second").status_code == 200
        assert upload(client, key="full").status_code == 429
        assert upload(client, options={"work_dir": 12}).status_code == 422
        assert original.read_bytes() == b"audio"
        assert list(original.parent.parent.iterdir()) == [original.parent]


def test_platform_identity_and_tenant_scope(env):
    with TestClient(server.app) as client:
        server._runtime().stop()
        request = {"input_paths": ["/stable/audio.wav"], "platform_task_id": "platform-one"}
        first = client.post("/api/v1/check", json=request).json()
        assert client.post("/api/v1/check", json=request).json()["task_id"] == first["task_id"]
        changed = {**request, "input_paths": ["/different.wav"]}
        assert client.post("/api/v1/check", json=changed).status_code == 409
        second = client.post("/api/v1/check", json={**request, "config_overrides": {"tenant_id": "two"}})
        assert second.status_code == 200 and second.json()["task_id"] != first["task_id"]
        for value in ("invalid json", "[]"):
            assert client.post("/api/v1/check-file", files={"file": ("x.wav", b"x")},
                data={"config_overrides": value}).status_code == 400


def test_audio_file_only_for_verified_task_local_mask(env, monkeypatch):
    from fastapi import HTTPException, Request
    task_id = "a" * 32
    path = env["settings"].work_dir / task_id / "redacted_audio" / "source.wav"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"sample")
    artifact = {"render_strategy": "silence", "metadata": {"silence_verified": True},
                "redacted_audio_path": str(path)}
    task = server.CheckTaskInfo(task_id=task_id, status=server.TaskStatus.COMPLETED,
                                result={"total_documents": 1, "redacted_audio": [artifact]})
    monkeypatch.setattr(server, "_load_task", lambda _: task)
    req = Request({"type": "http", "client": ("127.0.0.1", 1234)})
    assert Path(server.redacted_audio(task_id, req).path) == path
    with pytest.raises(HTTPException):
        server.redacted_audio(task_id, Request({"type": "http", "client": ("192.0.2.1", 1234)}))
    for change in ({"render_strategy": "copy"}, {"metadata": {}}, {"redacted_audio_path": str(path.parent.parent / "x.wav")}):
        task.result["redacted_audio"] = [{**artifact, **change}]
        with pytest.raises(HTTPException):
            server.redacted_audio(task_id, req)
