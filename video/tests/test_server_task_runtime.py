"""Durable video API contracts; no decoding or model requests."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading
import time

from fastapi.testclient import TestClient
import pytest

from common.task_runtime import TaskRuntime
from common.task_store import TaskStore
from video import server
from video.config.settings import Settings
from video.domain.enums import VideoJobStatus
from video.domain.models import VideoAsset, VideoJob


@pytest.fixture
def env(monkeypatch, tmp_path):
    state = {"settings": Settings(_env_file=None, work_dir=tmp_path / "work", storage_base_path=tmp_path / "storage"),
             "calls": [], "gate": None, "error": None, "failed_result": False}
    monkeypatch.setattr(server, "get_settings", lambda: state["settings"])
    monkeypatch.setenv("COMPLIANCE_TASK_DB", str(tmp_path / "tasks.sqlite3"))
    monkeypatch.setenv("COMPLIANCE_TASK_VIDEO_CONCURRENCY", "1")
    monkeypatch.setenv("COMPLIANCE_TASK_VIDEO_CAPACITY", "2")
    monkeypatch.setattr(server, "TaskRuntime", lambda store, handler: TaskRuntime(store, handler, poll_seconds=.01))

    class Pipeline:
        def __init__(self, *, settings):
            self.settings = settings

        def execute(self, **kwargs):
            state["calls"].append({"run_id": self.run_id, "output_dir": str(self.output_dir), **kwargs})
            if state["gate"] is not None:
                assert state["gate"].wait(5), "video gate not released"
            if state["error"]:
                raise RuntimeError(state["error"])
            return VideoJob(status=VideoJobStatus.FAILED if state["failed_result"] else VideoJobStatus.DONE,
                error="synthetic branch failure" if state["failed_result"] else None,
                error_detail="PictureBranchError" if state["failed_result"] else None,
                asset=VideoAsset(original_uri=kwargs["input_path"], metadata={"phase0_delivery": {"status": "kept"}}),
                options=kwargs["options"])

    monkeypatch.setattr(server, "VideoCompliancePipeline", Pipeline)
    return state


def submit(client, key="one", **extra):
    return client.post("/api/v1/check", json={"input_path": "/stable/video.mp4", "idempotency_key": key, **extra})


def wait_status(client, task_id, expected="completed"):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/status/{task_id}")
        assert response.status_code == 200
        if response.json()["status"] == expected:
            return response.json()
        time.sleep(.01)
    pytest.fail(f"Expected {expected}: {response.json()}")


def test_admission_and_execution_contract(env):
    gate = env["gate"] = threading.Event()
    payload = {"root_task_id": "root", "parent_task_id": "parent", "operator_id": "CMP_005",
               "operator_selection": {"privacy": ["PII_001"]}, "task_context": {"task_type": "classification"},
               "tenant_id": "tenant", "profile": "profile", "dataset_id": "dataset", "asset_id": "asset",
               "cleaning_run_id": "clean", "options": {"max_workers": 1}}
    with TestClient(server.app) as client:
        try:
            response = submit(client, **payload)
            assert response.status_code == 200
            task_id = response.json()["task_id"]
            wait_status(client, task_id, "running")
            second = submit(client, "two")
            assert second.json()["status"] == "pending"
            assert client.get(f"/api/v1/result/{second.json()['task_id']}").status_code == 202
            assert submit(client, **payload).json()["task_id"] == task_id
            assert submit(client, **{**payload, "input_path": "/different.mp4"}).status_code == 409
            assert submit(client, **{**payload, "root_task_id": "other"}).status_code == 409
            assert submit(client, **{**payload, "operator_selection": {}}).status_code == 409
            rejected = submit(client, "three")
            assert rejected.status_code == 429 and rejected.headers["retry-after"] == "1"
            health = client.get("/api/v1/health").json()
            assert (health["active_tasks"], health["queued_tasks"], health["model_readiness"]) == (1, 1, "not_checked")
            assert len(env["calls"]) == 1
            call = env["calls"][0]
            for key in ("tenant_id", "profile", "dataset_id", "asset_id", "cleaning_run_id", "task_context", "operator_selection"):
                assert call[key] == payload[key]
            assert call["options"] == {"max_workers": 1, "operator_id": "CMP_005",
                "_runtime_root_task_id": "root", "_runtime_parent_task_id": task_id}
            assert call["run_id"] == task_id
            assert call["output_dir"] == str(env["settings"].work_dir / task_id)
        finally:
            gate.set()
        status = wait_status(client, task_id)
        wait_status(client, second.json()["task_id"])
        result = client.get(f"/api/v1/result/{task_id}").json()
        assert status["result"] == result["result"]  # Video status historically includes its result.
        assert result["result_consistency"]["modality"] == "video"
        assert result["result"]["asset"]["metadata"]["phase0_delivery"]["status"] == "kept"
        assert result["effective_request"]["root_task_id"] == "root"
        for endpoint in ("status", "result"):
            assert client.get(f"/api/v1/{endpoint}/missing").status_code == 404


def test_video_result_survives_new_interpreter(env):
    with TestClient(server.app) as client:
        task_id = submit(client).json()["task_id"]
        wait_status(client, task_id)
        expected = client.get(f"/api/v1/result/{task_id}").json()
    script = """
import json, sys
from fastapi.testclient import TestClient
from video.server import app
with TestClient(app) as client:
    response = client.get('/api/v1/result/' + sys.argv[1])
    assert response.status_code == 200, response.text
    print(json.dumps(response.json()))
"""
    result = subprocess.run([sys.executable, "-c", script, task_id],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, check=True, timeout=20)
    assert json.loads(result.stdout) == expected
    assert len(env["calls"]) == 1


def test_video_queue_resumes_once(env):
    with TestClient(server.app) as client:
        server._runtime().stop()
        task_id = submit(client).json()["task_id"]
        assert not env["calls"]
    with TestClient(server.app) as client:
        wait_status(client, task_id)
        assert submit(client).json()["task_id"] == task_id
        assert len(env["calls"]) == 1


@pytest.mark.parametrize("failure", ["exception", "failed_result"])
def test_video_failure_keeps_diagnostics_and_does_not_replay(env, failure):
    env["error"] = "synthetic video exception" if failure == "exception" else None
    env["failed_result"] = failure == "failed_result"
    with TestClient(server.app) as client:
        task_id = submit(client).json()["task_id"]
        failed = wait_status(client, task_id, "failed")
        assert failed["error_info"]["code"] == "VIDEO_PIPELINE_FAILED"
        assert failed["stage"] == "failed"
        assert client.get(f"/api/v1/result/{task_id}").status_code == 500
        if failure == "failed_result":
            assert failed["error_info"]["error_type"] == "PictureBranchError"
            assert failed["result"]["status"] == "failed"
            assert failed["result"]["asset"]["metadata"]["phase0_delivery"]["status"] == "kept"
    with TestClient(server.app) as client:
        assert submit(client).json()["task_id"] == task_id
        assert wait_status(client, task_id, "failed") == failed
        assert len(env["calls"]) == 1


def test_video_expired_owner_is_not_replayed(env, monkeypatch, tmp_path):
    now = [100.0]
    monkeypatch.setattr(server, "runtime_store", lambda namespace: TaskStore(tmp_path / "lease.sqlite3", namespace,
        concurrency=1, capacity=2, lease_seconds=3, clock=lambda: now[0]))
    with TestClient(server.app) as client:
        runtime = server._runtime()
        runtime.stop()
        task_id = submit(client).json()["task_id"]
        assert runtime.store.claim("dead").task_id == task_id
        now[0] += 4
        assert wait_status(client, task_id, "failed")["error_info"]["code"] == "TASK_INTERRUPTED"
        assert submit(client).json()["task_id"] == task_id
        assert not env["calls"]


def test_video_settings_drift_before_execution(env):
    with TestClient(server.app) as client:
        runtime = server._runtime()
        runtime.stop()
        task_id = submit(client).json()["task_id"]
        env["settings"] = env["settings"].model_copy(update={"max_workers": 7})
        runtime.start()
        assert wait_status(client, task_id, "failed")["error_info"]["code"] == "TASK_CONFIGURATION_CHANGED"
        assert not env["calls"]


def test_video_upload_identity_and_cleanup(env):
    def upload(client, content=b"video", key="upload", **extra):
        return client.post("/api/v1/check-file", files={"file": ("video.mp4", content)},
            data={"request": json.dumps({"idempotency_key": key, **extra})})

    with TestClient(server.app) as client:
        runtime = server._runtime()
        runtime.stop()
        response = upload(client)
        assert response.status_code == 200
        task_id = response.json()["task_id"]
        original = Path(runtime.store.get(task_id).request["payload"]["input_path"])
        assert upload(client).json()["task_id"] == task_id
        assert upload(client, b"changed").status_code == 409
        assert upload(client, options={"max_workers": 1}).status_code == 409
        assert submit(client, "second").status_code == 200
        assert upload(client, key="full").status_code == 429
        assert upload(client, config_overrides={"work_dir": 12}).status_code == 422
        assert upload(client, operator_selection=[]).status_code == 422
        assert original.read_bytes() == b"video"
        assert list(original.parent.parent.iterdir()) == [original.parent]


def test_video_platform_scope_and_invalid_payload(env):
    with TestClient(server.app) as client:
        server._runtime().stop()
        payload = {"input_path": "/stable/video.mp4", "platform_task_id": "platform"}
        first = client.post("/api/v1/check", json=payload).json()
        assert client.post("/api/v1/check", json=payload).json()["task_id"] == first["task_id"]
        assert client.post("/api/v1/check", json={**payload, "input_path": "/other.mp4"}).status_code == 409
        second = client.post("/api/v1/check", json={**payload, "tenant_id": "two"})
        assert second.status_code == 200 and second.json()["task_id"] != first["task_id"]
        for value in ("invalid json", "[]"):
            assert client.post("/api/v1/check-file", files={"file": ("x.mp4", b"x")},
                data={"request": value}).status_code == 400
