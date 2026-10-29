"""Real ASGI lifecycle/SQLite tests; inference is always a synthetic pipeline."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

from fastapi.testclient import TestClient
import pytest

from common.contracts import ComplianceOutput
from common.task_runtime import TaskRuntime
from common.task_store import LeaseLost, TaskStore
from text import api_server as server
from text.config.settings import Settings


@pytest.fixture
def env(monkeypatch, tmp_path):
    settings = Settings(_env_file=None, work_dir=tmp_path / "work", upload_dir=tmp_path / "uploads")
    state = {"settings": settings, "calls": [], "gate": None, "error": None}
    monkeypatch.setattr(server, "get_settings", lambda: state["settings"])
    monkeypatch.setenv("COMPLIANCE_TASK_DB", str(tmp_path / "tasks.sqlite3"))
    monkeypatch.setenv("COMPLIANCE_TASK_TEXT_CONCURRENCY", "1")
    monkeypatch.setenv("COMPLIANCE_TASK_TEXT_CAPACITY", "2")
    monkeypatch.setattr(server, "TaskRuntime", lambda store, handler: TaskRuntime(store, handler, poll_seconds=.01))

    class Pipeline:
        def __init__(self, *, settings, run_id):
            self.settings, self.run_id = settings, run_id

        def execute(self, paths, *, profile):
            state["calls"].append((self.run_id, paths, profile))
            if state["gate"] is not None:
                assert state["gate"].wait(5), "test pipeline gate was not released"
            if state["error"]:
                raise RuntimeError(state["error"])
            work = self.settings.work_dir / self.run_id
            work.mkdir(parents=True, exist_ok=True)
            artifacts = {}
            for name, rows in {
                "privacy": [{"doc_id": "doc", "risk_type": "phone", "span": {"start": 0, "end": 11}}],
                "privacy_final_decisions": [{"doc_id": "doc", "review_task_count": 0}],
                "content_safety_final_decisions": [{"doc_id": "doc", "review_task_count": 0}],
            }.items():
                path = work / (name + ".jsonl")
                path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                artifacts[name] = str(path)
            return ComplianceOutput(pipeline_run_id=self.run_id,
                legacy_decision={"documents": [{"doc_id": "doc", "explanation": "synthetic result"}]},
                metadata={"artifact_paths": artifacts})

    monkeypatch.setattr(server, "APICompliancePipeline", Pipeline)
    return state


def wait_status(client, task_id, expected="completed"):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/status/{task_id}")
        assert response.status_code == 200
        if response.json()["status"] == expected:
            return response.json()
        time.sleep(.01)
    pytest.fail(f"Task did not become {expected}: {response.json()}")


def submit(client, key="one", **extra):
    return client.post("/api/v1/check", json={"package_paths": ["/stable/input.jsonl"],
                                              "idempotency_key": key, **extra})


def test_bounded_admission_duplicates_and_result_contract(env):
    gate = env["gate"] = threading.Event()
    with TestClient(server.app) as client:
        try:
            first = submit(client, root_task_id="video-root", parent_task_id="picture-parent", operator_id="CMP_001")
            assert first.status_code == 200
            first_id = first.json()["task_id"]
            wait_status(client, first_id, "running")
            second = submit(client, "two")
            assert second.json()["status"] == "pending"
            second_id = second.json()["task_id"]
            assert client.get(f"/api/v1/result/{second_id}").status_code == 202
            duplicate = submit(client, root_task_id="video-root", parent_task_id="picture-parent", operator_id="CMP_001")
            assert duplicate.json()["task_id"] == first_id
            assert submit(client, operator_id="CMP_002").status_code == 409
            assert submit(client, root_task_id="different-root", parent_task_id="picture-parent", operator_id="CMP_001").status_code == 409
            rejected = submit(client, "third")
            assert rejected.status_code == 429 and rejected.headers["retry-after"] == "1"
            health = client.get("/api/v1/health").json()
            assert (health["active_tasks"], health["queued_tasks"]) == (1, 1)
            assert health["model_readiness"] == "not_checked"
            assert len(env["calls"]) == 1
            record = server._runtime().store.get(first_id)
            assert (record.root_task_id, record.parent_task_id) == ("video-root", "picture-parent")
            assert first.json()["effective_request"]["root_task_id"] == "video-root"
        finally:
            gate.set()
        completed = wait_status(client, first_id)
        wait_status(client, second_id)
        result = client.get(f"/api/v1/result/{first_id}").json()
        assert result["legacy_decision"] == completed["result"]
        assert result["contract_version"] == "compliance-result.v1"
        assert result["document_explanations"] == [{"doc_id": "doc", "explanation": "synthetic result"}]
        assert result["result_consistency"]["evidence_record_count"] == 1
        assert result["artifact_records"]["privacy"][0]["span"] == {"start": 0, "end": 11}
        assert env["calls"][0][2] == "privacy_only"
        # Store one compliance payload, derive the legacy status result on read.
        assert server._runtime().store.get(first_id).data["result"] is None
        assert client.get("/api/v1/status/missing").status_code == 404
        assert client.get("/api/v1/result/missing").status_code == 404
        assert client.get("/api/v1/tasks?limit=0").status_code == 422
        assert client.get("/api/v1/tasks?limit=501").status_code == 422
        assert len(client.get("/api/v1/tasks?limit=1").json()) == 1


def test_completed_result_survives_fresh_process(env):
    with TestClient(server.app) as client:
        task_id = submit(client).json()["task_id"]
        wait_status(client, task_id)
        expected = client.get(f"/api/v1/result/{task_id}").json()
    # New interpreter: no app.state, Python objects, test patches or memory history.
    script = """
import json, sys
from fastapi.testclient import TestClient
from text.api_server import app
with TestClient(app) as client:
    response = client.get('/api/v1/result/' + sys.argv[1])
    assert response.status_code == 200, response.text
    print(json.dumps(response.json()))
"""
    process = subprocess.run([sys.executable, "-c", script, task_id],
        cwd=Path(__file__).resolve().parents[2], text=True, capture_output=True, timeout=20, check=True)
    assert json.loads(process.stdout) == expected
    assert len(env["calls"]) == 1


def test_queued_task_resumes_on_lifespan_restart(env):
    with TestClient(server.app) as client:
        server._runtime().stop()
        task_id = submit(client).json()["task_id"]
        assert client.get(f"/api/v1/status/{task_id}").json()["status"] == "pending"
        assert not env["calls"]
    with TestClient(server.app) as client:
        wait_status(client, task_id)
        assert submit(client).json()["task_id"] == task_id
        assert len(env["calls"]) == 1


def test_pipeline_error_is_durable_and_not_replayed(env):
    env["error"] = "synthetic pipeline failure"
    with TestClient(server.app) as client:
        task_id = submit(client).json()["task_id"]
        failed = wait_status(client, task_id, "failed")
        assert failed["error_info"]["code"] == "TEXT_PIPELINE_FAILED"
        assert client.get(f"/api/v1/result/{task_id}").status_code == 500
    with TestClient(server.app) as client:
        assert submit(client).json()["task_id"] == task_id
        assert wait_status(client, task_id, "failed")["error"] == "synthetic pipeline failure"
        assert len(env["calls"]) == 1


def test_expired_execution_is_failed_without_replay(env, monkeypatch, tmp_path):
    now = [100.0]
    monkeypatch.setattr(server, "runtime_store", lambda namespace: TaskStore(tmp_path / "lease.sqlite3", namespace,
        concurrency=1, capacity=2, lease_seconds=3, clock=lambda: now[0]))
    with TestClient(server.app) as client:
        runtime = server._runtime()
        runtime.stop()
        task_id = submit(client).json()["task_id"]
        record = runtime.store.claim("dead-process")
        assert record.task_id == task_id
        now[0] += 4
        failed = wait_status(client, task_id, "failed")
        assert failed["error_info"]["code"] == "TASK_INTERRUPTED"
        with pytest.raises(LeaseLost):
            runtime.store.update(task_id, "dead-process", record.data, terminal=True)
        assert submit(client).json()["task_id"] == task_id
        assert not env["calls"]


def test_queued_settings_change_fails_before_inference(env):
    with TestClient(server.app) as client:
        runtime = server._runtime()
        runtime.stop()
        task_id = submit(client).json()["task_id"]
        env["settings"] = env["settings"].model_copy(update={"local_compliance_model": "changed-model"})
        runtime.start()
        failed = wait_status(client, task_id, "failed")
        assert failed["error_info"]["code"] == "TASK_CONFIGURATION_CHANGED"
        assert not env["calls"]


def test_upload_retries_conflicts_and_rejections_clean_only_new_files(env):
    def upload(client, content=b"example", key="upload", config=None):
        return client.post("/api/v1/check-file", files={"file": ("example.jsonl", content)},
            data={"config_overrides": json.dumps(config or {"idempotency_key": key, "operator_id": "CMP_001"})})

    with TestClient(server.app) as client:
        runtime = server._runtime()
        runtime.stop()
        first = upload(client)
        assert first.status_code == 200
        task_id = first.json()["task_id"]
        original = Path(runtime.store.get(task_id).request["package_paths"][0])
        assert original.read_bytes() == b"example"
        assert upload(client).json()["task_id"] == task_id
        assert upload(client, b"changed").status_code == 409
        assert len(list(env["settings"].upload_dir.iterdir())) == 1
        assert submit(client, "second").status_code == 200
        assert upload(client, key="full").status_code == 429
        assert upload(client, config={"work_dir": 12}).status_code == 422
        assert original.read_bytes() == b"example"
        assert list(env["settings"].upload_dir.iterdir()) == [original.parent]
        runtime.start()
        wait_status(client, task_id)
        assert env["calls"][0][2] == "privacy_only"


def test_simultaneous_requests_share_one_admission(env):
    with TestClient(server.app) as client:
        server._runtime().stop()
        with ThreadPoolExecutor(max_workers=8) as pool:
            responses = list(pool.map(lambda _: submit(client), range(8)))
        assert {response.status_code for response in responses} == {200}
        assert len({response.json()["task_id"] for response in responses}) == 1
        assert server._runtime().store.counts()["queued"] == 1


def test_read_result_loads_durable_payload_once(env, monkeypatch):
    with TestClient(server.app) as client:
        task_id = submit(client).json()["task_id"]
        wait_status(client, task_id)
        original = server._load_task
        loaded = []

        def load(task_id):
            loaded.append(task_id)
            return original(task_id)

        monkeypatch.setattr(server, "_load_task", load)
        assert client.get(f"/api/v1/result/{task_id}").status_code == 200
        assert loaded == [task_id]
        loaded.clear()
        assert client.get(f"/api/v1/status/{task_id}").status_code == 200
        assert loaded == [task_id]


def test_input_alias_platform_identity_and_tenant_scope(env):
    with TestClient(server.app) as client:
        server._runtime().stop()
        request = {"input_paths": ["/stable/input.jsonl"], "platform_task_id": "platform-one"}
        first = client.post("/api/v1/check", json=request)
        task_id = first.json()["task_id"]
        assert client.post("/api/v1/check", json=request).json()["task_id"] == task_id
        changed = {**request, "input_paths": ["/different.jsonl"]}
        assert client.post("/api/v1/check", json=changed).status_code == 409
        tenant = client.post("/api/v1/check", json={**request, "config_overrides": {"tenant_id": "tenant-two"}})
        assert tenant.status_code == 200 and tenant.json()["task_id"] != task_id
        assert first.json()["effective_request"]["root_task_id"] == task_id
        assert client.post("/api/v1/check", json={"package_paths": []}).status_code == 422
        for value in ("invalid json", "[]"):
            response = client.post("/api/v1/check-file", files={"file": ("x.txt", b"x")},
                data={"config_overrides": value})
            assert response.status_code == 400
