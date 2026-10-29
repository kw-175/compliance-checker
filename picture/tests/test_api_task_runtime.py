"""HTTP/SQLite picture lifecycle with synthetic inference and real persistence."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from common.task_runtime import TaskRuntime
from common.task_store import IdentityConflict, LeaseLost, TaskStore
from picture.api import routes, task_runtime
from picture.domain.enums import DecisionType, FindingType, JobStatus
from picture.domain.models import BBox, PictureFinding, PicturePolicyResult, RegionMask
from picture.infra.config import PictureSettings

server = importlib.import_module("picture.api.app")


@pytest.fixture
def env(monkeypatch, tmp_path):
    settings = PictureSettings(_env_file=None, work_dir=tmp_path / "work", storage_base_path=tmp_path / "storage",
        ocr_provider="mock", pii_provider="mock", text_compliance_provider="none", safety_provider="mock",
        vision_provider="mock", segmentation_provider="mock")
    state = {"settings": settings, "calls": [], "gate": None, "error": None, "failed_result": False}
    monkeypatch.setattr(task_runtime, "get_settings", lambda: state["settings"])
    monkeypatch.setattr(routes, "get_settings", lambda: state["settings"])
    monkeypatch.setenv("COMPLIANCE_TASK_DB", str(tmp_path / "tasks.sqlite3"))
    monkeypatch.setenv("COMPLIANCE_TASK_PICTURE_CONCURRENCY", "1")
    monkeypatch.setenv("COMPLIANCE_TASK_PICTURE_CAPACITY", "2")
    monkeypatch.setattr(server, "TaskRuntime", lambda store, handler: TaskRuntime(store, handler, poll_seconds=.01))
    image = tmp_path / "source.png"
    Image.new("RGB", (100, 100), "white").save(image)
    state["image"] = str(image)

    class Orchestrator:
        def __init__(self, settings, repository):
            self.repo = repository

        def execute(self, job):
            state["calls"].append(job.model_dump(mode="json"))
            job.status = JobStatus.DETECTING
            job.precheck = {"current_step": "synthetic_detection", "current_provider": "synthetic"}
            self.repo.save_job(job)
            if state["gate"] is not None:
                assert state["gate"].wait(5), "picture gate not released"
            if state["error"]:
                raise RuntimeError(state["error"])
            job.status = JobStatus.FAILED if state["failed_result"] else JobStatus.DONE
            job.error = "synthetic returned failure" if state["failed_result"] else None
            job.error_detail = "SyntheticProviderError" if state["failed_result"] else None
            job.findings = [PictureFinding(finding_type=FindingType.TEXT_PII, category="phone_number", label="Phone",
                score=.9, text_span="13900001234", region=RegionMask(bbox=BBox(x=3, y=4, w=10, h=12)),
                metadata={"char_start": 0, "char_end": 11, "localization_status": "localized"})]
            job.policy_result = PicturePolicyResult(decision=DecisionType.PASS_REDACTED, reason_codes=["PII_PHONE"])
            self.repo.save_job(job)
            return job

    monkeypatch.setattr(task_runtime, "create_orchestrator", Orchestrator)
    return state


def submit(client, env, key="one", *, options=None, **extra):
    return client.post("/v1/picture/jobs", json={"source": {"uri": env["image"]},
        "options": {"idempotency_key": key, **(options or {})}, **extra})


def wait_status(client, job_id, expected="DONE"):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(f"/v1/picture/jobs/{job_id}")
        assert response.status_code == 200
        if response.json()["status"] == expected:
            return response.json()
        time.sleep(.01)
    pytest.fail(f"Expected {expected}: {response.json()}")


def test_admission_bounds_and_evidence_contract(env):
    gate = env["gate"] = threading.Event()
    options = {"root_task_id": "video-root", "parent_task_id": "video-parent", "privacy_operator_ids": ["PII_001"]}
    with TestClient(server.app) as client:
        try:
            response = submit(client, env, options=options)
            assert response.status_code == 201 and response.json()["status"] == "QUEUED"
            job_id = response.json()["job_id"]
            running = wait_status(client, job_id, "DETECTING")
            assert running["current_step"] == "synthetic_detection"
            assert running["effective_request"]["root_task_id"] == "video-root"
            record = server.app.state.task_runtime.store.get(job_id)
            assert (record.root_task_id, record.parent_task_id) == ("video-root", "video-parent")
            second = submit(client, env, "two").json()["job_id"]
            for suffix in ("result", "report"):
                assert client.get(f"/v1/picture/jobs/{second}/{suffix}").status_code == 202
            assert submit(client, env, options=options).json()["job_id"] == job_id
            for changed in ({"root_task_id": "changed"}, {"privacy_operator_ids": ["PII_002"]}):
                assert submit(client, env, options={**options, **changed}).status_code == 409
            assert submit(client, env, source={"uri": "different.png"}, options=options).status_code == 409
            rejected = submit(client, env, "three")
            assert rejected.status_code == 429 and rejected.headers["retry-after"] == "1"
            health = client.get("/api/v1/health").json()
            assert health["task_counts"]["running"] == health["task_counts"]["queued"] == 1
            assert health["storage"] == "sqlite" and health["model_readiness"] == "not_checked"
            assert len(env["calls"]) == 1
        finally:
            gate.set()
        wait_status(client, job_id)
        wait_status(client, second)
        report = client.get(f"/v1/picture/jobs/{job_id}/report").json()
        finding = report["findings"][0]
        assert finding["metadata"]["char_start"] == 0 and finding["region"]["bbox"]["x"] == 3
        assert client.get(f"/v1/picture/jobs/{job_id}/findings").json()["findings"][0]["text_span"] == "13900001234"
        assert client.get(f"/v1/picture/jobs/{job_id}/result").json()["decision"] == "pass_redacted"


def test_completed_picture_survives_new_interpreter(env):
    with TestClient(server.app) as client:
        job_id = submit(client, env).json()["job_id"]
        wait_status(client, job_id)
        expected = {suffix: client.get(f"/v1/picture/jobs/{job_id}/{suffix}").json()
            for suffix in ("report", "result", "findings")}
    script = """
import json, sys
from fastapi.testclient import TestClient
from picture.api.app import app
with TestClient(app) as client:
    print(json.dumps({suffix: client.get('/v1/picture/jobs/' + sys.argv[1] + '/' + suffix).json()
        for suffix in ('report', 'result', 'findings')}))
"""
    result = subprocess.run([sys.executable, "-c", script, job_id], cwd=Path(__file__).resolve().parents[2],
        capture_output=True, text=True, check=True, timeout=20)
    assert json.loads(next(line for line in result.stdout.splitlines() if line.startswith('{'))) == expected
    assert len(env["calls"]) == 1


def test_queued_picture_restart_and_explicit_rerun(env):
    with TestClient(server.app) as client:
        server.app.state.task_runtime.stop()
        job_id = submit(client, env, options={"root_task_id": "video", "parent_task_id": "video"}).json()["job_id"]
        assert not env["calls"]
    with TestClient(server.app) as client:
        wait_status(client, job_id)
        assert len(env["calls"]) == 1
        response = client.post(f"/v1/picture/jobs/{job_id}/rerun")
        assert response.status_code == 200
        new_id = response.json()["job_id"]
        assert new_id != job_id
        wait_status(client, new_id)
        new = server.app.state.task_runtime.store.get(new_id)
        assert new.root_task_id == new_id and new.parent_task_id == ""
        assert new.data["idempotency_key"] == new.data["platform_task_id"] == ""
        assert len(env["calls"]) == 2


@pytest.mark.parametrize("failure", ["exception", "failed_result"])
def test_picture_failure_is_durable_without_replay(env, failure):
    env["error"] = "synthetic exception" if failure == "exception" else None
    env["failed_result"] = failure == "failed_result"
    with TestClient(server.app) as client:
        job_id = submit(client, env).json()["job_id"]
        failed = wait_status(client, job_id, "FAILED")
        assert failed["error_info"]["code"] == "PICTURE_PIPELINE_FAILED"
        assert client.get(f"/v1/picture/jobs/{job_id}/result").status_code == 500
        if failure == "failed_result":
            job = routes._get_default_repo().get_job(job_id)
            assert job.error_detail == "SyntheticProviderError" and len(job.findings) == 1
    with TestClient(server.app) as client:
        assert submit(client, env).json()["job_id"] == job_id
        assert wait_status(client, job_id, "FAILED") == failed
        assert len(env["calls"]) == 1


def test_expired_owner_is_fenced_and_not_replayed(env, monkeypatch, tmp_path):
    now = [100.0]
    monkeypatch.setattr(server, "runtime_store", lambda ns: TaskStore(tmp_path / "lease.sqlite3", ns,
        concurrency=1, capacity=2, lease_seconds=3, clock=lambda: now[0]))
    with TestClient(server.app) as client:
        runtime = server.app.state.task_runtime
        runtime.stop()
        job_id = submit(client, env).json()["job_id"]
        record = runtime.store.claim("dead")
        assert record.task_id == job_id
        now[0] += 4
        assert wait_status(client, job_id, "FAILED")["error_info"]["code"] == "TASK_INTERRUPTED"
        with pytest.raises(LeaseLost):
            runtime.store.update(job_id, "dead", record.data, terminal=True)
        assert submit(client, env).json()["job_id"] == job_id
        assert not env["calls"]


def test_settings_drift_fails_before_provider(env):
    with TestClient(server.app) as client:
        runtime = server.app.state.task_runtime
        runtime.stop()
        job_id = submit(client, env).json()["job_id"]
        env["settings"] = env["settings"].model_copy(update={"ocr_provider": "changed"})
        runtime.start()
        assert wait_status(client, job_id, "FAILED")["error_info"]["code"] == "TASK_CONFIGURATION_CHANGED"
        assert not env["calls"]


def test_upload_identity_cleanup_and_platform_scope(env):
    def upload(client, content=b"picture", key="upload", **extra):
        return client.post("/v1/picture/jobs/file", files={"file": ("picture.png", content, "image/png")},
            data={"idempotency_key": key, **extra})
    with TestClient(server.app) as client:
        server.app.state.task_runtime.stop()
        first = upload(client)
        assert first.status_code == 201
        job_id = first.json()["job_id"]
        assert upload(client).json()["job_id"] == job_id
        assert upload(client, b"changed").status_code == 409
        assert upload(client, key="two").status_code == 201
        assert upload(client, key="three").status_code == 429
        assert upload(client, options="[]").status_code == 400
        assert upload(client, options='{"privacy_operator_ids": 42}').status_code == 422
        files = list((env["settings"].work_dir / "uploads").glob("*/*"))
        assert len(files) == 2 and all(path.read_bytes() == b"picture" for path in files)
        accepted = routes._get_default_repo().get_job(job_id)
        assert Path(accepted.source.uri.removeprefix("local://")).exists()


def test_atomic_duplicates_and_tenant_scope(env):
    with TestClient(server.app) as client:
        server.app.state.task_runtime.stop()
        with ThreadPoolExecutor(max_workers=8) as pool:
            responses = list(pool.map(lambda _: submit(client, env, "", options={"platform_task_id": "platform"}), range(8)))
        assert all(r.status_code == 201 for r in responses)
        assert len({r.json()["job_id"] for r in responses}) == 1
        assert submit(client, env, "", options={"platform_task_id": "platform"}, tenant_id="other").status_code == 201
        assert server.app.state.task_runtime.store.counts()["queued"] == 2
        assert client.post("/v1/picture/jobs", json={}).status_code == 422
        assert client.get("/v1/picture/jobs/missing").status_code == 404


def test_manual_review_is_persisted_and_rejects_concurrent_process(env):
    with TestClient(server.app) as client:
        job_id = submit(client, env).json()["job_id"]
        wait_status(client, job_id)
        repo = routes._get_default_repo()
        # Real second interpreter contends on the same file lock, not a Python mutex.
        script = """
import sys
from common.task_store import TaskStore, IdentityConflict
from picture.api.task_runtime import PictureTaskRepository
repo = PictureTaskRepository(TaskStore(sys.argv[1], 'picture', concurrency=1, capacity=2))
try:
    with repo.review(sys.argv[2]):
        raise AssertionError('review lock was not held')
except IdentityConflict:
    print('blocked')
"""
        with repo.review(job_id):
            result = subprocess.run([sys.executable, "-c", script, str(repo.store.path), job_id],
                capture_output=True, text=True, check=True, timeout=20)
            assert result.stdout.strip() == "blocked"
            assert client.post(f"/v1/picture/jobs/{job_id}/manual-redaction", json={}).status_code == 409
        response = client.post(f"/v1/picture/jobs/{job_id}/manual-redaction", json={"findings": [{
            "category": "face", "region": {"bbox": {"x": 10, "y": 20, "w": 30, "h": 40}}}], "reviewed_by": "tester"})
        assert response.status_code == 200, response.text
        after = client.get(f"/v1/picture/jobs/{job_id}/report").json()
        assert after["findings"][0]["metadata"]["manual_review"] is True
        assert after["step_audits"][-1]["input_signals"]["reviewed_by"] == "tester"
        assert client.get(f"/v1/picture/jobs/{job_id}/artifact/compliant").status_code == 200
    with TestClient(server.app) as client:
        assert client.get(f"/v1/picture/jobs/{job_id}/report").json() == after
        assert len(env["calls"]) == 1


def test_review_compare_and_swap_never_overwrites_running_or_changed_task(env):
    with TestClient(server.app) as client:
        runtime = server.app.state.task_runtime
        runtime.stop()
        job_id = submit(client, env).json()["job_id"]
        record = runtime.store.get(job_id)
        with pytest.raises(IdentityConflict):
            runtime.store.amend_completed(job_id, record.data, {"invalid": True})
        assert client.post(f"/v1/picture/jobs/{job_id}/manual-redaction", json={}).status_code == 409
        runtime.start()
        wait_status(client, job_id)
        record = runtime.store.get(job_id)
        changed = {**record.data, "warnings": ["reviewed"]}
        runtime.store.amend_completed(job_id, record.data, changed)
        with pytest.raises(IdentityConflict):
            runtime.store.amend_completed(job_id, record.data, record.data)
        assert runtime.store.get(job_id).data == changed


def test_actual_orchestrator_uses_fenced_repository_with_mock_providers(env, monkeypatch):
    monkeypatch.setattr(task_runtime, "create_orchestrator", routes.create_orchestrator)
    with TestClient(server.app) as client:
        job_id = submit(client, env).json()["job_id"]
        wait_status(client, job_id)
        report = client.get(f"/v1/picture/jobs/{job_id}/report").json()
        assert report["step_audits"] and report["artifacts"]["report_uri"]
        assert server.app.state.task_runtime.store.get(job_id).state == "completed"
        assert client.get(f"/v1/picture/jobs/{job_id}/artifact/report").status_code == 200
        with pytest.raises(IdentityConflict):
            routes._get_default_repo().save_job(routes._get_default_repo().get_job(job_id))


@pytest.mark.parametrize("failure", ["database", "storage"])
def test_review_failure_preserves_previous_artifact_revision(env, monkeypatch, failure):
    with TestClient(server.app) as client:
        job_id = submit(client, env).json()["job_id"]
        wait_status(client, job_id)
        url = f"/v1/picture/jobs/{job_id}"
        first = client.post(url + "/manual-redaction", json={"reviewed_by": "first"})
        assert first.status_code == 200
        report = client.get(url + "/report").json()
        old_bytes = {kind: client.get(url + "/artifact/" + kind).content for kind in ("compliant", "report")}
        store = server.app.state.task_runtime.store
        record = store.get(job_id)
        assert record.data["audit_package_uri"] == record.data["report_uri"]
        assert record.data["annotation_package_uri"] == record.data["compliant_image_uri"]
        with monkeypatch.context() as patch:
            if failure == "database":
                def reject(*args, **kwargs):
                    raise IdentityConflict("synthetic review save failure")
                patch.setattr(store, "amend_completed", reject)
                expected = 409
            else:
                from picture.application.orchestrator import PictureComplianceOrchestrator
                def reject(*args, **kwargs):
                    from fastapi import HTTPException
                    raise HTTPException(503, "synthetic report storage failure")
                patch.setattr(PictureComplianceOrchestrator, "_generate_report", reject)
                expected = 503
            response = client.post(url + "/manual-redaction", json={"findings": [{"category": "face",
                "region": {"bbox": {"x": 10, "y": 20, "w": 30, "h": 40}}}], "reviewed_by": "rejected"})
            assert response.status_code == expected
        assert client.get(url + "/report").json() == report
        assert store.get(job_id).data == record.data
        for kind, content in old_bytes.items():
            assert client.get(url + "/artifact/" + kind).content == content
        second = client.post(url + "/manual-redaction", json={"reviewed_by": "second"})
        assert second.status_code == 200
        assert second.json()["artifacts"]["report_uri"] != first.json()["artifacts"]["report_uri"]
        # Already distributed old references remain readable and unchanged after another successful review.
        for kind, field in (("compliant", "compliant_uri"), ("report", "report_uri")):
            assert Path(first.json()["artifacts"][field].removeprefix("local://")).read_bytes() == old_bytes[kind]
