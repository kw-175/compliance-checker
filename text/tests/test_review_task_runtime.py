"""Review persistence, immutable artifacts and cross-process serialization; no models."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import threading

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest

from common.contracts import ComplianceOutput
from common.task_review import completed_task_review
from common.task_runtime import TaskRuntime
from common.task_store import IdentityConflict
from text import api_server as server
from text.config.settings import Settings
from text.jsonl_utils import read_jsonl, write_jsonl

KINDS = ("content_safety", "privacy")


def route(kind, task_id="reviewed", *, submit=True):
    prefix = "/api/v1/privacy/review" if kind == "privacy" else "/api/v1/review"
    return f"{prefix}/tasks/{task_id}" + ("/decisions" if submit else "")


def decision(kind, index=1):
    return {"review_task_id": f"{kind}-{index}", "reviewer_id": f"reviewer-{index}",
        "review_decision": "allow_with_restriction", "review_reason": "人工确认示例",
        "final_action": "P1", "final_risk_level": "C1", "final_training_eligibility": "T1",
        "final_privacy_action": "retain", "final_training_suitability": "restricted"}


@pytest.fixture
def env(monkeypatch, tmp_path):
    settings = Settings(_env_file=None, work_dir=tmp_path / "work", upload_dir=tmp_path / "uploads")
    monkeypatch.setattr(server, "get_settings", lambda: settings)
    monkeypatch.setenv("COMPLIANCE_TASK_DB", str(tmp_path / "tasks.sqlite3"))
    monkeypatch.setenv("COMPLIANCE_TASK_TEXT_CONCURRENCY", "1")
    monkeypatch.setenv("COMPLIANCE_TASK_TEXT_CAPACITY", "2")
    monkeypatch.setattr(server, "TaskRuntime", lambda store, handler: TaskRuntime(store, handler, poll_seconds=.01))
    with TestClient(server.app) as client:
        server._runtime().stop()  # Seed durable results, never execute a real pipeline.
        yield client, server._runtime().store, settings


def seed(env, task_id="reviewed", state="completed"):
    _, store, settings = env
    work = settings.work_dir / task_id
    paths = {}
    for kind in KINDS:
        tasks = [{"review_task_id": f"{kind}-{i}", "doc_id": "doc", "finding_id": f"{kind}-finding-{i}",
            "current_decision": {"action": "P3", "risk_level_code": "C2", "training_eligibility": "T2"},
            "privacy_action": "manual_review", "document_assessment": {"training_suitability": "restricted"}}
            for i in (1, 2)]
        initial = [{"doc_id": "doc", "decision": "P3", "privacy_action": "manual_review"}]
        finalize = server.build_final_decisions if kind == "content_safety" else server.build_privacy_final_decisions
        for name, rows in {f"{kind}_review_tasks": tasks, f"{kind}_decisions": initial,
            f"{kind}_review_results": [], f"{kind}_final_decisions": finalize(initial, tasks)}.items():
            path = work / f"{name}.jsonl"
            write_jsonl(rows, path)
            paths[name] = str(path)
    record, _ = server._enqueue(task_id, ["/stable/input.jsonl"], {}, {})
    if state == "queued":
        return record
    claimed = store.claim("seed")
    assert claimed.task_id == task_id
    if state == "running":
        return claimed
    output = ComplianceOutput(pipeline_run_id=task_id, legacy_decision={"original": True},
        metadata={"artifact_paths": paths})
    data = {**record.data, "compliance_output": output.model_dump(mode="json"), "artifact_paths": paths,
            "stage": "completed", "progress": 100}
    store.update(task_id, "seed", data, terminal=True, error_code="SYNTHETIC_FAILED" if state == "failed" else "")
    return store.get(task_id)


def artifact_bytes(data):
    return {path: Path(path).read_bytes() for path in data["artifact_paths"].values()}


@pytest.mark.parametrize("kind", KINDS)
def test_reviews_version_artifacts_accumulate_and_survive_restart(env, kind):
    client, store, _ = env
    original = seed(env)
    original_bytes = artifact_bytes(original.data)
    response = client.post(route(kind), json=[decision(kind)])
    assert response.status_code == 200, response.text
    first = response.json()
    assert first["review_result_count"] == 1
    assert first["final_decisions"][0]["reviewed_task_count"] == 1
    assert "/reviews/" in first["artifact_path"]
    second = client.post(route(kind), json=[decision(kind, 2)]).json()
    assert second["review_result_count"] == 2
    assert second["artifact_path"] != first["artifact_path"]
    assert second["final_decisions"][0]["review_status"] == "reviewed"
    assert len(read_jsonl(Path(first["artifact_path"]))) == 1
    current = store.get("reviewed")
    assert current.completed_at == original.completed_at and current.state == "completed"
    assert current.data["compliance_output"]["metadata"]["artifact_paths"] == current.data["artifact_paths"]
    assert current.data["compliance_output"]["legacy_decision"] == {"original": True}
    assert artifact_bytes(original.data) == original_bytes
    expected = client.get("/api/v1/result/reviewed").json()
    assert expected[f"{kind}_final_decisions"] == second["final_decisions"]
    assert expected["artifact_records"][f"{kind}_review_results"] == second["results"]
    script = """
import json
from fastapi.testclient import TestClient
from text.api_server import app
with TestClient(app) as client:
    response = client.get('/api/v1/result/reviewed')
    assert response.status_code == 200, response.text
    print(json.dumps(response.json()))
"""
    process = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[2],
        text=True, capture_output=True, timeout=20, check=True)
    assert json.loads(process.stdout) == expected


def test_content_and_privacy_reviews_preserve_each_others_references(env):
    client, store, _ = env
    seed(env)
    content = client.post(route("content_safety"), json=[decision("content_safety")]).json()
    privacy = client.post(route("privacy"), json=[decision("privacy")]).json()
    paths = store.get("reviewed").data["artifact_paths"]
    assert paths["content_safety_review_results"] == content["artifact_path"]
    assert paths["privacy_review_results"] == privacy["artifact_path"]
    result = client.get("/api/v1/result/reviewed").json()
    assert result["content_safety_final_decisions"] == content["final_decisions"]
    assert result["privacy_final_decisions"] == privacy["final_decisions"]


def test_cross_process_review_lock_blocks_both_endpoints_without_writes(env):
    client, store, settings = env
    original = seed(env)
    script = """
from fastapi.testclient import TestClient
from text.api_server import app
with TestClient(app) as client:
    for path in ['/api/v1/review/tasks/reviewed/decisions', '/api/v1/privacy/review/tasks/reviewed/decisions']:
        response = client.post(path, json=[])
        assert response.status_code == 409, response.text
"""
    with completed_task_review(store, "reviewed"):
        subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[2],
            text=True, capture_output=True, timeout=20, check=True)
    assert store.get("reviewed").data == original.data
    assert not (settings.work_dir / "reviewed" / "reviews").exists()
    assert client.post(route("privacy"), json=[decision("privacy")]).status_code == 200


def test_concurrent_reader_observes_old_revision_until_atomic_publish(env, monkeypatch):
    client, store, _ = env
    seed(env)
    old_result = client.get("/api/v1/result/reviewed").json()
    entered, release = threading.Event(), threading.Event()
    write = server.write_jsonl
    def blocked_write(rows, path):
        write(rows, path)
        if path.name == "content_safety_review_results.jsonl":
            entered.set()
            assert release.wait(5), "review gate not released"
    monkeypatch.setattr(server, "write_jsonl", blocked_write)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(client.post, route("content_safety"), json=[decision("content_safety")])
        try:
            assert entered.wait(5)
            assert client.get("/api/v1/result/reviewed").json() == old_result
            assert client.post(route("privacy"), json=[decision("privacy")]).status_code == 409
        finally:
            release.set()
        assert pending.result(5).status_code == 200
    assert client.post(route("privacy"), json=[decision("privacy")]).status_code == 200
    assert len(client.get("/api/v1/result/reviewed").json()["artifact_records"]["content_safety_review_results"]) == 1


@pytest.mark.parametrize("failure", ["second_write", "compare_and_swap"])
def test_failed_review_never_damages_previous_version(env, monkeypatch, failure):
    client, store, _ = env
    seed(env)
    first = client.post(route("privacy"), json=[decision("privacy")]).json()
    original = store.get("reviewed")
    original_bytes = artifact_bytes(original.data)
    expected = client.get("/api/v1/result/reviewed").json()
    with monkeypatch.context() as patches:
        if failure == "compare_and_swap":
            def reject(*args):
                raise IdentityConflict("synthetic stale review")
            patches.setattr(store, "amend_completed", reject)
            expected_status = 409
        else:
            write = server.write_jsonl
            def fail_second(rows, path):
                if path.name == "privacy_final_decisions.jsonl":
                    raise HTTPException(status_code=503, detail="synthetic disk failure")
                write(rows, path)
            patches.setattr(server, "write_jsonl", fail_second)
            expected_status = 503
        response = client.post(route("privacy"), json=[decision("privacy", 2)])
        assert response.status_code == expected_status, response.text
    assert store.get("reviewed").data == original.data
    assert artifact_bytes(original.data) == original_bytes
    assert client.get("/api/v1/result/reviewed").json() == expected
    # The failed attempt released its lock; the successful attempt uses a new directory.
    next_review = client.post(route("privacy"), json=[decision("privacy", 2)]).json()
    assert next_review["review_result_count"] == 2
    assert next_review["artifact_path"] != first["artifact_path"]


@pytest.mark.parametrize("state", ["queued", "running", "failed", "missing"])
def test_only_persisted_completed_tasks_can_be_reviewed(env, state):
    client, store, settings = env
    if state != "missing":
        seed(env, state=state)
    else:
        # An orphan artifact alone must not authorize modifying a nonexistent task.
        write_jsonl([{}], settings.work_dir / "reviewed" / "02d_content_safety_review_tasks.jsonl")
    before = {str(path): path.read_bytes() for path in settings.work_dir.rglob("*.jsonl")}
    for kind in KINDS:
        response = client.post(route(kind), json=[decision(kind)])
        assert response.status_code == (404 if state == "missing" else 409)
        if state in {"queued", "running", "missing"}:
            response = client.get(route(kind, submit=False))
            assert response.status_code == (404 if state == "missing" else 202)
    after = {str(path): path.read_bytes() for path in settings.work_dir.rglob("*.jsonl")}
    assert before == after


def test_review_get_reads_one_snapshot_and_missing_artifacts_do_not_publish(env, monkeypatch):
    client, store, _ = env
    original = seed(env)
    get, calls = store.get, []
    def counted(task_id):
        calls.append(task_id)
        return get(task_id)
    monkeypatch.setattr(store, "get", counted)
    assert client.get(route("privacy", submit=False)).status_code == 200
    assert calls == ["reviewed"]
    Path(original.data["artifact_paths"]["privacy_review_tasks"]).unlink()
    assert client.post(route("privacy"), json=[decision("privacy")]).status_code == 404
    assert get("reviewed").data == original.data


def test_killed_review_writer_keeps_previous_artifacts_and_releases_lock(env):
    client, store, _ = env
    original = seed(env)
    original_bytes = artifact_bytes(original.data)
    script = """
import sys
from fastapi.testclient import TestClient
from text import api_server as server
write = server.write_jsonl
def stop_after_first_file(rows, path):
    write(rows, path)
    print('review-file-written', flush=True)
    sys.stdin.read(1)
server.write_jsonl = stop_after_first_file
with TestClient(server.app) as client:
    client.post('/api/v1/privacy/review/tasks/reviewed/decisions',
                json=[{'review_task_id': 'privacy-1', 'review_decision': 'false_positive'}])
"""
    process = subprocess.Popen([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[2],
        text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            ready = pool.submit(process.stdout.readline)
            assert ready.result(10).strip() == "review-file-written"
            assert client.post(route("content_safety"), json=[]).status_code == 409
        finally:
            process.kill()
            process.communicate(timeout=10)
    assert store.get("reviewed").data == original.data
    assert artifact_bytes(original.data) == original_bytes
    assert client.post(route("privacy"), json=[decision("privacy")]).status_code == 200
