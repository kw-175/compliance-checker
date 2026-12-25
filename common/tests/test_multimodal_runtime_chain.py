"""Four real loopback HTTP APIs and child clients, with synthetic media/model stages.

No production listeners or model services are used. This validates scheduling and
contracts, not media decoding, model accuracy, frontend rendering or throughput.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import importlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

import httpx
from PIL import Image
import pytest
import uvicorn

from audio import server as audio_server
from audio.config.settings import Settings as AudioSettings
from audio.text_api_bridge import AudioTextApiBridgeExecutor
from common.contracts import ComplianceOutput
from common.task_runtime import TaskRuntime
from picture.api import routes as picture_routes, task_runtime as picture_runtime
from picture.domain.enums import DecisionType, FindingType, JobStatus
from picture.domain.models import BBox, PictureFinding, PicturePolicyResult, RegionMask
from picture.infra.config import PictureSettings
from picture.providers.text_compliance import _run_text_api as picture_text_call
from text import api_server as text_server
from text.config.settings import Settings as TextSettings
from text.jsonl_utils import write_jsonl
from video import server as video_server
from video.application.picture_api_client import PictureApiConfig
from video.application.services import analyze_frames
from video.config.settings import Settings as VideoSettings
from video.domain.enums import VideoJobStatus
from video.domain.models import FrameReference, VideoAsset, VideoJob

picture_server = importlib.import_module("picture.api.app")
MODULES = {"text": text_server, "audio": audio_server, "picture": picture_server, "video": video_server}


def wait_for(check, *, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(.02)
    pytest.fail("Offline HTTP chain did not settle within its test deadline")


class ObservedApp:
    def __init__(self, app, name, requests, rejected):
        self.app, self.name, self.requests, self.rejected = app, name, requests, rejected

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        body = bytearray()
        async def observed_receive():
            message = await receive()
            body.extend(message.get("body", b""))
            return message
        async def observed_send(message):
            if message["type"] == "http.response.start":
                self.requests.append((self.name, scope["method"], scope["path"], message["status"], bytes(body)))
                if message["status"] == 429:
                    self.rejected[self.name].set()
            await send(message)
        await self.app(scope, observed_receive, observed_send)


@pytest.mark.parametrize("child_failure", [False, True])
def test_actual_http_chain_backpressure_lineage_and_restart(monkeypatch, tmp_path, child_failure):
    gate, entered = threading.Event(), threading.Event()
    requests, text_calls = [], []
    rejected = {name: threading.Event() for name in MODULES}
    monkeypatch.setenv("COMPLIANCE_TASK_DB", str(tmp_path / "tasks.sqlite3"))
    for name, module in MODULES.items():
        monkeypatch.setenv(f"COMPLIANCE_TASK_{name.upper()}_CONCURRENCY", "1")
        monkeypatch.setenv(f"COMPLIANCE_TASK_{name.upper()}_CAPACITY", "1")
        monkeypatch.setattr(module, "TaskRuntime", lambda store, handler: TaskRuntime(store, handler, poll_seconds=.01))
    frame = tmp_path / "frame.png"
    Image.new("RGB", (100, 100), "white").save(frame)
    package = tmp_path / "transcript.jsonl"
    write_jsonl([{"text": "synthetic ordinary input"}], package)
    urls, sockets, servers, threads = {}, {}, {}, {}

    # Reserve ephemeral ports; never bind to configured production ports.
    with ExitStack() as cleanup:
        for name in MODULES:
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            sockets[name] = sock
            cleanup.callback(sock.close)
            urls[name] = f"http://127.0.0.1:{sock.getsockname()[1]}"
        text_settings = TextSettings(_env_file=None, work_dir=tmp_path / "text")
        audio_settings = AudioSettings(_env_file=None, work_dir=tmp_path / "audio", audio_execution_route="api",
            text_api_base_url=urls["text"], text_api_task_timeout_seconds=20)
        picture_settings = PictureSettings(_env_file=None, work_dir=tmp_path / "picture",
            storage_base_path=tmp_path / "storage", ocr_provider="mock", pii_provider="mock",
            safety_provider="mock", vision_provider="mock", segmentation_provider="mock", text_compliance_provider="none")
        video_settings = VideoSettings(_env_file=None, work_dir=tmp_path / "video", storage_base_path=tmp_path / "video-storage")
        monkeypatch.setattr(text_server, "get_settings", lambda: text_settings)
        monkeypatch.setattr(audio_server, "get_settings", lambda: audio_settings)
        monkeypatch.setattr(picture_runtime, "get_settings", lambda: picture_settings)
        monkeypatch.setattr(picture_routes, "get_settings", lambda: picture_settings)
        monkeypatch.setattr(video_server, "get_settings", lambda: video_settings)

        class TextPipeline:
            def __init__(self, *, settings, run_id):
                self.settings, self.run_id = settings, run_id

            def execute(self, paths, *, profile):
                text_calls.append(self.run_id)
                if len(text_calls) == 1:
                    entered.set()
                    assert gate.wait(15), "root text gate not released"
                elif child_failure:
                    raise RuntimeError("synthetic model stage failed")
                artifacts = {}
                for kind in ("privacy", "content_safety"):
                    path = self.settings.work_dir / self.run_id / f"{kind}_final_decisions.jsonl"
                    write_jsonl([], path)
                    artifacts[f"{kind}_final_decisions"] = str(path)
                return ComplianceOutput(pipeline_run_id=self.run_id, legacy_decision={"documents": []},
                    metadata={"artifact_paths": artifacts})

        class AudioExecutor(AudioTextApiBridgeExecutor):
            def execute(self, paths, *, operator_id, dataset_name, config_overrides):
                # Replace ASR/media preprocessing only; use the actual text child client.
                result = self._run_text_api(package, operator_id, dataset_name, config_overrides)
                return {"decision": "allow", "findings": [], "text_task_id": result["remote_task_id"]}

        class PictureOrchestrator:
            def __init__(self, settings, repository):
                self.repo = repository

            def execute(self, job):
                job.status = JobStatus.DETECTING
                self.repo.save_job(job)
                result = picture_text_call(package, profile="full", base_url=urls["text"],
                    timeout_seconds=20, poll_interval_seconds=.05, parent_task_id=job.job_id,
                    config_overrides={"_runtime_root_task_id": job.options.get("root_task_id") or job.job_id})
                job.findings = [PictureFinding(finding_type=FindingType.TEXT_PII, category="phone_number", label="synthetic",
                    score=.9, text_span="13900001234", region=RegionMask(bbox=BBox(x=1, y=2, w=10, h=12)),
                    metadata={"text_task_id": result["remote_task_id"]})]
                job.policy_result = PicturePolicyResult(decision=DecisionType.PASS_REDACTED)
                job.status = JobStatus.DONE
                return job

        class VideoPipeline:
            def __init__(self, *, settings):
                self.settings = settings

            def execute(self, **kwargs):
                options = kwargs["options"]
                config = PictureApiConfig(base_url=urls["picture"], task_timeout_seconds=20, poll_interval_seconds=.05)
                sample = FrameReference(frame_index=0, pts_ms=0, image_uri=str(frame))
                inline_audio = AudioExecutor(audio_settings, self.run_id + "_audio_bridge", self.output_dir)
                # Synthetic media branches, actual HTTP clients. Inline audio never
                # calls the audio task API; its text parent is the real video task.
                with ThreadPoolExecutor(max_workers=2) as pool:
                    frame_job = pool.submit(analyze_frames, [sample], tenant_id="tenant", profile="default",
                        options=options, picture_api_config=config)
                    audio_job = pool.submit(inline_audio.execute, [str(package)], operator_id="CMP_008",
                        dataset_name="inline-video", config_overrides=options)
                    [picture] = frame_job.result()
                    audio = audio_job.result()
                return VideoJob(status=VideoJobStatus.DONE, options=options,
                    asset=VideoAsset(original_uri=kwargs["input_path"], metadata={"picture_job_id": picture.job_id,
                        "inline_text_task_id": audio["text_task_id"], "frame_text_task_id": picture.findings[0].metadata["text_task_id"]}))

        monkeypatch.setattr(text_server, "APICompliancePipeline", TextPipeline)
        monkeypatch.setattr(audio_server, "AudioTextApiBridgeExecutor", AudioExecutor)
        monkeypatch.setattr(picture_runtime, "create_orchestrator", PictureOrchestrator)
        monkeypatch.setattr(video_server, "VideoCompliancePipeline", VideoPipeline)
        for name, module in MODULES.items():
            observed = ObservedApp(module.app, name, requests, rejected)
            server = uvicorn.Server(uvicorn.Config(observed, log_config=None, access_log=False, ws="none", lifespan="on"))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [sockets[name]]}, daemon=True)
            servers[name], threads[name] = server, thread
            thread.start()
        try:
            wait_for(lambda: all(server.started for server in servers.values()), timeout=10)
            with httpx.Client(timeout=5, trust_env=False) as client:
                payloads = {
                    "text": {"package_paths": [str(package)], "idempotency_key": "direct-text"},
                    "picture": {"source": {"uri": str(frame)}, "options": {"idempotency_key": "direct-picture"}},
                    "audio": {"input_paths": [str(package)], "idempotency_key": "direct-audio", "operator_id": "CMP_008"},
                    "video": {"input_path": str(frame), "idempotency_key": "direct-video"}}
                ids = {}
                def submit(name):
                    path = "/v1/picture/jobs" if name == "picture" else "/api/v1/check"
                    response = client.post(urls[name] + path, json=payloads[name])
                    assert response.status_code in {200, 201}, response.text
                    return response.json()["job_id" if name == "picture" else "task_id"]
                ids["text"] = submit("text")
                assert entered.wait(5)
                ids["picture"] = submit("picture")
                assert rejected["text"].wait(5)  # Real text capacity=1 rejects OCR child.
                ids["audio"] = submit("audio")
                ids["video"] = submit("video")
                assert rejected["picture"].wait(5)  # Video frame waits for occupied picture slot.
                for name, module in MODULES.items():
                    assert module.app.state.task_runtime.store.counts()["running"] == 1
                gate.set()
                def settled():
                    return all(module.app.state.task_runtime.store.counts()["running"] == 0 and
                        module.app.state.task_runtime.store.counts()["queued"] == 0 for module in MODULES.values())
                wait_for(settled)
                for name in MODULES:
                    assert submit(name) == ids[name]  # Terminal roots never replay on duplicate.
                stores = {name: module.app.state.task_runtime.store for name, module in MODULES.items()}
                for name, store in stores.items():
                    expected = "failed" if child_failure and name != "text" else "completed"
                    assert store.get(ids[name]).state == expected
                assert len(text_calls) == len(set(text_calls)) == 5
                assert len(stores["audio"].summaries()) == len(stores["video"].summaries()) == 1
                pictures = [stores["picture"].get(row["task_id"]) for row in stores["picture"].summaries()]
                assert len(pictures) == 2
                frame_record = next(record for record in pictures if record.task_id != ids["picture"])
                assert frame_record.parent_task_id == frame_record.root_task_id == ids["video"]
                texts = [stores["text"].get(row["task_id"]) for row in stores["text"].summaries()]
                assert {(record.parent_task_id, record.root_task_id) for record in texts if record.task_id != ids["text"]} == {
                    (ids["picture"], ids["picture"]), (ids["audio"], ids["audio"]),
                    (ids["video"], ids["video"]), (frame_record.task_id, ids["video"])}
                # All real admission retries preserve exact payload bytes per key.
                payload_by_key = {}
                for name, method, path, status, body in requests:
                    if method != "POST":
                        continue
                    payload = json.loads(body)
                    key = payload.get("idempotency_key") or payload.get("options", {}).get("idempotency_key")
                    assert key
                    assert payload_by_key.setdefault((name, key), body) == body
                expected_responses = {}
                for name in MODULES:
                    path = f"/v1/picture/jobs/{ids[name]}/result" if name == "picture" else f"/api/v1/result/{ids[name]}"
                    response = client.get(urls[name] + path)
                    assert response.status_code == (500 if child_failure and name != "text" else 200), response.text
                    expected_responses[name] = [response.status_code, response.json()]
        finally:
            gate.set()
            for name in ("video", "audio", "picture", "text"):
                servers[name].should_exit = True
                threads[name].join(10)
                assert not threads[name].is_alive(), f"Isolated {name} HTTP server did not stop"
    # Brand new interpreter, no inference patches or Python task history.
    script = """
import importlib, json, sys
from contextlib import ExitStack
from fastapi.testclient import TestClient
ids = json.loads(sys.argv[1])
modules = {'text': 'text.api_server', 'audio': 'audio.server', 'picture': 'picture.api.app', 'video': 'video.server'}
responses = {}
with ExitStack() as stack:
    for name, module in modules.items():
        client = stack.enter_context(TestClient(importlib.import_module(module).app))
        path = '/v1/picture/jobs/' + ids[name] + '/result' if name == 'picture' else '/api/v1/result/' + ids[name]
        response = client.get(path)
        responses[name] = [response.status_code, response.json()]
print('RESULT:' + json.dumps(responses))
"""
    process = subprocess.run([sys.executable, "-c", script, json.dumps(ids)], cwd=Path(__file__).resolve().parents[2],
        text=True, capture_output=True, timeout=30, check=True)
    actual = json.loads(next(line[7:] for line in process.stdout.splitlines() if line.startswith("RESULT:")))
    assert actual == expected_responses
