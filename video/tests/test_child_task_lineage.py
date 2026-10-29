"""Root/parent IDs follow the actual inline-audio and picture/OCR execution graph."""
from types import SimpleNamespace

from audio.config.settings import Settings as AudioSettings
from audio.models.schemas import Decision as AudioDecision
from audio.text_api_bridge import AudioTextApiBridgeExecutor
from common import task_client
from picture.application import orchestrator as picture_orchestrator
from picture.application.use_cases import create_orchestrator
from picture.domain.models import PictureJob, SourceSpec
from picture.infra.config import PictureSettings
from picture.infra.repository import InMemoryJobRepository
from picture.providers.text_compliance import _text_payload_cache_key
from video import pipeline as video_pipeline
from video.application.media_observation import MediaObservation
from video.config.settings import Settings
from video.pipeline import VideoCompliancePipeline


def test_video_inline_audio_passes_real_root_and_parent_to_text(monkeypatch, tmp_path):
    source = tmp_path / "audio.wav"
    source.write_bytes(b"synthetic")
    text = tmp_path / "cleaned.jsonl"
    text.write_text('{"text":"synthetic"}\n')
    captured = []
    monkeypatch.setattr(task_client, "run_remote_task", lambda client, **kwargs: captured.append(kwargs["payload"]) or {})
    monkeypatch.setattr(video_pipeline, "resolve_sidecar_audio", lambda *args, **kwargs: str(source))
    def sidecar(audio_path, work_dir, config_overrides=None):
        assert config_overrides["_runtime_parent_task_id"] == "video-1"
        executor = AudioTextApiBridgeExecutor(AudioSettings(_env_file=None, text_api_base_url="http://unused"), "audio_audio_bridge", work_dir)
        executor._run_text_api(text, "CMP_008", "dataset", config_overrides)
        return AudioDecision.ALLOW, work_dir, None
    monkeypatch.setattr(video_pipeline, "run_audio_sidecar", sidecar)
    pipeline = VideoCompliancePipeline(Settings(_env_file=None, work_dir=tmp_path))
    pipeline.run_id = "video-1"
    branch = pipeline._run_audio_branch(str(source), "frame_directory", {"_runtime_root_task_id": "root-1"},
        SimpleNamespace(audio_config_overrides=lambda: {}), "dataset", MediaObservation())
    assert branch.status == "completed"
    assert captured[0]["parent_task_id"] == "video-1"
    assert captured[0]["root_task_id"] == "root-1"


def test_picture_to_text_preserves_root_and_scopes_cache(monkeypatch, tmp_path):
    settings = PictureSettings(work_dir=tmp_path / "work", storage_base_path=tmp_path / "storage",
        ocr_provider="mock", pii_provider="mock", safety_provider="mock", vision_provider="mock",
        segmentation_provider="mock", text_compliance_provider="none")
    orchestrator = create_orchestrator(settings=settings, repository=InMemoryJobRepository())
    calls = []
    monkeypatch.setattr(picture_orchestrator, "run_text_pipeline_for_ocr", lambda *args, **kwargs: calls.append(kwargs) or [])
    for job_id, root in [("frame-1", "video-1"), ("frame-2", "video-1"), ("frame-3", "video-2")]:
        job = PictureJob(job_id=job_id, source=SourceSpec(uri="unused.png"), options={"root_task_id": root})
        orchestrator._run_ocr_text_compliance_step(job, object(), tmp_path)
    assert [call["run_id"] for call in calls] == ["frame-1", "frame-2", "frame-3"]
    assert [call["config_overrides"]["_runtime_root_task_id"] for call in calls] == ["video-1", "video-1", "video-2"]
    keys = [_text_payload_cache_key("same text", "full", call["config_overrides"]) for call in calls]
    assert keys[0] == keys[1] and keys[0] != keys[2]
