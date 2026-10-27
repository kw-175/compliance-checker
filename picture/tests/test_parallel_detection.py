"""视觉步骤与 OCR 并行、违规项并行定位的回归测试（不依赖真实模型）。"""
from __future__ import annotations

import threading
from pathlib import Path

import pytest
from PIL import Image

from picture.application.orchestrator import PictureComplianceOrchestrator
from picture.domain.models import OCRLayoutResult, PictureJob, PictureModerationResult, SourceSpec
from picture.domain.policy import ConfigurablePolicyEngine
from picture.infra.config import PictureSettings
from picture.infra.repository import InMemoryJobRepository
from picture.infra.storage import LocalFileStorageBackend
from picture.providers.pii.mock import MockPIIDetector
from picture.providers.preprocess import DefaultPreprocessor
from picture.providers.redaction.opencv_redactor import OpenCVRedactor
from picture.providers.router import HeuristicRouter
from picture.providers.safety import qwen_sam3_fusion
from picture.providers.segmentation.mock import MockSegmentationProvider
from picture.providers.vision.mock import MockVisionDetector

_WAIT_SECONDS = 5.0


class _OcrWaitsForVisualSafety:
    """OCR 在视觉安全步骤开始之前不返回；串行实现下会等到超时。"""

    name = "ocr-waits-for-visual"

    def __init__(self, visual_started: threading.Event) -> None:
        self._visual_started = visual_started
        self.saw_visual_running = False

    def analyze(self, image_path: str, use_ocr_for_image_block: bool | None = None) -> OCRLayoutResult:
        self.saw_visual_running = self._visual_started.wait(_WAIT_SECONDS)
        return OCRLayoutResult(full_text="", engine_name=self.name)


class _SignallingSafety:
    name = "signalling-safety"

    def __init__(self, visual_started: threading.Event) -> None:
        self._visual_started = visual_started

    def moderate(self, image_path: str) -> PictureModerationResult:
        self._visual_started.set()
        return PictureModerationResult(is_safe=True, provider=self.name)


class _FailingOcr:
    name = "failing-ocr"

    def analyze(self, image_path: str, use_ocr_for_image_block: bool | None = None) -> OCRLayoutResult:
        raise RuntimeError("ocr backend down")


def _orchestrator(tmp_path: Path, ocr, safety) -> PictureComplianceOrchestrator:
    settings = PictureSettings(
        work_dir=tmp_path / "work",
        storage_base_path=tmp_path / "storage",
        policy_config_dir=Path(__file__).resolve().parent.parent / "configs",
    )
    return PictureComplianceOrchestrator(
        router=HeuristicRouter(),
        preprocessor=DefaultPreprocessor(),
        ocr_provider=ocr,
        pii_detector=MockPIIDetector(),
        safety_moderator=safety,
        vision_detector=MockVisionDetector(),
        segmentation_provider=MockSegmentationProvider(),
        redactor=OpenCVRedactor(),
        policy_engine=ConfigurablePolicyEngine(settings.policy_config_dir),
        storage=LocalFileStorageBackend(settings.storage_base_path),
        repository=InMemoryJobRepository(),
        settings=settings,
    )


def _job(tmp_path: Path) -> PictureJob:
    image_path = tmp_path / "input.png"
    Image.new("RGB", (64, 48), "white").save(image_path)
    return PictureJob(
        tenant_id="test-tenant",
        source=SourceSpec(uri=str(image_path), mime_type="image/png"),
        profile="default_cn_enterprise",
        options={
            "enable_visual_safety_detection": True,
            "enable_visual_sensitive_object_detection": False,
            "enable_text_privacy_detection": False,
            "enable_text_content_detection": False,
        },
    )


def test_visual_safety_runs_concurrently_with_ocr(tmp_path):
    visual_started = threading.Event()
    ocr = _OcrWaitsForVisualSafety(visual_started)
    orchestrator = _orchestrator(tmp_path, ocr, _SignallingSafety(visual_started))

    job = orchestrator.execute(_job(tmp_path))

    assert ocr.saw_visual_running, "visual safety did not start until OCR finished"
    assert "ocr_layout" in job.step_latencies
    assert "visual_safety" in job.step_latencies
    assert job.moderation_result is not None and job.moderation_result.provider == "signalling-safety"


def test_ocr_failure_does_not_wait_for_visual_steps(tmp_path):
    release = threading.Event()

    class _SlowSafety:
        name = "slow-safety"

        def moderate(self, image_path: str) -> PictureModerationResult:
            release.wait(_WAIT_SECONDS)
            return PictureModerationResult(is_safe=True, provider=self.name)

    orchestrator = _orchestrator(tmp_path, _FailingOcr(), _SlowSafety())
    finished = threading.Event()
    result: dict[str, PictureJob] = {}

    def _run() -> None:
        result["job"] = orchestrator.execute(_job(tmp_path))
        finished.set()

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    try:
        assert finished.wait(_WAIT_SECONDS / 2), "execute() blocked on in-flight visual step after OCR failure"
    finally:
        release.set()
        worker.join(_WAIT_SECONDS)
    assert "ocr backend down" in str(result["job"].error or "")


def test_violation_localization_runs_in_parallel_and_preserves_order(monkeypatch, tmp_path):
    image_path = tmp_path / "unsafe.png"
    Image.new("RGB", (64, 64), "white").save(image_path)
    violations = [{"category": f"v{index}"} for index in range(3)]
    barrier = threading.Barrier(len(violations), timeout=_WAIT_SECONDS)

    def _fake_localize(sam3, qwen, path, raw_violation, default_threshold, width, height):
        barrier.wait()  # 串行实现下第一个调用会在此超时
        name = raw_violation["category"]
        return [{"id": f"sel-{name}"}], [{"id": f"rej-{name}"}], [{"id": f"rev-{name}"}]

    monkeypatch.setattr(qwen_sam3_fusion, "_localize_violation", _fake_localize)
    monkeypatch.setattr(qwen_sam3_fusion, "_VIOLATION_LOCALIZATION_WORKERS", 3)

    selected, rejected, reviewed = qwen_sam3_fusion._run_violation_localization(
        sam3=None, qwen=None, image_path=str(image_path), violations=violations, default_threshold=0.3
    )

    assert [item["id"] for item in selected] == ["sel-v0", "sel-v1", "sel-v2"]
    assert [item["id"] for item in rejected] == ["rej-v0", "rej-v1", "rej-v2"]
    assert [item["id"] for item in reviewed] == ["rev-v0", "rev-v1", "rev-v2"]


def test_violation_localization_single_worker_is_serial(monkeypatch, tmp_path):
    image_path = tmp_path / "unsafe.png"
    Image.new("RGB", (64, 64), "white").save(image_path)
    seen_threads: set[int] = set()

    def _fake_localize(sam3, qwen, path, raw_violation, default_threshold, width, height):
        seen_threads.add(threading.get_ident())
        return [], [], [{"id": raw_violation["category"]}]

    monkeypatch.setattr(qwen_sam3_fusion, "_localize_violation", _fake_localize)
    monkeypatch.setattr(qwen_sam3_fusion, "_VIOLATION_LOCALIZATION_WORKERS", 1)

    _, _, reviewed = qwen_sam3_fusion._run_violation_localization(
        None, None, str(image_path), [{"category": "a"}, {"category": "b"}], 0.3
    )

    assert [item["id"] for item in reviewed] == ["a", "b"]
    assert seen_threads == {threading.get_ident()}


def test_violation_localization_empty_input():
    assert qwen_sam3_fusion._run_violation_localization(None, None, "/nonexistent.png", [], 0.3) == ([], [], [])


@pytest.mark.parametrize("quality", [90, 92])
def test_save_crop_atomically_leaves_no_temp_files(tmp_path, quality):
    crop_path = tmp_path / "safety_crops" / "crop.jpg"
    crop_path.parent.mkdir()
    qwen_sam3_fusion._save_crop_atomically(Image.new("RGB", (8, 8), "red"), crop_path, quality=quality)

    assert crop_path.is_file()
    assert [item.name for item in crop_path.parent.iterdir()] == ["crop.jpg"]
