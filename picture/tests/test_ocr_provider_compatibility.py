import pytest

from picture.application.services import run_ocr_layout
from picture.domain.models import OCRLayoutResult


@pytest.mark.parametrize("option", [None, False, True])
def test_legacy_provider_keeps_base_contract(option):
    class Legacy:
        def analyze(self, image_path):
            assert image_path == "sample.png"
            return OCRLayoutResult(full_text="可读文字")

    assert run_ocr_layout(Legacy(), "sample.png", use_ocr_for_image_block=option).full_text == "可读文字"


@pytest.mark.parametrize("option", [None, False, True])
def test_capable_provider_receives_exact_option(option):
    class Capable:
        def analyze(self, image_path, *, use_ocr_for_image_block=None):
            assert use_ocr_for_image_block is option
            return OCRLayoutResult(full_text="图片块文字")

    assert run_ocr_layout(Capable(), "sample.png", use_ocr_for_image_block=option).full_text == "图片块文字"


def test_provider_internal_type_error_is_not_retried():
    calls = []

    class Broken:
        def analyze(self, image_path, **kwargs):
            calls.append(kwargs)
            raise TypeError("provider processing error")

    with pytest.raises(TypeError, match="provider processing error"):
        run_ocr_layout(Broken(), "sample.png", use_ocr_for_image_block=True)
    assert calls == [{"use_ocr_for_image_block": True}]
