"""图片层不再绕过文本合规自行召回姓名。"""
import pytest
from picture.domain.models import BBox, OCRLayoutResult, OCRTextBlock
from picture.providers.text_compliance import _extract_findings

@pytest.mark.parametrize("text", ["张芳\n联系电话13800138000", "川味当家\n订餐电话8216692\n易县分店"])
def test_clean_text_verdict_is_not_overridden_by_picture_name_recall(text):
    ocr=OCRLayoutResult(text_blocks=[OCRTextBlock(text=text,bbox=BBox(x=0,y=0,w=760,h=939))])
    assert _extract_findings({"findings":[]},ocr)==[]

def test_text_engine_name_verdict_uses_original_measured_instance():
    ocr=OCRLayoutResult(text_blocks=[OCRTextBlock(text="张芳",bbox=BBox(x=303,y=700,w=60,h=30))])
    results=_extract_findings({"findings":[{"finding_type":"privacy","risk_type":"person_name","text":"张芳","start":0,"end":2,"confidence":.9}]},ocr)
    assert len(results)==1
    assert results[0].region.bbox == ocr.text_blocks[0].bbox
    assert results[0].metadata["ocr_hit_fragments"][0]["text"] == "张芳"
