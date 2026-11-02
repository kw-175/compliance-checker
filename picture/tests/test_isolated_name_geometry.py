import pytest
from picture.domain.models import BBox, OCRLayoutResult, OCRTextBlock
from picture.providers.text_compliance import _isolated_ocr_name_findings


def make(text, spots=()):
    return OCRLayoutResult(full_text=text,text_blocks=[OCRTextBlock(text=text,bbox=BBox(x=0,y=0,w=760,h=939),confidence=.9)],metadata={"image_width":1000,"image_height":1000,"text_instances":list(spots)})


def spot(text,x=500,y=700):
    return {"text":text,"bbox":{"x":x,"y":y,"w":60,"h":30},"confidence":.9,"source":"paddleocr_spotting_rec_poly","polygon":{"points":[[x,y],[x+60,y],[x+60,y+30],[x,y+30]]}}


def test_isolated_name_uses_true_spot_not_equal_height_line():
    result=_isolated_ocr_name_findings(make("张芳\n联系电话13800138000",[spot("张芳")]))
    assert len(result)==1 and result[0].region is not None
    assert result[0].region.bbox.y > 650
    assert result[0].region.polygon is not None


@pytest.mark.parametrize("spots", [[],[spot("张芳",10,10),spot("张芳",500,700)]])
def test_missing_or_ambiguous_spot_retains_risk_without_fake_mask(spots):
    result=_isolated_ocr_name_findings(make("张芳\n联系电话13800138000",spots))
    assert len(result)==1
    assert result[0].region is None
    assert result[0].metadata["requires_manual_region_review"] is True
    assert result[0].metadata["privacy_action"] != "mask"


@pytest.mark.parametrize("text", ["湘味人家\n订餐电话8216692\n北城分店", "南湖分店\n联系电话13800138000", "江南酒楼\n电话8216692"])
def test_merchant_name_and_branch_not_recalled_as_person(text):
    assert _isolated_ocr_name_findings(make(text)) == []


def test_person_name_and_contact_recall_survives():
    result=_isolated_ocr_name_findings(make("张芳\n联系电话13800138000",[spot("张芳")]))
    assert result[0].category == "person_name"
