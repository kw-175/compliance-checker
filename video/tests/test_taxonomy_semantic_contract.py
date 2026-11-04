from video.domain.taxonomy import map_moderation_category
from picture.domain.models import PictureModerationResult
from picture.domain.enums import SafetyCategory

def test_taxonomy_ignores_config_and_prompt_violence_words():
    result=PictureModerationResult(is_safe=False,categories=[SafetyCategory.OTHER_NSFW],metadata={'selected_labels':['violent'],'options':{'labels':['violent']},'prompt':'detect violent','category_details':{'other_nsfw':{'object_name_zh':'裸露上身'}}})
    assert map_moderation_category(result)=='content.other_nsfw'


def test_taxonomy_retains_semantic_fight_detail():
    result=PictureModerationResult(is_safe=False,categories=[SafetyCategory.DANGEROUS],metadata={'category_details':{'dangerous':{'risk_subtype_zh':'肢体冲突/暴力行为','object_name_zh':'多人肢体冲突'}}})
    assert map_moderation_category(result)=='content.graphic_violence'
