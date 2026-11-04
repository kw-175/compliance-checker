"""Startup defaults are checked in this checkout, not the running deployment."""
import json
from pathlib import Path


def test_picture_startup_defaults_visual_safety_to_qwen_sam3_fusion():
    root=Path(__file__).resolve().parents[2]
    config=json.loads((root/'scripts/compliance_stack_config.json').read_text())
    picture=config['services']['picture']['env']
    assert picture['PICTURE_SAFETY_PROVIDER']=='qwen_sam3_safety_fusion'
    assert picture['PICTURE_OCR_FINEBOX_ENABLED']=='true'
    assert 'finebox' in config['profiles']['picture']
    assert '--profile picture' in (root/'scripts/start_picture_local_stack.sh').read_text()
