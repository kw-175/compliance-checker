import json
from pathlib import Path


def test_video_stack_starts_local_qwen_video_adapter():
    root=Path(__file__).resolve().parents[2]
    config=json.loads((root/'scripts/compliance_stack_config.json').read_text())
    adapter=config['services']['video-adapter']
    assert adapter['port']==8219 and adapter['module']=='ops.qwen35_video_adapter:app'
    env=config['services']['video']['env']
    assert env['VIDEO_CLIP_MODERATION_BASE_URL']=='http://127.0.0.1:8219'
    assert env['VIDEO_CLIP_MODERATION_MAX_FRAMES']=='4'
    assert 'video-adapter' in config['profiles']['video']
    assert config['external_qwen']['health_url']=='http://127.0.0.1:8200/health'
    assert 8200 in config['protected_ports']
    assert '--profile video' in (root/'scripts/start_video_compliance_stack.sh').read_text()
