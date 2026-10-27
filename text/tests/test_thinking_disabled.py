"""关闭 Qwen3.x 思考模式及端点不支持时自动回退的测试。"""
from __future__ import annotations

import asyncio

import httpx
import pytest

from ops import qwen35_video_adapter as video_adapter
from text import api_clients
from text.api_clients import ProviderConfig, post_chat_completion, with_thinking_disabled
from text.config.settings import Settings


def _provider(mode: str = "local_model") -> ProviderConfig:
    return ProviderConfig(
        mode=mode,
        base_url="http://local.test/v1",
        api_key="",
        model="Qwen/Qwen3.5-9B",
        timeout_seconds=5,
        temperature=0.0,
        max_chars=1000,
        max_tokens=256,
        source_tool_prefix="local_model",
    )


class _Response:
    def __init__(self, status_code: int = 200, content: str = '{"ok": true}') -> None:
        self.status_code = status_code
        self._content = content

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("error", request=None, response=None)  # type: ignore[arg-type]

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


@pytest.fixture(autouse=True)
def _reset_unsupported_cache():
    api_clients._THINKING_KWARGS_UNSUPPORTED.clear()
    yield
    api_clients._THINKING_KWARGS_UNSUPPORTED.clear()


def test_local_model_requests_disable_thinking():
    payload = with_thinking_disabled({"model": "m"}, _provider(), Settings(), "http://local.test/v1/chat/completions")
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}


def test_api_mode_and_setting_off_leave_payload_unchanged():
    url = "http://local.test/v1/chat/completions"
    assert "chat_template_kwargs" not in with_thinking_disabled({"model": "m"}, _provider("api"), Settings(), url)
    assert "chat_template_kwargs" not in with_thinking_disabled(
        {"model": "m"}, _provider(), Settings(local_compliance_disable_thinking=False), url
    )


def test_rejected_template_kwargs_falls_back_and_is_remembered(monkeypatch):
    url = "http://strict-gateway.test/v1/chat/completions"
    sent: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        sent.append(json)
        return _Response(422) if "chat_template_kwargs" in json else _Response(200)

    monkeypatch.setattr("httpx.post", fake_post)

    first = post_chat_completion(url, headers={}, payload={"model": "m"}, timeout=5, provider=_provider(), settings=Settings())
    second = post_chat_completion(url, headers={}, payload={"model": "m"}, timeout=5, provider=_provider(), settings=Settings())

    assert first.status_code == 200 and second.status_code == 200
    assert ["chat_template_kwargs" in item for item in sent] == [True, False, False]


def test_unrelated_400_is_not_cached_as_unsupported(monkeypatch):
    url = "http://local.test/v1/chat/completions"
    monkeypatch.setattr("httpx.post", lambda url, headers=None, json=None, timeout=None: _Response(400))

    response = post_chat_completion(url, headers={}, payload={"model": "m"}, timeout=5, provider=_provider(), settings=Settings())

    assert response.status_code == 400
    assert url not in api_clients._THINKING_KWARGS_UNSUPPORTED


def test_video_adapter_disables_thinking_and_falls_back(monkeypatch):
    sent: list[dict] = []

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, headers=None, json=None):
            sent.append(json)
            if "chat_template_kwargs" in json:
                return _Response(400)
            return _Response(200, '{"events": []}')

    monkeypatch.setattr(httpx, "AsyncClient", lambda timeout: FakeClient())
    monkeypatch.setattr(video_adapter, "DISABLE_THINKING", True)
    monkeypatch.setattr(video_adapter, "_thinking_kwargs_supported", True)
    request = {"task": "video", "frames": [{"frame_id": "f1", "pts_ms": 0, "image_base64": "aGVsbG8="}]}

    asyncio.run(video_adapter.action_recognition(request))
    asyncio.run(video_adapter.action_recognition(request))

    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert ["chat_template_kwargs" in item for item in sent] == [True, False, False]
