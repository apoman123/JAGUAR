"""VLM namer unit tests (stdlib-mocked HTTP — no network in tests)."""

from __future__ import annotations

import json
import urllib.error

import numpy as np
import pytest

from jaguar.data.vlm_namer import (
    OpenAICompatibleVlmNamer,
    VlmNamerError,
    build_vlm_namer_from_cfg,
)


class _FakeResp:
    """Context-manager stand-in for urlopen's response."""

    def __init__(self, body: dict) -> None:
        self._b = json.dumps(body).encode()

    def read(self) -> bytes:
        return self._b

    def __enter__(self) -> "_FakeResp":
        return self

    def __exit__(self, *args: object) -> bool:
        return False


def _ok_body(text: object) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


class _Cfg:
    def __init__(self, values: dict) -> None:
        self._v = values

    def get(self, key, default=None):
        return self._v.get(key, default)


def _frames() -> list:
    return [np.zeros((3, 8, 8), np.uint8) for _ in range(3)]


def test_name_segment_parses_and_sanitizes(monkeypatch):
    """Payload shape + response sanitization (quotes stripped)."""
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(json.loads(req.data.decode()))
        return _FakeResp(_ok_body('  "Open the drawer."  '))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    namer = OpenAICompatibleVlmNamer("http://x/v1", "qwen4")
    text = namer.name_segment(
        _frames(),
        instruction="Open the top drawer.",
        trajectory_id="ep000000",
        start=0,
        end=10,
        segment_index=0,
    )
    assert text == "Open the drawer."
    assert len(calls) == 1
    payload = calls[0]
    assert payload["model"] == "qwen4"
    assert payload["temperature"] == 0.0
    assert payload["reasoning_effort"] == "none"
    content = payload["messages"][1]["content"]
    assert content[0]["type"] == "image_url"
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "Open the top drawer." in content[-1]["text"]


def test_null_content_raises(monkeypatch):
    """content=None（reasoning 吃光 token 預算）→ VlmNamerError。"""
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=None: _FakeResp(_ok_body(None)),
    )
    namer = OpenAICompatibleVlmNamer("http://x/v1", "qwen4", retries=0)
    with pytest.raises(VlmNamerError):
        namer.name_segment(_frames(), instruction="x")


def test_retries_then_success(monkeypatch):
    """URLError 兩次後成功 → 回傳文字、總共 3 次嘗試。"""
    attempts = []

    def flaky(req, timeout=None):
        attempts.append(1)
        if len(attempts) < 3:
            raise urllib.error.URLError("boom")
        return _FakeResp(_ok_body("Pick up the object."))

    monkeypatch.setattr("urllib.request.urlopen", flaky)
    monkeypatch.setattr("time.sleep", lambda s: None)
    namer = OpenAICompatibleVlmNamer("http://x/v1", "qwen4", retries=2)
    assert namer.name_segment(_frames(), instruction="x") == "Pick up the object."
    assert len(attempts) == 3


def test_all_retries_exhausted(monkeypatch):
    """永久失敗 → VlmNamerError（呼叫端降級模板並計數）。"""

    def always_fail(req, timeout=None):
        raise urllib.error.URLError("down")

    monkeypatch.setattr("urllib.request.urlopen", always_fail)
    monkeypatch.setattr("time.sleep", lambda s: None)
    namer = OpenAICompatibleVlmNamer("http://x/v1", "qwen4", retries=1)
    with pytest.raises(VlmNamerError):
        namer.name_segment(_frames(), instruction="x")


def test_empty_frames_rejected():
    namer = OpenAICompatibleVlmNamer("http://x/v1", "qwen4")
    with pytest.raises(VlmNamerError):
        namer.name_segment([], instruction="x")


def test_build_from_cfg():
    """endpoint 未配置 → None；配置齊全 → namer；缺 model → ValueError。"""
    assert build_vlm_namer_from_cfg(_Cfg({})) is None
    assert build_vlm_namer_from_cfg(_Cfg({"stage_s.vlm_namer.endpoint": ""})) is None
    namer = build_vlm_namer_from_cfg(
        _Cfg(
            {
                "stage_s.vlm_namer.endpoint": "http://x/v1",
                "stage_s.vlm_namer.model": "qwen4",
                "stage_s.vlm_namer.retries": 0,
            }
        )
    )
    assert isinstance(namer, OpenAICompatibleVlmNamer)
    assert namer.retries == 0
    with pytest.raises(ValueError):
        build_vlm_namer_from_cfg(
            _Cfg({"stage_s.vlm_namer.endpoint": "http://x/v1"})
        )


def test_build_prefers_named_texts():
    """ReferenceBank.build：named_texts 優先於 vlm_namer hook/模板。"""
    from jaguar.data.reference_bank import ReferenceBank

    z = {"t0": np.zeros((4, 2, 3), np.float32)}
    segs = {"t0": [(0, 2), (2, 4)]}
    metas = {"t0": {"task_id": "task000", "scene_id": "s", "instruction": "Do x."}}
    bank = ReferenceBank.build(z, segs, metas, named_texts={("t0", 0, 2): "VLM text"})
    texts = [r.subtask_text for r in bank.records]
    assert "VLM text" in texts
    assert any(t.startswith("subtask 2:") for t in texts)  # 未命名段 → 模板
