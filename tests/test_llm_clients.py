"""LLM 客户端单测：monkeypatch http_post_json，不触网，只验证请求构造与解析。"""

import pytest

import phonepilot.planner.llm_openai as om
from phonepilot.planner.llm_openai import OpenAICompatClient


def _reply(content):
    return {"choices": [{"message": {"content": content}}]}


def test_openai_compat_payload_and_parse(monkeypatch):
    captured = {}

    def fake_post(base_url, path, headers, payload, timeout, retries=2):
        captured.update(base_url=base_url, path=path, headers=headers, payload=payload)
        return _reply('{"action":"tap","index":1,"text":"WLAN"}')

    monkeypatch.setattr(om, "http_post_json", fake_post)
    c = OpenAICompatClient(provider="mimo", api_key="k")
    out = c.complete_json("sys", "user", max_tokens=99)

    assert out == {"action": "tap", "index": 1, "text": "WLAN"}
    assert captured["base_url"] == "https://token-plan-cn.xiaomimimo.com/v1"
    assert captured["path"] == "/chat/completions"
    assert captured["payload"]["model"] == "mimo-v2.5"
    assert captured["payload"]["max_tokens"] == 99
    assert captured["headers"]["Authorization"] == "Bearer k"
    assert "response_format" not in captured["payload"]  # json_mode 默认 False


def test_openai_compat_json_mode_adds_response_format(monkeypatch):
    captured = {}

    def fake_post(base_url, path, headers, payload, timeout, retries=2):
        captured.update(payload=payload)
        return _reply('{"a":1}')

    monkeypatch.setattr(om, "http_post_json", fake_post)
    c = OpenAICompatClient(provider="mimo", api_key="k", json_mode=True)
    assert c.complete_json("s", "u") == {"a": 1}
    assert captured["payload"]["response_format"] == {"type": "json_object"}


def test_openai_compat_content_blocks(monkeypatch):
    monkeypatch.setattr(om, "http_post_json", lambda *a, **k: _reply([{"text": '{"x":'}, {"text": "2}"}]))
    c = OpenAICompatClient(provider="mimo", api_key="k")
    assert c.complete_json("s", "u") == {"x": 2}


def test_openai_compat_noisy_output_extracted(monkeypatch):
    monkeypatch.setattr(om, "http_post_json", lambda *a, **k: _reply('解析结果：{"action":"wait"} 完毕'))
    c = OpenAICompatClient(provider="mimo", api_key="k")
    assert c.complete_json("s", "u") == {"action": "wait"}


def test_openai_compat_missing_key_raises(monkeypatch):
    monkeypatch.delenv("MIMO_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        OpenAICompatClient(provider="mimo")


def test_explicit_base_url_model_override():
    c = OpenAICompatClient(provider="unknown", base_url="https://x/v1", model="m", api_key="k")
    assert c.base_url == "https://x/v1" and c.model == "m"


def test_deepseek_multimodal_payload_and_usage(monkeypatch):
    import numpy as np
    import phonepilot.planner.llm_deepseek as dm
    from phonepilot.planner.llm_deepseek import DeepSeekClient

    captured = {}

    def fake_post(base_url, path, headers, payload, timeout, retries=2):
        captured.update(base_url=base_url, path=path, headers=headers, payload=payload)
        return {
            "model": "deepseek-flash",
            "choices": [{"message": {"content": '{"action":"tap","point":[0.64,0.08]}'}}],
            "usage": {
                "prompt_tokens": 360,
                "prompt_cache_hit_tokens": 200,
                "prompt_cache_miss_tokens": 160,
                "completion_tokens": 20,
            },
        }

    monkeypatch.setattr(dm, "http_post_json", fake_post)
    img = np.zeros((1280, 720, 3), dtype=np.uint8)
    c = DeepSeekClient(api_key="ds-key", model="deepseek-flash", multimodal=True, image_detail="high")
    out = c.complete_json("sys", "user text", thinking=False, image=img)

    assert out == {"action": "tap", "point": [0.64, 0.08]}
    assert captured["payload"]["model"] == "deepseek-flash"
    assert captured["payload"]["thinking"] == {"type": "disabled"}
    user_content = captured["payload"]["messages"][1]["content"]
    assert isinstance(user_content, list) and len(user_content) == 2
    assert user_content[0]["type"] == "text"
    assert user_content[1]["type"] == "image_url"
    assert user_content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert user_content[1]["image_url"]["detail"] == "high"

    summary = c.usage_tracker.summary()
    assert summary["calls"] == 1 and summary["multimodal_calls"] == 1
    assert summary["cache_hit_tokens"] == 200 and summary["cache_miss_tokens"] == 160
    # Off-peak RMB: (200*0.02 + 160*1.00 + 20*4.00) / 1e6 = 0.000244
    assert summary["cost_rmb_offpeak"] == pytest.approx(0.000244, abs=1e-6)
    assert "💰" in c.usage_tracker.format_line()


def test_deepseek_vision_preset(monkeypatch):
    import numpy as np
    import phonepilot.planner.llm_vision as vm
    from phonepilot.planner.llm_vision import OpenAICompatVisionClient

    captured = {}

    def fake_post(base_url, path, headers, payload, timeout, retries=2):
        captured.update(base_url=base_url, payload=payload)
        return {
            "model": "deepseek-flash",
            "choices": [{"message": {"content": '{"point":[0.5,0.2]}'}}],
            "usage": {"prompt_tokens": 300, "completion_tokens": 12},
        }

    monkeypatch.setattr(vm, "http_post_json", fake_post)
    img = np.zeros((400, 300, 3), dtype=np.uint8)
    vc = OpenAICompatVisionClient(provider="deepseek", api_key="k")
    out = vc.decide_json("sys", "locate", img)
    assert out == {"point": [0.5, 0.2]}
    assert captured["base_url"] == "https://api.deepseek.com"
    assert captured["payload"]["thinking"] == {"type": "disabled"}
    assert captured["payload"]["response_format"] == {"type": "json_object"}


def test_screen_changed_detects_local_icon_toggle():
    import numpy as np
    from phonepilot.agent.loop import _screen_changed

    a = np.zeros((1280, 720, 3), dtype=np.uint8)
    b = a.copy()
    # 只改变顶部一个小图标 24x24 区域（全局均值远小于 0.025）
    b[80:104, 450:474] = 220
    assert _screen_changed(a, b, threshold=0.025, focus_point=(462, 92)) is True
    assert _screen_changed(a, a, threshold=0.025, focus_point=(462, 92)) is False
