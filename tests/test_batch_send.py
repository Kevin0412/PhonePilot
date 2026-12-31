"""PhonePilot VisionReActAgent (Plan C-Fast) 与 batch_send v3 完整单元测试。"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np

from phonepilot.agent.vision_agent import (
    AdaptiveAnchorCache,
    VisionReActAgent,
    draw_coord_ruler,
    ensure_app_ready,
    fast_frame_diff,
    normalize_point,
    resilient_screencap,
    resilient_vlm_json,
)
from phonepilot.executor.adb import AdbExecutor
from phonepilot.planner.llm_openai import OpenAICompatClient


def _load_batch_send():
    script = Path(__file__).resolve().parents[1] / "scripts" / "batch_send.py"
    spec = importlib.util.spec_from_file_location("batch_send_v3", script)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bs = _load_batch_send()


def _frame(val: int = 25, w: int = 400, h: int = 800) -> np.ndarray:
    return np.full((h, w, 3), val, dtype=np.uint8)


class _ScriptedVlm:
    def __init__(self, responses: list[dict[str, Any]]):
        self.responses = list(responses)
        self.calls = 0
        self.prompts: list[str] = []

    def complete_json(self, system: str, user: str, **kwargs) -> dict[str, Any]:
        self.prompts.append(user)
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        r = self.responses[idx]
        if isinstance(r, Exception):
            raise r
        return dict(r)


# --------------------------------------------------------------------------- #
# 1. 基础图像与坐标工具
# --------------------------------------------------------------------------- #
def test_normalize_point_supports_01_1000_and_pixels():
    assert normalize_point([0.91, 0.65], 1000, 2000) == (910, 1300)
    assert normalize_point([910, 650], 1316, 2832) == (1198, 1841)
    assert normalize_point([0, 0], 1000, 2000) is None
    assert normalize_point(None, 1000, 2000) is None


def test_fast_frame_diff_and_ruler_overlay():
    a = _frame(30)
    b = _frame(30)
    c = _frame(180)
    assert fast_frame_diff(a, b) == 0.0
    assert fast_frame_diff(a, c) > 0.5
    ruled = draw_coord_ruler(a)
    assert ruled.shape == a.shape
    assert fast_frame_diff(a, ruled) > 0.0


# --------------------------------------------------------------------------- #
# 2. 四大稳定性护栏：应用退后台恢复、截屏重试、VLM 主备降级、物理帧差提交守卫
# --------------------------------------------------------------------------- #
def test_ensure_app_ready_recovers_from_home_and_lockscreen(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    ex = MagicMock()
    ex.foreground.side_effect = [
        "com.android.systemui/Keyguard",
        "com.huawei.android.launcher/.Launcher",
        "com.tencent.mm/.ui.LauncherUI",
    ]
    fg = ensure_app_ready(ex, "com.tencent.mm")
    assert "com.tencent.mm" in fg
    ex.key.assert_called_with("KEYCODE_WAKEUP")
    ex.launch_app.assert_called_once_with("com.tencent.mm")


def test_resilient_screencap_retries_transient_failure(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    ex = MagicMock()
    ex.screencap.side_effect = [RuntimeError("timeout"), _frame(40)]
    img = resilient_screencap(ex, retries=3)
    assert img.shape == (800, 400, 3)
    assert ex.screencap.call_count == 2


def test_resilient_vlm_fails_over_to_fallback(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    primary = _ScriptedVlm([RuntimeError("http 502"), RuntimeError("http 502")])
    fallback = _ScriptedVlm([{"action": "finish", "status": "ok"}])
    res = resilient_vlm_json(primary, "sys", "usr", _frame(), fallback_vlm=fallback, retries=2)
    assert res["status"] == "ok"
    assert fallback.calls == 1


def test_physics_commit_guard_blocks_hallucinated_sent_when_screen_unchanged(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    ex = MagicMock()
    ex.foreground.return_value = "com.tencent.mm/.ui.chatting.ChattingUI"
    f_same = _frame(50)
    f_changed = _frame(140)
    # 1=step1 img, 2=is_commit settle check(still f_same -> stable), 3=step2 img(STILL f_same -> tap didn't work!),
    # 4=step3 img(f_same -> retry tap), 5=is_commit settle check(f_same), 6=step4 img(f_changed -> real send!)
    ex.screencap.side_effect = [f_same, f_same, f_same, f_same, f_same, f_changed]
    vlm = _ScriptedVlm([
        {"action": "tap", "point": [0.92, 0.95], "is_commit": True, "screen": "chat", "thought": "点击发送"},
        {"action": "finish", "status": "sent", "header": "测试", "screen": "chat", "thought": "误以为发出"},
        {"action": "tap", "point": [0.92, 0.95], "is_commit": True, "screen": "chat", "thought": "补点发送"},
        {"action": "finish", "status": "sent", "header": "测试", "screen": "chat", "thought": "确认已发出"},
    ])
    agent = VisionReActAgent(ex, vlm, use_element_table=False, use_ruler=False, max_steps=6, delivery_wait=0.0)
    res = agent.run_goal("发送测试消息", target_package="com.tencent.mm")
    assert res.ok is True
    assert res.status == "sent"
    # 证明第 2 步的幻觉 finish 被物理守卫拦住，强制触发了第 3 步补点
    assert ex.tap.call_count == 2
    assert any("拒绝提前 finish" in p for p in vlm.prompts)


def test_is_commit_aborts_tap_when_keyboard_still_animating(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    ex = MagicMock()
    ex.foreground.return_value = "com.tencent.mm/.ui.chatting.ChattingUI"
    f_anim1 = _frame(40)
    f_anim2 = _frame(110)  # diff 很大，说明键盘动画正在滑动！
    f_stable = _frame(110)
    f_sent = _frame(200)
    # step1: f_anim1 -> settle check gets f_anim2 (diff>0.012 -> ABORT TAP!)
    # step2: f_stable -> settle check gets f_stable (stable -> TAP!)
    # step3: f_sent -> finish(sent)
    ex.screencap.side_effect = [f_anim1, f_anim2, f_stable, f_stable, f_sent]
    vlm = _ScriptedVlm([
        {"action": "tap", "point": [0.92, 0.96], "is_commit": True, "screen": "chat", "thought": "发1"},
        {"action": "tap", "point": [0.92, 0.65], "is_commit": True, "screen": "chat", "thought": "键盘已弹用新坐标发"},
        {"action": "finish", "status": "sent", "header": "测试", "screen": "chat", "thought": "已发出"},
    ])
    agent = VisionReActAgent(ex, vlm, use_element_table=False, use_ruler=False, max_steps=5, delivery_wait=0.0)
    res = agent.run_goal("发祝福", target_package="com.tencent.mm")
    assert res.ok is True
    # 第 1 次旧坐标被放弃，只真正点击了第 2 次键盘稳定后的新坐标 (y≈0.65*800=520)
    assert ex.tap.call_count == 1
    assert 510 <= ex.tap.call_args.args[1] <= 530


def test_bad_tap_blacklist_recorded_on_back_after_wrong_screen(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    ex = MagicMock()
    ex.foreground.return_value = "com.tencent.mobileqq/.activity.SplashActivity"
    ex.screencap.side_effect = [_frame(30), _frame(90), _frame(30)]
    vlm = _ScriptedVlm([
        {"action": "tap", "point": [0.63, 0.95], "screen": "消息列表", "thought": "点联系人"},
        {"action": "back", "screen": "误入群聊", "thought": "退回"},
        {"action": "finish", "status": "already_sent", "screen": "消息列表", "thought": "完成"},
    ])
    agent = VisionReActAgent(ex, vlm, use_element_table=False, use_ruler=False, max_steps=5)
    res = agent.run_goal("测试", target_package="com.tencent.mobileqq")
    assert res.ok is True
    assert any("禁止再点" in p and "0.63, 0.95" in p for p in vlm.prompts)


# --------------------------------------------------------------------------- #
# 3. 批量常驻 IME、本地 GPU 客户端与目标构造
# --------------------------------------------------------------------------- #
def test_adb_batch_input_mode_keeps_ime_until_exit(monkeypatch):
    ex = AdbExecutor(serial="TEST")
    ex._use_adbkb = True
    shell_calls = []

    def fake_shell(*args, **kwargs):
        shell_calls.append(args)
        if args[:3] == ("settings", "get", "secure"):
            return "com.huawei.ohos.inputmethod/.InputMethodService"
        return ""

    monkeypatch.setattr(ex, "_shell", fake_shell)
    monkeypatch.setattr(ex, "_run", lambda *a, **kw: MagicMock(stdout=b""))
    monkeypatch.setattr("time.sleep", lambda _: None)

    with ex.batch_input_mode():
        ex.text("搜索词")
        ex.text("春节快乐")
        assert not any(c[:2] == ("ime", "set") and "huawei" in c[2] for c in shell_calls)

    ime_sets = [c for c in shell_calls if c[:2] == ("ime", "set")]
    assert len(ime_sets) == 2
    assert "adbkeyboard" in ime_sets[0][2]
    assert "huawei" in ime_sets[1][2]


def test_openai_compat_local_vlm_requires_no_api_key(monkeypatch):
    monkeypatch.delenv("MIMO_API_KEY", raising=False)
    cli = OpenAICompatClient(provider="local", base_url="http://127.0.0.1:11434/v1", model="qwen2.5vl:3b")
    assert cli.api_key == "local"
    assert cli.multimodal is True


def test_adaptive_anchor_cache_and_goal_builder():
    cache = AdaptiveAnchorCache()
    cache.record("SER1", "wechat", "search_input", (0.20, 0.06))
    assert cache.get("SER1", "wechat", "search_input") == (0.20, 0.06)
    cache.invalidate("SER1", "wechat", "search_input")
    assert cache.get("SER1", "wechat", "search_input") is None

    g = bs.build_contact_goal("wechat", "李华 (示例中学)", "春节快乐", mode="send-saved")
    assert "李华" in g and "already_sent" in g and "绝不重复输入" in g
