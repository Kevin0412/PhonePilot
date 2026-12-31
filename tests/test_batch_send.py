"""batch_send v2 混合视觉 Agent、发送键精锁、防抖防重与核心扩展单元测试。"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from phonepilot.executor.adb import AdbExecutor
from phonepilot.planner.llm_openai import OpenAICompatClient


def _load_batch_send():
    script = Path(__file__).resolve().parents[1] / "scripts" / "batch_send.py"
    spec = importlib.util.spec_from_file_location("batch_send_v2", script)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bs = _load_batch_send()


def _blank_screen(w: int = 658, h: int = 1416) -> np.ndarray:
    return np.full((h, w, 3), 25, dtype=np.uint8)


def _draw_rect_bgr(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, bgr: tuple[int, int, int]) -> None:
    img[y1:y2, x1:x2] = bgr


# --------------------------------------------------------------------------- #
# 1. 坐标解码与姓名匹配
# --------------------------------------------------------------------------- #
def test_normalize_point_handles_float_01_and_1000_scale():
    assert bs.normalize_point([0.91, 0.65], 1000, 2000) == (910, 1300)
    # DeepSeek / Qwen 0~1000 整数坐标自动归一
    assert bs.normalize_point([910, 650], 1316, 2832) == (1198, 1841)
    assert bs.normalize_point([0, 0], 1000, 2000) is None
    assert bs.normalize_point(None, 1000, 2000) is None


def test_names_match_allows_single_ocr_homoglyph():
    assert bs._names_match("王小明", "玉小明")
    assert bs._names_match("李华 (示例中学带队老师)", "李华")
    assert not bs._names_match("张三", "李四")


# --------------------------------------------------------------------------- #
# 2. 5.8ms HSV 发送键定位（微信深绿 vs 浅绿气泡；QQ 激活蓝 vs 置灰）
# --------------------------------------------------------------------------- #
def test_detect_send_button_wechat_ignores_bubble_and_teardrop():
    img = _blank_screen(658, 1416)
    # 浅绿聊天气泡 #95EC69 (BGR: 105, 236, 149) — 必须被排除
    _draw_rect_bgr(img, 500, 700, 640, 760, (105, 236, 149))
    # 文本选区水滴（在 x < 0.74w）— 必须被排除
    _draw_rect_bgr(img, 200, 900, 260, 950, (96, 193, 7))
    assert bs.detect_send_button_cv("wechat", img) is None

    # 真正的微信深绿发送键 #07C160 (BGR: 96, 193, 7) 在键盘上方 y≈0.65h
    _draw_rect_bgr(img, 558, 895, 641, 948, (96, 193, 7))
    xy = bs.detect_send_button_cv("wechat", img)
    assert xy is not None
    assert 590 <= xy[0] <= 610
    assert 910 <= xy[1] <= 930


def test_detect_send_button_qq_distinguishes_active_blue_from_disabled_gray():
    img_gray = _blank_screen(800, 1280)
    # QQ 置灰发送键 (BGR: 150, 150, 150) — 必须返回 None
    _draw_rect_bgr(img_gray, 680, 1180, 780, 1235, (150, 150, 150))
    assert bs.detect_send_button_cv("qq", img_gray) is None

    img_blue = _blank_screen(800, 1280)
    # QQ 激活态蓝发送键 #0099FF (BGR: 255, 153, 0) — 必须命中
    _draw_rect_bgr(img_blue, 680, 1180, 780, 1235, (255, 153, 0))
    xy = bs.detect_send_button_cv("qq", img_blue)
    assert xy is not None
    assert 720 <= xy[0] <= 740
    assert 1195 <= xy[1] <= 1220


# --------------------------------------------------------------------------- #
# 3. 两帧键盘防抖与发后按钮消失确认
# --------------------------------------------------------------------------- #
def test_wait_send_button_stable_waits_for_keyboard_animation():
    f_low = _blank_screen(658, 1416)
    _draw_rect_bgr(f_low, 558, 1340, 641, 1393, (96, 193, 7))  # 键盘未弹：y≈1366
    f_high = _blank_screen(658, 1416)
    _draw_rect_bgr(f_high, 558, 895, 641, 948, (96, 193, 7))   # 键盘弹起：y≈921

    ex = MagicMock()
    ex.screencap.side_effect = [f_high, f_high]
    xy, _ = bs.wait_send_button_stable("wechat", ex, f_low, interval_s=0.0, max_checks=3)
    assert xy is not None
    assert 910 <= xy[1] <= 930


def test_tap_send_and_confirm_retries_when_keyboard_shifts_on_first_tap():
    f_still = _blank_screen(658, 1416)
    _draw_rect_bgr(f_still, 558, 895, 641, 948, (96, 193, 7))
    f_gone = _blank_screen(658, 1416)

    ex = MagicMock()
    ex.screencap.side_effect = [f_still, f_gone, f_gone]
    ok, _ = bs.tap_send_and_confirm("wechat", ex, (600, 1366), delivery_wait=0.0, max_attempts=2)
    assert ok is True
    assert ex.tap.call_count == 2
    # 第二次点击使用了最新的上移坐标，而非旧坐标
    second_x, second_y = ex.tap.call_args_list[1].args
    assert 910 <= second_y <= 930


# --------------------------------------------------------------------------- #
# 4. VLM 自愈 Agent 状态机核心安全护栏
# --------------------------------------------------------------------------- #
class _ScriptedVlm:
    def __init__(self, responses: list[dict[str, Any]]):
        self.responses = list(responses)
        self.calls = 0

    def complete_json(self, system: str, user: str, **kwargs) -> dict[str, Any]:
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return dict(self.responses[idx])


def test_agent_never_double_sends_when_already_sent_today():
    ex = MagicMock()
    ex.foreground.return_value = "com.tencent.mm/.ui.LauncherUI"
    ex.screencap.return_value = _blank_screen()
    vlm = _ScriptedVlm([
        {
            "screen": "chat",
            "header": "测试同学",
            "header_matches_target": True,
            "is_group_chat": False,
            "input_state": "empty",
            "already_sent_today": True,
            "delivery_error": "none",
            "action": "done_already_sent",
            "point": None,
            "reason": "00:05已发过新年祝福",
        }
    ])
    res = bs.agent_process_contact("wechat", ex, vlm, "测试同学", "新年快乐", mode="send-saved")
    assert res["ok"] is True
    assert res["delivery"] == "already_sent_in_chat"
    ex.text.assert_not_called()
    ex.tap.assert_not_called()


def test_agent_reuses_existing_draft_without_retyping():
    f_send = _blank_screen(658, 1416)
    _draw_rect_bgr(f_send, 558, 1340, 641, 1393, (96, 193, 7))
    f_gone = _blank_screen(658, 1416)

    ex = MagicMock()
    ex.foreground.return_value = "com.tencent.mm/.ui.LauncherUI"
    # 1=agent frame, 2=stable check, 3=post-tap confirm
    ex.screencap.side_effect = [f_send, f_send, f_gone]
    vlm = _ScriptedVlm([
        {
            "screen": "chat",
            "header": "老同学",
            "header_matches_target": True,
            "is_group_chat": False,
            "input_state": "has_matching_draft",
            "already_sent_today": False,
            "delivery_error": "none",
            "action": "tap_send",
            "point": [0.91, 0.96],
            "reason": "已有草稿直接发",
        },
        {"delivery_error": "deleted", "delivery_note": "对方开启了朋友验证"},
    ])
    res = bs.agent_process_contact("wechat", ex, vlm, "老同学", "新年快乐", mode="send-saved", delivery_wait=0.0)
    assert res["ok"] is True
    assert res["delivery"] == "deleted"
    # 关键验证：绝不调用 ex.text() 往草稿箱追加第二遍！
    ex.text.assert_not_called()
    assert ex.tap.call_count == 1


def test_agent_self_heals_from_group_chat():
    ex = MagicMock()
    ex.foreground.return_value = "com.tencent.mm/.ui.LauncherUI"
    ex.screencap.return_value = _blank_screen()
    vlm = _ScriptedVlm([
        {
            "screen": "chat",
            "header": "校友大群(233)",
            "header_matches_target": False,
            "is_group_chat": True,
            "input_state": "empty",
            "already_sent_today": False,
            "delivery_error": "none",
            "action": "back",
            "point": None,
            "reason": "误入群聊立即退出",
        },
        {
            "screen": "chat",
            "header": "目标好友",
            "header_matches_target": True,
            "is_group_chat": False,
            "input_state": "has_matching_draft",
            "already_sent_today": False,
            "delivery_error": "none",
            "action": "done_draft_saved",
            "point": None,
            "reason": "草稿已就绪",
        },
    ])
    res = bs.agent_process_contact("wechat", ex, vlm, "目标好友", "春节快乐", mode="draft")
    assert res["ok"] is True
    assert res["delivery"] == "draft_saved"
    assert ex.back.call_count >= 2


# --------------------------------------------------------------------------- #
# 5. AdbExecutor.batch_input_mode 与本地 GPU OpenAI 客户端
# --------------------------------------------------------------------------- #
def test_adb_batch_input_mode_keeps_ime_until_exit(monkeypatch):
    ex = AdbExecutor(serial="TEST")
    ex._use_adbkb = True
    shell_calls = []
    run_calls = []

    def fake_shell(*args, **kwargs):
        shell_calls.append(args)
        if args[:3] == ("settings", "get", "secure"):
            return "com.huawei.ohos.inputmethod/.InputMethodService"
        return ""

    def fake_run(*args, **kwargs):
        run_calls.append(args)
        return MagicMock(stdout=b"")

    monkeypatch.setattr(ex, "_shell", fake_shell)
    monkeypatch.setattr(ex, "_run", fake_run)
    monkeypatch.setattr("time.sleep", lambda _: None)

    with ex.batch_input_mode():
        ex.text("搜索词")
        ex.text("春节快乐")
        # 批处理期间绝不切回原输入法
        assert not any(c[:2] == ("ime", "set") and "huawei" in c[2] for c in shell_calls)

    # 退出上下文时自动恢复原输入法一次
    ime_sets = [c for c in shell_calls if c[:2] == ("ime", "set")]
    assert len(ime_sets) == 2
    assert "adbkeyboard" in ime_sets[0][2]
    assert "huawei" in ime_sets[1][2]


def test_openai_compat_local_vlm_requires_no_api_key(monkeypatch):
    monkeypatch.delenv("MIMO_API_KEY", raising=False)
    cli = OpenAICompatClient(provider="local", base_url="http://127.0.0.1:11434/v1", model="qwen2.5vl:3b")
    assert cli.api_key == "local"
    assert cli.multimodal is True
    assert cli.base_url == "http://127.0.0.1:11434/v1"
