"""微信 / QQ 双设备并发个性化批量存草稿与发送器。

复用 PhonePilot 核心组件（AdbExecutor + RapidOcrEngine + DeepSeekClient 多模态兜底），
避免纯 OCR 硬编码在生僻字/截断/复杂界面上反复空转：
  - 常规步骤走本地轻量 OCR（0 费用、快）；
  - 一旦 OCR 搜不到、顶栏对不上或输入框文字核对存疑，直接调用 PhonePilot 现成的
    DeepSeek 多模态客户端看图定位/核对（~0.8s/次，~¥0.001/次），不堆脆弱规则。

三种模式：
  1) --mode draft       ：逐个搜人 → 核对顶栏 → 输入文案并核对 → 退出保留草稿（不点发送）
  2) --mode send-drafts ：（兼容 --send-from-list）0 点发送模式：从聊天列表顶部顺着 [草稿]
                          往下扫，点进核对后直接点「发送」，自动检测拉黑/被删好友，无需滚底 150 屏
  3) --mode direct      ：搜人 → 核对顶栏 → 输入 → 直接点发送（适合少量补发）

用法示例：
  # 补存所有尚未在 draft_saved.jsonl 里的草稿
  python scripts/batch_send.py --adb-path adb --mode draft

  # 预演 0 点从草稿列表发送（不点发送，只验证定位和核对）
  python scripts/batch_send.py --adb-path adb --mode send-drafts --dry-run --limit 3

  # 0 点正式双端并发发送已存草稿
  python scripts/batch_send.py --adb-path adb --mode send-drafts --at "2027-01-01 00:00:00"
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as _dt
import json
import random
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

from phonepilot.cli import build_llm
from phonepilot.config import load_config
from phonepilot.executor.adb import AdbExecutor
from phonepilot.perception.rapidocr_engine import RapidOcrEngine


BLOCKED_MARKERS = ("被对方拒收", "对方拒绝接收", "拒绝接收你的消息", "拒收了")
DELETED_MARKERS = ("开启了朋友验证", "还不是他", "还不是她", "发送朋友验证", "开启了好友验证", "不在对方好友", "不是对方的好友")
STOP_SECTIONS = ("群聊", "聊天记录", "功能", "公众号", "服务号", "小程序", "搜一搜", "网络查找", "全网搜索", "更多联系人", "更多群聊", "找人", "频道")

_LOCK = threading.Lock()
_VLM_LOCK = threading.Lock()
_VLM_CLIENT = None


# --------------------------------------------------------------------------- #
# 通用小工具 + 复用 PhonePilot DeepSeek 多模态兜底
# --------------------------------------------------------------------------- #
def _ocr(ocr: RapidOcrEngine, img: Any):
    """按 0.6 倍缩放跑 RapidOCR（坐标自动还原回原图），速度提升约 2.5~3 倍且文字清晰。"""
    return ocr.read(img, scale=0.6)


def _norm(s: str) -> str:
    return re.sub(r"[\s·•\-_—()（）\[\]【】.,，。!！?？~～:：'\"‘’`]+", "", (s or "")).lower()


def _cjk_alnum(s: str) -> str:
    return "".join(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\u0400-\u04ffa-zA-Z0-9]+", s or "")).lower()


def _search_query(contact: str) -> str:
    """生成搜索关键词：去掉末尾 OCR 截断省略号及括号/全角横杠备注（避免半角/全角括号差异搜不到联系人）。"""
    q = re.sub(r"\.{2,}$", "", contact.strip()).rstrip("…").strip()
    base = re.sub(r"\s*[（(][^）)]*[）)]", "", q).strip()
    base = re.split(r"[－—]", base, maxsplit=1)[0].strip()
    return base if len(base) >= 2 else (q or contact.strip())


def _names_match(expected: str, actual: str) -> bool:
    ne, na = _norm(_search_query(expected)), _norm(actual)
    if not ne or not na:
        return False
    if ne == na:
        return True
    if len(ne) >= 2 and (ne in na or na in ne):
        short_len, long_len = min(len(ne), len(na)), max(len(ne), len(na))
        if short_len >= 4 or (short_len >= 2 and short_len / long_len >= 0.45):
            return True
    if len(ne) >= 3 and len(na) >= 3:
        common = sum(1 for ch in ne if ch in na)
        if common / max(len(ne), len(na)) >= 0.75:
            return True
    return False


def _text_similar(actual: str, expected: str) -> bool:
    """快速判断 OCR 读出的输入框/预览文字是否与预期文案一致（允许颜文字丢失或单行截断）。"""
    a, e = _cjk_alnum(actual), _cjk_alnum(expected)
    if not a or not e:
        return False
    if e in a or a in e:
        return len(a) >= min(4, len(e))
    # 至少前 4 个核心字符或 65% 字符重合
    prefix = e[: min(5, len(e))]
    if prefix in a:
        return True
    hits = sum(1 for ch in set(e) if ch in a)
    return hits / max(1, len(set(e))) >= 0.65 and len(a) >= min(4, len(e))


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_keys(path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            done.add((obj.get("platform", ""), obj.get("contact", "")))
        except Exception:  # noqa: BLE001
            continue
    return done


def _get_vlm():
    """惰性复用 PhonePilot 内置 DeepSeek 多模态客户端（读取 config.yaml 与 .env）。"""
    global _VLM_CLIENT
    with _VLM_LOCK:
        if _VLM_CLIENT is None:
            cfg = load_config(overrides={"llm": {"kind": "deepseek"}})
            _VLM_CLIENT = build_llm(cfg)
        return _VLM_CLIENT


def _vlm_locate_contact(image: Any, platform: str, contact: str) -> Optional[tuple[float, float, str]]:
    """当 OCR 没在搜索结果里找到联系人时，请 DeepSeek 多模态看图定位（仅限联系人/好友，绝不点群聊）。"""
    try:
        vlm = _get_vlm()
        system = (
            "你是手机 GUI 助手。看截图判断「联系人/好友/最常使用」分组下是否有目标联系人"
            "（允许 OCR 导致的 1 个形近字偏差，但绝不能选群聊、聊天记录、公众号或搜索框回显）。"
            '只输出 JSON：{"found":true/false,"point":[x,y],"matched":"看到的名称"}，坐标为 0~1 归一化值。'
        )
        user = f"平台={platform}，目标联系人={contact!r}。请找出应当点击的联系人条目中心坐标。"
        res = vlm.complete_json(system, user, thinking=False, max_tokens=120, image=image)
        if res.get("found") and isinstance(res.get("point"), list) and len(res["point"]) == 2:
            x, y = float(res["point"][0]), float(res["point"][1])
            if 0.0 < x < 1.0 and 0.1 < y < 0.9:
                return x, y, str(res.get("matched") or contact)
    except Exception:  # noqa: BLE001
        pass
    return None


def _vlm_verify_chat(image: Any, platform: str, contact: str, message: str) -> dict[str, Any]:
    """当 OCR 核对顶栏或输入框文字不确定时，请 DeepSeek 多模态直接看截图一锤定音。"""
    try:
        vlm = _get_vlm()
        system = (
            "你是手机聊天核对助手。看截图核对三件事："
            "1) 当前是否在与目标联系人的单聊界面（不是群聊，顶栏姓名与目标匹配，允许1字OCR误差）；"
            "2) 底部输入框里的草稿文字是否与预期文案一致（忽略单行滚动截断与颜文字细微渲染差异）；"
            "3) 如果界面可见「发送」按钮，给出其中心归一化坐标 [x,y]（0~1）。"
            '只输出 JSON：{"header_ok":true/false,"header":"顶栏文字","text_ok":true/false,"input_text":"看到的输入框文字","send_point":[x,y]|null}'
        )
        user = f"平台={platform}，目标联系人={contact!r}，预期文案={message!r}。"
        return vlm.complete_json(system, user, thinking=False, max_tokens=180, image=image)
    except Exception:  # noqa: BLE001
        return {}


def _detect_delivery_status(els) -> tuple[str, str]:
    texts = [e.text.strip() for e in els if e.text and e.text.strip()]
    joined = "\n".join(texts)
    for kw in BLOCKED_MARKERS:
        if kw in joined:
            return "blocked", next((t for t in texts if kw in t), kw)
    for kw in DELETED_MARKERS:
        if kw in joined:
            return "deleted", next((t for t in texts if kw in t), kw)
    return "ok", ""


def _pick_contact_ocr(els, w: int, h: int, target: str, *, y_min: int) -> Optional[tuple[int, int, str]]:
    sorted_els = sorted(els, key=lambda e: (e.center[1], e.center[0]))
    sec_start: Optional[int] = None
    sec_stop = int(h * 0.85)
    for e in sorted_els:
        t, y = e.text.strip(), e.center[1]
        if y < y_min:
            continue
        if e.center[0] < int(w * 0.45) and t in {"联系人", "最常使用", "好友", "我的好友"}:
            if sec_start is None:
                sec_start = y
            continue
        if e.center[0] < int(w * 0.45) and any(t == st or t.startswith(st) for st in STOP_SECTIONS):
            if sec_start is None or y > sec_start:
                sec_stop = min(sec_stop, y - 15)
                break
    lo = (sec_start + 15) if sec_start is not None else y_min
    if sec_stop <= lo:
        return None
    q_norm = _norm(_search_query(target))
    cands = []
    for e in sorted_els:
        x, y = e.center
        if not (lo <= y <= sec_stop) or x > int(w * 0.78):
            continue
        t = e.text.strip()
        if not t or t in {"取消", "搜索", "联系人", "最常使用", "好友"}:
            continue
        if _names_match(target, t):
            cands.append((0 if _norm(t) == q_norm else 1, y, x, t))
    if not cands:
        return None
    cands.sort()
    _, y, x, txt = cands[0]
    return x, y, txt


def _verify_header_ocr(els, w: int, h: int, target: str) -> tuple[bool, str]:
    header = [
        e.text.strip()
        for e in sorted(els, key=lambda x: (x.center[1], x.center[0]))
        if int(h * 0.03) <= e.center[1] <= int(h * 0.13) and int(w * 0.06) <= e.center[0] <= int(w * 0.88)
    ]
    for t in header:
        if _names_match(target, t):
            return True, t
    joined = " ".join(header)
    if _names_match(target, joined):
        return True, joined
    return False, " | ".join(header[:4])


def _find_send_and_input_ocr(els, w: int, h: int) -> tuple[Optional[tuple[int, int]], str]:
    """定位「发送」按钮并提取输入框附近的文字。"""
    send_btns = [
        e for e in els
        if e.text.strip() == "发送" and e.center[0] > int(w * 0.74) and e.center[1] > int(h * 0.40)
    ]
    send_xy = None
    if send_btns:
        send_btns.sort(key=lambda e: e.center[1], reverse=True)
        send_xy = send_btns[0].center
        y_lo, y_hi = send_xy[1] - int(h * 0.14), send_xy[1] + int(h * 0.03)
    else:
        y_lo, y_hi = int(h * 0.86), int(h * 0.99)
    parts = [
        e.text.strip()
        for e in sorted(els, key=lambda x: (x.center[1], x.center[0]))
        if y_lo <= e.center[1] <= y_hi and int(w * 0.08) <= e.center[0] <= int(w * 0.78)
        and e.text.strip() not in {"发送", "按住说话", "按住 说话", "可按住 转文字"}
    ]
    return send_xy, "".join(parts)


# --------------------------------------------------------------------------- #
# 平台导航工具
# --------------------------------------------------------------------------- #
def _back_to_wechat_main(ex: AdbExecutor, ocr: RapidOcrEngine) -> tuple[int, int]:
    w, h = 1316, 2832
    if "com.tencent.mm" not in (ex.foreground() or ""):
        ex.launch_app("com.tencent.mm")
        time.sleep(1.0)
    for _ in range(6):
        img = ex.screencap()
        h, w = img.shape[:2]
        els = _ocr(ocr, img)
        bottom = {e.text.strip() for e in els if e.center[1] > int(h * 0.92)}
        if "微信" in bottom and "通讯录" in bottom:
            top = {e.text.strip() for e in els if e.center[1] < int(h * 0.12)}
            if not any(t.startswith("微信") for t in top):
                wx_tab = [e for e in els if e.text.strip() == "微信" and e.center[1] > int(h * 0.92)]
                if wx_tab:
                    ex.tap(*wx_tab[0].center)
                    time.sleep(0.5)
            return w, h
        ex.back()
        time.sleep(0.5)
    return w, h


def _back_to_qq_main(ex: AdbExecutor, ocr: RapidOcrEngine, *, tab: str = "消息") -> tuple[int, int]:
    w, h = 1600, 2560
    if "com.tencent.mobileqq" not in (ex.foreground() or ""):
        ex.launch_app("com.tencent.mobileqq")
        time.sleep(1.0)
    for _ in range(6):
        img = ex.screencap()
        h, w = img.shape[:2]
        els = _ocr(ocr, img)
        bottom = {e.text.strip() for e in els if e.center[1] > int(h * 0.93)}
        if "消息" in bottom and "联系人" in bottom:
            tab_els = [e for e in els if e.text.strip() == tab and e.center[1] > int(h * 0.93)]
            if tab_els:
                ex.tap(*tab_els[0].center)
                time.sleep(0.55)
            return w, h
        ex.back()
        time.sleep(0.5)
    return w, h


def _qq_find_search_bar(ex: AdbExecutor, ocr: RapidOcrEngine, w: int, h: int) -> Optional[tuple[int, int]]:
    for _ in range(4):
        els = _ocr(ocr, ex.screencap())
        hit = [e for e in els if e.center[1] < int(h * 0.22) and e.text.strip() in {"搜索", "Q搜索", "O搜索"}]
        if hit:
            return hit[0].center
        ex.swipe(w // 2, int(h * 0.30), w // 2, int(h * 0.85), ms=320)
        time.sleep(0.45)
    return None


def _jump_to_list_top(platform: str, ex: AdbExecutor, ocr: RapidOcrEngine, w: int, h: int) -> None:
    """安全回到微信/QQ 消息列表顶部：绝不双击 QQ 未读跳转，也不下拉触发小程序抽屉。"""
    for _ in range(8):
        els = _ocr(ocr, ex.screencap())
        if any(e.text.strip() == "小程序" and e.center[1] < int(h * 0.15) for e in els):
            ex.back()
            time.sleep(0.55)
            return
        # 已见顶标志：QQ 顶部有「Q 搜索」，微信首屏已有顶部标题且滑不动
        if platform == "qq" and any("搜索" in e.text and e.center[1] < int(h * 0.15) for e in els):
            return
        if platform == "wechat":
            # 微信单击顶部状态栏区域可平顺回顶，不会拉出小程序
            ex.tap(w // 2, int(h * 0.03))
            time.sleep(0.45)
            return
        sig_before = "|".join(e.text.strip() for e in els if int(h * 0.15) <= e.center[1] <= int(h * 0.88))
        ex.swipe(w // 2, int(h * 0.40), w // 2, int(h * 0.78), ms=320)
        time.sleep(0.4)
        els2 = _ocr(ocr, ex.screencap())
        if any(e.text.strip() == "小程序" and e.center[1] < int(h * 0.15) for e in els2):
            ex.back()
            time.sleep(0.55)
            return
        sig_after = "|".join(e.text.strip() for e in els2 if int(h * 0.15) <= e.center[1] <= int(h * 0.88))
        if sig_after == sig_before:
            return


def _ensure_back_on_list(platform: str, ex: AdbExecutor, ocr: RapidOcrEngine, h: int) -> None:
    """退回消息列表，防止偶发弹窗吃掉一次 back 导致滞留在非列表页。"""
    for _ in range(4):
        ex.back()
        time.sleep(0.5)
        els = _ocr(ocr, ex.screencap())
        bottom = {e.text.strip() for e in els if e.center[1] > int(h * 0.90)}
        if platform == "wechat" and "微信" in bottom and "通讯录" in bottom:
            return
        if platform == "qq" and "消息" in bottom and "联系人" in bottom:
            return


# --------------------------------------------------------------------------- #
# 单人搜索 → 进聊天 → 存草稿 / 直接发送（OCR 优先 + VLM 兜底）
# --------------------------------------------------------------------------- #
def process_one_contact(
    platform: str,
    ex: AdbExecutor,
    ocr: RapidOcrEngine,
    contact: str,
    message: str,
    *,
    mode: str,   # "draft" | "direct"
    dry_run: bool,
    use_vlm: bool,
) -> dict[str, Any]:
    if platform == "wechat":
        w, h = _back_to_wechat_main(ex, ocr)
        ex.tap(int(w * 0.815), int(h * 0.076))
        time.sleep(0.7)
        query = _search_query(contact)
        ex.prepare_input()
        ex.text(query)
        time.sleep(0.95)
        y_min = int(h * 0.13)
    else:
        w, h = _back_to_qq_main(ex, ocr, tab="联系人")
        search_xy = _qq_find_search_bar(ex, ocr, w, h)
        if not search_xy:
            return {"ok": False, "reason": "search_bar_not_found", "detail": "未找到 QQ 搜索栏"}
        ex.tap(*search_xy)
        time.sleep(0.7)
        query = _search_query(contact)
        ex.prepare_input()
        ex.text(query)
        time.sleep(0.35)
        ex.key("KEYCODE_ENTER")
        time.sleep(0.95)
        y_min = int(h * 0.10)

    img_search = ex.screencap()
    els_search = _ocr(ocr, img_search)
    picked = _pick_contact_ocr(els_search, w, h, contact, y_min=y_min)
    if picked is None and use_vlm:
        vpos = _vlm_locate_contact(img_search, platform, contact)
        if vpos:
            picked = (int(vpos[0] * w), int(vpos[1] * h), vpos[2])

    if picked is None:
        return {"ok": False, "reason": "search_not_found", "detail": f"未在联系人分组下搜到 {query!r}"}

    px, py, matched = picked
    ex.tap(px, py)
    time.sleep(0.85)

    img_chat = ex.screencap()
    els_chat = _ocr(ocr, img_chat)
    ok_hdr, hdr = _verify_header_ocr(els_chat, w, h, contact)
    if not ok_hdr and use_vlm:
        vres = _vlm_verify_chat(img_chat, platform, contact, message)
        if vres.get("header_ok"):
            ok_hdr, hdr = True, str(vres.get("header") or hdr)
    if not ok_hdr:
        return {"ok": False, "reason": "header_mismatch", "detail": f"点中 {matched!r} 但顶栏为 {hdr!r}"}

    if dry_run:
        return {"ok": True, "delivery": "dry_run", "matched": matched, "header": hdr}

    # 聚焦输入框（若微信处在「按住说话」语音模式，先点左下角键盘切换图标）
    if platform == "wechat" and any("按住" in e.text and "说话" in e.text for e in els_chat if e.center[1] > int(h * 0.85)):
        ex.tap(int(w * 0.065), int(h * 0.968))
        time.sleep(0.45)

    ex.prepare_input()
    input_xy = (int(w * 0.45), int(h * 0.968)) if platform == "wechat" else (int(w * 0.42), int(h * 0.945))
    ex.tap(*input_xy)
    time.sleep(0.45)
    ex.text(message)
    time.sleep(0.6)

    img_typed = ex.screencap()
    els_typed = _ocr(ocr, img_typed)
    send_xy, actual_text = _find_send_and_input_ocr(els_typed, w, h)
    # 若微信输入框为空（常见于该聊天停在「按住说话」语音模式，OCR 未识别提示字），点左下角切换键盘重试一次
    if platform == "wechat" and not actual_text and send_xy is None:
        ex.tap(int(w * 0.065), int(h * 0.968))
        time.sleep(0.45)
        ex.prepare_input()
        ex.tap(*input_xy)
        time.sleep(0.45)
        ex.text(message)
        time.sleep(0.6)
        img_typed = ex.screencap()
        els_typed = _ocr(ocr, img_typed)
        send_xy, actual_text = _find_send_and_input_ocr(els_typed, w, h)
    text_ok = _text_similar(actual_text, message)
    if not text_ok and use_vlm:
        vres = _vlm_verify_chat(img_typed, platform, contact, message)
        if vres.get("text_ok"):
            text_ok = True
            actual_text = str(vres.get("input_text") or actual_text)
        if send_xy is None and isinstance(vres.get("send_point"), list) and len(vres["send_point"]) == 2:
            send_xy = (int(float(vres["send_point"][0]) * w), int(float(vres["send_point"][1]) * h))

    if not text_ok:
        return {"ok": False, "reason": "input_text_mismatch", "detail": f"输入框核对不符：{actual_text!r}"}

    if mode == "draft":
        # 收起键盘并退回主界面（微信/QQ 自动保存输入框草稿）
        if platform == "wechat":
            _back_to_wechat_main(ex, ocr)
        else:
            _back_to_qq_main(ex, ocr, tab="联系人")
        return {"ok": True, "delivery": "draft_saved", "matched": matched, "header": hdr, "input_text": actual_text}

    if send_xy is None:
        return {"ok": False, "reason": "send_button_not_found", "detail": "未找到发送按钮"}
    ex.tap(*send_xy)
    time.sleep(0.95)
    delivery, note = _detect_delivery_status(_ocr(ocr, ex.screencap()))
    return {"ok": True, "delivery": delivery, "note": note, "matched": matched, "header": hdr}


# --------------------------------------------------------------------------- #
# 0 点快速发送：从聊天列表顶部顺着 [草稿] 向下扫（不再滚底 150 屏）
# --------------------------------------------------------------------------- #
def _find_visible_drafts(
    platform: str,
    els,
    w: int,
    h: int,
    roster: dict[str, str],
    processed_norm: set[str],
) -> list[tuple[str, str, int, int]]:
    """识别当前聊天列表屏里属于我们待发清单的草稿行，返回 [(contact, message, tap_x, tap_y)]（从上到下）。"""
    # 先找出所有疑似草稿预览行：微信必含「草稿」或匹配文案关键词；QQ 预览含「草稿」或匹配文案前几个字
    hits: list[tuple[str, str, int, int]] = []
    seen_here: set[str] = set()
    sorted_els = sorted(els, key=lambda e: (e.center[1], e.center[0]))

    for e in sorted_els:
        py = e.center[1]
        if py < int(h * 0.10) or py > int(h * 0.91) or e.center[0] > int(w * 0.78):
            continue
        prev = e.text.strip()
        if not prev:
            continue
        is_draft_hint = (
            "草稿" in prev
            or "新年" in prev
            or "новым" in prev.lower()
            or "おめでとう" in prev
        )
        if not is_draft_hint:
            continue

        # 找该预览行正上方的会话标题行（同一会话内标题在预览上方 15~150px）
        above = [
            x for x in sorted_els
            if x.center[0] < int(w * 0.72)
            and py - int(h * 0.055) <= x.center[1] <= py - int(h * 0.010)
            and x.text.strip()
            and "草稿" not in x.text
        ]
        if not above:
            continue
        title_el = max(above, key=lambda x: x.center[1])
        title = title_el.text.strip()
        prev_clean = re.sub(r"^\[?\s*草稿\s*\]?", "", prev).strip("[]［］【】 ")
        # 必须同时满足：会话标题匹配目标联系人 且 预览文字匹配该联系人的预期文案（杜绝误点群聊/QQ运动广告）
        matched_contact = None
        for cname, cmsg in roster.items():
            if _norm(cname) in processed_norm or _norm(cname) in seen_here:
                continue
            if _names_match(cname, title) and (_text_similar(prev_clean, cmsg) or _text_similar(prev, cmsg)):
                matched_contact = cname
                break
        if matched_contact is None:
            continue
        seen_here.add(_norm(matched_contact))
        tap_y = int((title_el.center[1] + py) / 2)
        hits.append((matched_contact, roster[matched_contact], int(w * 0.35), tap_y))

    hits.sort(key=lambda t: t[3])
    return hits


def run_send_drafts_worker(
    platform: str,
    serial: str,
    roster: dict[str, str],
    *,
    adb_path: str,
    out_dir: Path,
    dry_run: bool,
    use_vlm: bool,
    limit: int,
    delay_min: float,
    delay_max: float,
    batch_size: int,
    batch_pause: float,
) -> dict[str, Any]:
    ex = AdbExecutor(serial=serial, adb_path=adb_path)
    ex.keep_awake()
    ocr = RapidOcrEngine(min_score=0.50)

    sent_path = out_dir / ("dryrun_sent.jsonl" if dry_run else "sent.jsonl")
    failed_path = out_dir / ("dryrun_failed.jsonl" if dry_run else "failed.jsonl")
    blocked_path = out_dir / "blocked.jsonl"

    already_sent = set() if dry_run else _load_keys(sent_path)
    processed_norm = {_norm(c) for p, c in already_sent if p == platform}
    stats: dict[str, Any] = {"platform": platform, "total": len(roster), "ok": 0, "blocked": [], "deleted": [], "failed": []}
    rng = random.Random()

    try:
        w, h = _back_to_wechat_main(ex, ocr) if platform == "wechat" else _back_to_qq_main(ex, ocr, tab="消息")
        _jump_to_list_top(platform, ex, ocr, w, h)
        print(f"[{platform}] 已回到消息列表顶部，待发草稿池 {len(roster)} 人（跳过已发 {len(processed_norm)} 人）", flush=True)

        empty_pages = 0
        seen_any_draft = False
        prev_sig = ""
        stagnant = 0
        count = 0
        while True:
            if limit > 0 and count >= limit:
                break
            img = ex.screencap()
            els = _ocr(ocr, img)
            sig = "|".join(e.text.strip() for e in els if int(h * 0.10) <= e.center[1] <= int(h * 0.90))
            visible = _find_visible_drafts(platform, els, w, h, roster, processed_norm)
            if not visible:
                if sig == prev_sig:
                    stagnant += 1
                    if stagnant >= 2:
                        break
                else:
                    stagnant = 0
                prev_sig = sig
                empty_pages += 1
                # 还没进入草稿区时（顶部可能有白天活跃的群聊）允许最多向下寻找 15 屏；
                # 进入草稿区后再连续 6 屏无未发草稿即可收工。
                max_empty = 6 if seen_any_draft else 15
                if empty_pages >= max_empty:
                    break
                ex.swipe(w // 2, int(h * 0.78), w // 2, int(h * 0.28), ms=580)
                time.sleep(0.45)
                continue

            seen_any_draft = True
            empty_pages = 0
            stagnant = 0
            prev_sig = ""
            contact, message, tx, ty = visible[0]
            processed_norm.add(_norm(contact))
            count += 1
            t0 = time.monotonic()
            ts = _dt.datetime.now().isoformat(timespec="seconds")

            ex.tap(tx, ty)
            time.sleep(0.85)
            img_chat = ex.screencap()
            els_chat = _ocr(ocr, img_chat)

            # 若微信切到了语音模式，点一下键盘切回文字输入框露出草稿
            if platform == "wechat" and any("按住" in e.text and "说话" in e.text for e in els_chat if e.center[1] > int(h * 0.85)):
                ex.tap(int(w * 0.065), int(h * 0.968))
                time.sleep(0.45)
                img_chat = ex.screencap()
                els_chat = _ocr(ocr, img_chat)

            ok_hdr, hdr = _verify_header_ocr(els_chat, w, h, contact)
            send_xy, actual_text = _find_send_and_input_ocr(els_chat, w, h)
            text_ok = _text_similar(actual_text, message)

            if (not ok_hdr or not text_ok or send_xy is None) and use_vlm:
                vres = _vlm_verify_chat(img_chat, platform, contact, message)
                if not ok_hdr and vres.get("header_ok"):
                    ok_hdr, hdr = True, str(vres.get("header") or hdr)
                if not text_ok and vres.get("text_ok"):
                    text_ok, actual_text = True, str(vres.get("input_text") or actual_text)
                if send_xy is None and isinstance(vres.get("send_point"), list) and len(vres["send_point"]) == 2:
                    send_xy = (int(float(vres["send_point"][0]) * w), int(float(vres["send_point"][1]) * h))

            rec = {"ts": ts, "platform": platform, "serial": serial, "contact": contact, "message": message, "header": hdr}
            if not ok_hdr or not text_ok or (not dry_run and send_xy is None):
                reason = "header_mismatch" if not ok_hdr else ("draft_text_mismatch" if not text_ok else "send_button_not_found")
                _ensure_back_on_list(platform, ex, ocr, h)
                elapsed = round(time.monotonic() - t0, 2)
                _append_jsonl(failed_path, {**rec, "ok": False, "reason": reason, "input_text": actual_text, "elapsed_s": elapsed})
                stats["failed"].append((contact, reason))
                print(f"[{platform}] (#{count}) ❌ 跳过：{contact} | {reason} (顶栏={hdr!r}, 读到={actual_text!r}, {elapsed}s)", flush=True)
                continue

            if dry_run:
                _ensure_back_on_list(platform, ex, ocr, h)
                elapsed = round(time.monotonic() - t0, 2)
                _append_jsonl(sent_path, {**rec, "ok": True, "delivery": "dry_run", "elapsed_s": elapsed})
                stats["ok"] += 1
                print(f"[{platform}] (#{count}) ✅ DRY-RUN：{contact} (顶栏={hdr!r}, 草稿吻合, {elapsed}s)", flush=True)
                continue

            ex.tap(*send_xy)
            time.sleep(0.95)
            delivery, note = _detect_delivery_status(_ocr(ocr, ex.screencap()))
            _ensure_back_on_list(platform, ex, ocr, h)
            elapsed = round(time.monotonic() - t0, 2)
            rec.update({"ok": True, "delivery": delivery, "note": note, "elapsed_s": elapsed})
            _append_jsonl(sent_path, rec)

            if delivery == "blocked":
                stats["blocked"].append((contact, note))
                _append_jsonl(blocked_path, rec)
                print(f"[{platform}] (#{count}) 🚫 被拉黑：{contact} | {note} ({elapsed}s)", flush=True)
            elif delivery == "deleted":
                stats["deleted"].append((contact, note))
                _append_jsonl(blocked_path, rec)
                print(f"[{platform}] (#{count}) ⚠ 被删好友：{contact} | {note} ({elapsed}s)", flush=True)
            else:
                stats["ok"] += 1
                print(f"[{platform}] (#{count}) ✅ 已发送：{contact} ({elapsed}s)", flush=True)

            if batch_size > 0 and stats["ok"] > 0 and stats["ok"] % batch_size == 0:
                print(f"[{platform}] 已发送 {stats['ok']} 条，防风控休息 {batch_pause:.0f}s...", flush=True)
                time.sleep(batch_pause)
            elif delay_max > 0:
                time.sleep(rng.uniform(delay_min, delay_max))
    finally:
        ex.close()
    return stats


def run_contact_worker(
    platform: str,
    serial: str,
    tasks: list[dict[str, str]],
    *,
    adb_path: str,
    out_dir: Path,
    mode: str,
    dry_run: bool,
    use_vlm: bool,
    delay_min: float,
    delay_max: float,
    batch_size: int,
    batch_pause: float,
) -> dict[str, Any]:
    ex = AdbExecutor(serial=serial, adb_path=adb_path)
    ex.keep_awake()
    ocr = RapidOcrEngine(min_score=0.50)

    if mode == "draft":
        ok_path = out_dir / "draft_saved.jsonl"
        fail_path = out_dir / "draft_failed.jsonl"
    else:
        ok_path = out_dir / ("dryrun_sent.jsonl" if dry_run else "sent.jsonl")
        fail_path = out_dir / ("dryrun_failed.jsonl" if dry_run else "failed.jsonl")
    blocked_path = out_dir / "blocked.jsonl"

    stats: dict[str, Any] = {"platform": platform, "total": len(tasks), "ok": 0, "blocked": [], "deleted": [], "failed": []}
    rng = random.Random()
    try:
        for idx, row in enumerate(tasks, 1):
            contact = row["contact"].strip()
            message = row["message"].strip()
            ts = _dt.datetime.now().isoformat(timespec="seconds")
            t0 = time.monotonic()
            try:
                res = process_one_contact(platform, ex, ocr, contact, message, mode=mode, dry_run=dry_run, use_vlm=use_vlm)
            except Exception as exc:  # noqa: BLE001
                res = {"ok": False, "reason": "exception", "detail": str(exc)}
            elapsed = round(time.monotonic() - t0, 2)
            rec = {"ts": ts, "platform": platform, "serial": serial, "contact": contact, "message": message, "elapsed_s": elapsed, **res}

            if res.get("ok"):
                delivery = res.get("delivery", "ok")
                _append_jsonl(ok_path, rec)
                if delivery == "blocked":
                    stats["blocked"].append((contact, res.get("note", "")))
                    _append_jsonl(blocked_path, rec)
                    print(f"[{platform}] ({idx}/{len(tasks)}) 🚫 被拉黑：{contact} | {res.get('note')} ({elapsed}s)", flush=True)
                elif delivery == "deleted":
                    stats["deleted"].append((contact, res.get("note", "")))
                    _append_jsonl(blocked_path, rec)
                    print(f"[{platform}] ({idx}/{len(tasks)}) ⚠ 被删好友：{contact} | {res.get('note')} ({elapsed}s)", flush=True)
                else:
                    stats["ok"] += 1
                    tag = "DRY-RUN" if dry_run else ("已存草稿" if mode == "draft" else "已发送")
                    print(f"[{platform}] ({idx}/{len(tasks)}) ✅ {tag}：{contact} (顶栏={res.get('header')!r}, {elapsed}s)", flush=True)
            else:
                stats["failed"].append((contact, res.get("reason"), res.get("detail")))
                _append_jsonl(fail_path, rec)
                print(f"[{platform}] ({idx}/{len(tasks)}) ❌ 跳过：{contact} | {res.get('reason')}: {res.get('detail')} ({elapsed}s)", flush=True)

            if idx < len(tasks):
                if not dry_run and batch_size > 0 and idx % batch_size == 0:
                    print(f"[{platform}] 已连续处理 {idx} 人，防风控休息 {batch_pause:.0f}s...", flush=True)
                    time.sleep(batch_pause)
                elif delay_max > 0:
                    time.sleep(rng.uniform(delay_min, delay_max))
    finally:
        ex.close()
    return stats


def _wait_until(at_str: str) -> None:
    target = _dt.datetime.strptime(at_str, "%Y-%m-%d %H:%M:%S")
    while True:
        rem = (target - _dt.datetime.now()).total_seconds()
        if rem <= 0:
            print(f"\n🎆 已到定时时间 {at_str}，正式开跑！", flush=True)
            return
        if rem > 60:
            print(f"⏳ 距离 {at_str} 还有 {int(rem // 60)} 分 {int(rem % 60)} 秒...", flush=True)
            time.sleep(min(30.0, rem - 10.0))
        else:
            print(f"⏳ 倒计时 {rem:.1f} 秒...", flush=True)
            time.sleep(min(5.0, rem))


def main() -> int:
    p = argparse.ArgumentParser(description="微信 / QQ 双设备并发个性化存草稿与批量发送器")
    p.add_argument("--csv", default=".phonepilot/contacts/all_contacts.csv", help="联系人与文案 CSV 路径")
    p.add_argument("--adb-path", default="adb", help="adb 可执行文件路径")
    p.add_argument("--wechat-serial", help="覆盖微信设备序列号")
    p.add_argument("--qq-serial", help="覆盖 QQ 设备序列号")
    p.add_argument("--platform", choices=["all", "wechat", "qq"], default="all", help="运行平台")
    p.add_argument("--mode", choices=["direct", "draft", "send-drafts"], default="direct", help="direct=搜人直发；draft=存草稿；send-drafts=从顶部扫草稿直发")
    p.add_argument("--send-from-list", action="store_true", help="兼容别名，等价于 --mode send-drafts")
    p.add_argument("--dry-run", action="store_true", help="预演模式：只定位和核对，绝不输入也不点发送")
    p.add_argument("--no-vlm", action="store_true", help="禁用 DeepSeek 多模态兜底（仅纯本地 OCR）")
    p.add_argument("--limit", type=int, default=0, help="每个平台最多处理前 N 人（0=不限）")
    p.add_argument("--only-contact", help="逗号分隔，仅处理指定联系人")
    p.add_argument("--force", action="store_true", help="忽略已有进度记录重新执行")
    p.add_argument("--delay-min", type=float, default=0.8, help="条间最短随机间隔秒数")
    p.add_argument("--delay-max", type=float, default=1.8, help="条间最长随机间隔秒数")
    p.add_argument("--batch-size", type=int, default=35, help="每发多少人休息一次（0=不休息）")
    p.add_argument("--batch-pause", type=float, default=10.0, help="分批休息秒数")
    p.add_argument("--at", help='定时开跑本地时间，格式 "YYYY-MM-DD HH:MM:SS"')
    p.add_argument("--out-dir", default=".phonepilot/contacts", help="日志与统计输出目录")
    args = p.parse_args()

    mode = "send-drafts" if args.send_from_list else args.mode
    csv_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    if not csv_path.is_file():
        print(f"找不到清单文件：{csv_path}")
        return 1

    all_rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8-sig", newline="")))
    only_set = {x.strip() for x in args.only_contact.split(",") if x.strip()} if args.only_contact else None
    done_file = out_dir / ("draft_saved.jsonl" if mode == "draft" else "sent.jsonl")
    done_keys = set() if (args.force or args.dry_run) else _load_keys(done_file)

    by_platform: dict[str, list[dict[str, str]]] = {"wechat": [], "qq": []}
    serials: dict[str, str] = {}
    for r in all_rows:
        plat = (r.get("platform") or "").strip().lower()
        if plat not in by_platform or (args.platform != "all" and plat != args.platform):
            continue
        contact, msg = (r.get("contact") or "").strip(), (r.get("message") or "").strip()
        if not contact or not msg:
            continue
        if only_set and not any(o in contact for o in only_set):
            continue
        if r.get("serial") and plat not in serials:
            serials[plat] = r["serial"].strip()
        if mode != "send-drafts" and (plat, contact) in done_keys:
            continue
        by_platform[plat].append(r)

    if args.wechat_serial:
        serials["wechat"] = args.wechat_serial
    if args.qq_serial:
        serials["qq"] = args.qq_serial

    for plat in list(by_platform.keys()):
        if mode != "send-drafts" and args.limit > 0:
            by_platform[plat] = by_platform[plat][: args.limit]
        if not by_platform[plat]:
            del by_platform[plat]

    if not by_platform:
        print("没有待处理的联系人。")
        return 0

    print(f"模式={mode} dry_run={args.dry_run} vlm={not args.no_vlm} 待处理：", {k: len(v) for k, v in by_platform.items()}, flush=True)
    if args.at:
        _wait_until(args.at)

    t0 = time.monotonic()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(by_platform)) as pool:
        futs = []
        for plat, tasks in by_platform.items():
            ser = serials.get(plat)
            if not ser:
                print(f"⚠ 平台 {plat} 缺少设备序列号，跳过")
                continue
            if mode == "send-drafts":
                roster = {r["contact"].strip(): r["message"].strip() for r in tasks}
                futs.append(pool.submit(
                    run_send_drafts_worker, plat, ser, roster,
                    adb_path=args.adb_path, out_dir=out_dir, dry_run=args.dry_run,
                    use_vlm=not args.no_vlm, limit=args.limit,
                    delay_min=args.delay_min, delay_max=args.delay_max,
                    batch_size=args.batch_size, batch_pause=args.batch_pause,
                ))
            else:
                futs.append(pool.submit(
                    run_contact_worker, plat, ser, tasks,
                    adb_path=args.adb_path, out_dir=out_dir, mode=mode, dry_run=args.dry_run,
                    use_vlm=not args.no_vlm,
                    delay_min=0.3 if args.dry_run else args.delay_min,
                    delay_max=0.6 if args.dry_run else args.delay_max,
                    batch_size=args.batch_size, batch_pause=args.batch_pause,
                ))
        for fut in futs:
            results.append(fut.result())

    print(f"\n================ 执行汇总（总耗时 {time.monotonic() - t0:.1f}s） ================", flush=True)
    for st in results:
        print(
            f"[{st['platform']}] 总计 {st['total']} | 成功 {st['ok']} | "
            f"被拉黑 {len(st['blocked'])} | 被删好友 {len(st['deleted'])} | 跳过/失败 {len(st['failed'])}"
        )
        if st["blocked"]:
            print("  🚫 被拉黑：", [b[0] for b in st["blocked"]])
        if st["deleted"]:
            print("  ⚠ 被删好友：", [d[0] for d in st["deleted"]])
        if st["failed"]:
            print("  ❌ 跳过/失败：", st["failed"])
    print("============================================================", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
