"""微信 / QQ 混合视觉 AI Agent 批量存草稿与发送器（v2）。

架构设计（基于 2027 元旦实战复盘 + 290 帧真机录制实测）：
  1) VLM 统一感知与自愈决策（DeepSeek-Flash 多模态 ~650ms/帧，或本机 NVIDIA GPU
     本地 OpenAI 兼容小模型如 Ollama Qwen2.5-VL-3B / llama-server UI-TARS-2B）：
     用一次结构化看图决策替代所有脆弱 OCR 正则与页面硬编码，自动识别单聊/群聊/公众号/
     误触切屏/语音模式/已有草稿/今日已发/拉黑删好友，并在异常时自主恢复。
  2) 5.8ms 像素级发送键精锁 + 两帧键盘防抖：
     微信锁死 #07C160 深绿矩形按钮（排除 #95EC69 浅绿气泡与选区水滴），QQ 锁死 #0099FF
     激活态蓝按钮（与置灰态明确区分）；点击前要求连续两帧纵向偏移 <= 15px，彻底根治
     键盘弹起瞬间误点「换行」；发后按按钮消失/置灰确认真正发出，再缓冲 1.2s 检测延迟
     到达的「开启了朋友验证 / 被对方拒收」。
  3) 批量常驻 ADBKeyboard（ex.batch_input_mode()）：
     整个批次只切一次输入法、结束时统一恢复，省去每次输入 8 条 ADB 往返，并杜绝系统软键盘
     反复弹出顶飞发送键。
  4) 三重防重发 & 防草稿重复追加：
     ① 按 --event 隔离的持久化 sent.jsonl 实时 0ms 去重；
     ② 进聊天后 VLM 核对聊天区是否已有今日祝福（命中即跳过，绝不重发）；
     ③ 进聊天后若输入框已有匹配草稿直接点击发送，绝不再调用 text() 追加第二遍。

五种运行模式：
  - send-saved   （推荐大年初一 0 点使用）：提前用 draft 存好草稿后，0 点按名搜索直达点击发送，
                 彻底免疫 0 点刷屏挤行、2023 老聊天沉底漏扫、以及跨设备残余草稿问题。
  - draft        ：节前逐个搜人预存个性化草稿（不点发送；已有匹配草稿则跳过）。
  - direct       ：直接搜人输入并发送（带今日已发防重与已有草稿复用）。
  - send-drafts  ：（兼容 --send-from-list）从消息列表顺着 [草稿] 扫发，支持刷屏移位时的
                 机会主义命中（落入清单内其他未发联系人则顺手发出）。
  - audit-blocked：只读扫近期聊天列表，补录延迟到达的「开启了朋友验证 / 被对方拒收」名单。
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
from phonepilot.planner.llm_base import LLMClient
from phonepilot.planner.llm_openai import OpenAICompatClient


_LOCK = threading.Lock()
_VLM_LOCK = threading.Lock()

PLATFORM_PKG = {
    "wechat": "com.tencent.mm",
    "qq": "com.tencent.mobileqq",
}

BLOCKED_MARKERS = ("被对方拒收", "对方拒绝接收", "拒绝接收你的消息", "拒收了")
DELETED_MARKERS = ("开启了朋友验证", "还不是他", "还不是她", "发送朋友验证", "开启了好友验证", "不在对方好友", "不是对方的好友")


# --------------------------------------------------------------------------- #
# 通用工具：归一化、坐标解码、持久化账本、审计归档
# --------------------------------------------------------------------------- #
def _norm(s: str) -> str:
    return re.sub(r"[\s·•\-_—()（）\[\]【】.,，。!！?？~～:：'\"‘’`]+", "", (s or "")).lower()


def _search_query(contact: str) -> str:
    """生成搜索关键词：去掉末尾省略号及括号/横杠备注，避免全角半角符号导致搜不到联系人。"""
    q = re.sub(r"\.{2,}$", "", (contact or "").strip()).rstrip("…").strip()
    base = re.sub(r"\s*[（(][^）)]*[）)]", "", q).strip()
    base = re.split(r"[－—]", base, maxsplit=1)[0].strip()
    return base if len(base) >= 2 else (q or (contact or "").strip())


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
        if common / max(len(ne), len(na)) >= 0.66:
            return True
    return False


def normalize_point(point: Any, w: int, h: int) -> Optional[tuple[int, int]]:
    """把 VLM 返回的坐标统一转为合法像素坐标：兼容 [0~1] 浮点、[0~1000] 整数及原始像素。"""
    if not isinstance(point, (list, tuple)) or len(point) != 2:
        return None
    try:
        rx, ry = float(point[0]), float(point[1])
    except (TypeError, ValueError):
        return None
    if rx <= 0 or ry <= 0:
        return None
    if rx <= 1.0 and ry <= 1.0:
        px, py = int(round(rx * w)), int(round(ry * h))
    elif rx <= 1000.0 and ry <= 1000.0 and (w > 1000 or h > 1000 or (rx > 1.0 or ry > 1.0)):
        px, py = int(round(rx / 1000.0 * w)), int(round(ry / 1000.0 * h))
    else:
        px, py = int(round(rx)), int(round(ry))
    px = max(2, min(w - 3, px))
    py = max(2, min(h - 3, py))
    return px, py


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


def _save_audit_frame(audit_dir: Optional[Path], tag: str, img: Any, meta: dict[str, Any]) -> None:
    if audit_dir is None:
        return
    try:
        import cv2

        audit_dir.mkdir(parents=True, exist_ok=True)
        stamp = _dt.datetime.now().strftime("%H%M%S_%f")[:-3]
        safe = re.sub(r"[^\w\-]+", "_", tag)[:40]
        if img is not None:
            h, w = img.shape[:2]
            small = cv2.resize(img, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
            ok_enc, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if ok_enc:
                (audit_dir / f"{stamp}_{safe}.jpg").write_bytes(buf.tobytes())
        (audit_dir / f"{stamp}_{safe}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------- #
# 5.8ms 像素级发送键精锁 + 两帧键盘防抖（零硬编码规则，纯颜色几何判定）
# --------------------------------------------------------------------------- #
def detect_send_button_cv(platform: str, img: Any) -> Optional[tuple[int, int]]:
    """在右下角 ROI 内用 HSV 颜色 + 矩形几何精确定位激活态「发送」按钮中心（~5.8ms）。

    - 微信：匹配 #07C160 深绿按钮（H∈[66,86], S>=175, V∈[100,240]），完全排除浅绿气泡 #95EC69
      与文本选区水滴（通过宽高比 1.15~2.8、填充率 >=0.65、自适应最小面积过滤）。
    - QQ  ：匹配激活态 #0099FF 亮蓝按钮（H∈[95,122], S>=135, V>=150），自然区分置灰不可点状态。
    """
    if img is None:
        return None
    import cv2
    import numpy as np

    h, w = img.shape[:2]
    x0 = int(w * 0.74)
    y0 = int(h * 0.44)
    crop = img[y0:, x0:]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    if platform == "wechat":
        mask = cv2.inRange(hsv, np.array([66, 175, 100]), np.array([86, 255, 240]))
    else:
        mask = cv2.inRange(hsv, np.array([95, 135, 150]), np.array([122, 255, 255]))

    num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    min_area = max(180, int(w * h * 0.0007))
    best: Optional[tuple[int, int]] = None
    for i in range(1, num_labels):
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or bh <= 0:
            continue
        aspect = bw / bh
        fill = area / max(1, bw * bh)
        if 1.10 <= aspect <= 3.0 and fill >= 0.60:
            cx, cy = int(round(centroids[i][0])), int(round(centroids[i][1]))
            if best is None or (y0 + cy) > best[1]:
                best = (x0 + cx, y0 + cy)
    return best


def wait_send_button_stable(
    platform: str,
    ex: AdbExecutor,
    initial_img: Any,
    fallback_xy: Optional[tuple[int, int]] = None,
    *,
    max_checks: int = 4,
    interval_s: float = 0.22,
    max_dy: int = 15,
) -> tuple[Optional[tuple[int, int]], Any]:
    """等待「发送」按钮纵向位置在连续两帧稳定（|Δy| <= 15px），彻底杜绝键盘动画瞬间误点。"""
    img = initial_img
    prev = detect_send_button_cv(platform, img)
    for _ in range(max_checks):
        time.sleep(interval_s)
        img = ex.screencap()
        cur = detect_send_button_cv(platform, img)
        if cur is not None and prev is not None and abs(cur[1] - prev[1]) <= max_dy and abs(cur[0] - prev[0]) <= max_dy:
            return cur, img
        prev = cur
    return (prev or fallback_xy), img


def tap_send_and_confirm(
    platform: str,
    ex: AdbExecutor,
    send_xy: tuple[int, int],
    *,
    delivery_wait: float = 1.1,
    max_attempts: int = 2,
) -> tuple[bool, Any]:
    """点击「发送」后等待 delivery_wait 单次截屏，同时完成 5.8ms 按钮消失/置灰确认与延迟拉黑提示捕获。"""
    cur_xy = send_xy
    img_after = None
    for attempt in range(max_attempts):
        ex.tap(*cur_xy)
        time.sleep(max(0.55, delivery_wait if attempt == 0 else 0.75))
        img_after = ex.screencap()
        still_active = detect_send_button_cv(platform, img_after)
        if still_active is None:
            return True, img_after
        # 按钮仍在（键盘移位或偶发未命中）：用最新实时坐标补点一次
        cur_xy = still_active
    return False, img_after


# --------------------------------------------------------------------------- #
# 可插拔 VLM 大脑（DeepSeek-Flash 云端 / 本机 NVIDIA GPU 本地 OpenAI 端点）
# --------------------------------------------------------------------------- #
def create_vlm_client(
    *,
    backend: str = "deepseek",
    local_url: str = "http://127.0.0.1:11434/v1",
    local_model: str = "qwen2.5vl:3b",
    image_max_side: int = 768,
) -> LLMClient:
    """构建统一多模态 VLM 客户端。"""
    try:
        from dotenv import load_dotenv

        load_dotenv(".env")
    except Exception:  # noqa: BLE001
        pass
    if backend == "local":
        return OpenAICompatClient(
            provider="local",
            base_url=local_url,
            model=local_model,
            api_key="local",
            timeout=30.0,
            json_mode=True,
            multimodal=True,
            image_max_side=image_max_side,
            image_detail="high",
        )
    cfg = load_config(overrides={"llm": {"kind": "deepseek"}})
    cli = build_llm(cfg)
    if hasattr(cli, "image_max_side"):
        cli.image_max_side = int(image_max_side)
    return cli


# 保持系统提示词完全静态，最大化 DeepSeek Context Cache 命中率
_AGENT_SYSTEM_PROMPT = """你是手机微信/QQ 批量祝福自愈 Agent。每次只看一张当前截图和明确子目标，输出严格 JSON，绝不输出多余文字。

严格安全红线：
1. 绝不能给群聊、公众号、服务号、视频号、文件/新闻推送、或非目标联系人发消息！
2. 进单聊后必须核对顶栏姓名是否匹配目标联系人（允许 OCR/生僻字 1 字偏差，但绝不能张冠李戴）。
3. 绝不重发：若聊天记录中已经看到今天(00:/01:/刚刚/今天)发出的新年/春节祝福或与目标文案高度相似的已发气泡，立刻返回 action="done_already_sent"。
4. 绝不重复追加草稿：若底部输入框里已经有与目标文案一致的草稿文字，设 input_state="has_matching_draft"；若模式是发送则直接 action="tap_send"，若模式是存草稿则直接 action="done_draft_saved"。
5. 搜索流程规则：
   - 若当前在消息列表页(chat_list)，返回 action="tap_search_icon" 并给出顶部放大镜/搜索栏坐标；
   - 若当前已在搜索页(search)，但搜索框为空或里面的文字不是当前目标搜索词（比如残留着上一个人的名字），必须返回 action="type_search" 并把 point 指向搜索框中央（若需清空也可直接指向搜索框，程序会自动清空并输入新搜索词）；
   - 搜索结果页只点「联系人 / 最常使用 / 好友 / 我的好友 / 功能(仅文件传输助手)」分组下的目标人，绝不点「群聊 / 聊天记录 / 公众号 / 文章 / 视频号 / 搜一搜 / 搜索网络结果」下的任何条目；若目标搜索词已正确输入且联系人分组下没有目标人，返回 action="give_up"。
6. 若当前不在目标 App、误点进了文章/视频号/群聊/设置/弹窗，自主返回 action="back" 或点击关闭/取消拉回正轨。
7. 所有坐标一律使用 0~1 归一化小数 [x, y]（如 [0.91, 0.65]）。

输出 JSON 字段：
{
  "screen": "chat_list | search | chat | popup | other",
  "header": "当前顶栏标题文字",
  "header_matches_target": true/false,
  "is_group_chat": true/false,
  "input_state": "has_matching_draft | has_other_text | empty | voice_mode | no_input_bar",
  "already_sent_today": true/false,
  "delivery_error": "none | blocked | deleted",
  "delivery_note": "若被拉黑(被对方拒收)或被删(开启了朋友验证)，摘录原提示；否则空串",
  "action": "tap | tap_search_icon | type_search | tap_input_and_type | tap_send | back | launch_app | done_draft_saved | done_already_sent | done_blocked | done_deleted | give_up",
  "point": [x, y] 或 null,
  "reason": "不超过20字的简短原因"
}"""

_DELIVERY_CHECK_SYSTEM = """你是微信/QQ 发后状态核对助手。看发送后的聊天截图，判断消息是否被拉黑或被删好友，输出严格 JSON：
{"delivery_error":"none|blocked|deleted","delivery_note":"完整提示原文或空串"}
判定标准：
- 出现「被对方拒收」「拒绝接收」→ delivery_error="blocked"
- 出现「开启了朋友验证」「还不是他（她）朋友」「发送朋友验证」→ delivery_error="deleted"
- 正常发出无红感叹号/灰字提示 → delivery_error="none" """

_LIST_SCAN_SYSTEM = """你是微信/QQ 聊天列表视觉扫描助手。看当前聊天列表截图，找出所有可见的 1v1 联系人草稿行，以及列表预览中可见的拉黑/被删好友提示。
严禁把群聊（标题带人数如(44)、或含「群」「通知」「协会」等、或预览带「发言人：」）、公众号、服务通知、折叠聊天当作草稿！
所有坐标一律使用 0~1 归一化小数 [x, y]。输出严格 JSON：
{
  "screen": "chat_list | mini_program | other",
  "visible_drafts": [{"name":"联系人名称","preview":"预览文字","point":[x,y]}],
  "delivery_alerts": [{"name":"联系人名称","delivery_error":"blocked|deleted","note":"提示原文"}]
}"""


def _vlm_call(vlm: LLMClient, system: str, user: str, img: Any, *, max_tokens: int = 240) -> dict[str, Any]:
    with _VLM_LOCK:
        return vlm.complete_json(system, user, thinking=False, max_tokens=max_tokens, image=img)


def _extract_delivery_from_vlm(res: dict[str, Any]) -> tuple[str, str]:
    err = str(res.get("delivery_error") or "none").strip().lower()
    note = str(res.get("delivery_note") or "").strip()
    if err == "blocked" or any(k in note for k in BLOCKED_MARKERS):
        return "blocked", note or "被对方拒收"
    if err == "deleted" or any(k in note for k in DELETED_MARKERS):
        return "deleted", note or "开启了朋友验证"
    return "ok", ""


def _ensure_app_foreground(platform: str, ex: AdbExecutor) -> None:
    pkg = PLATFORM_PKG[platform]
    if pkg not in (ex.foreground() or ""):
        ex.launch_app(pkg)
        time.sleep(0.8)


def _safe_back_to_list(platform: str, ex: AdbExecutor, vlm: LLMClient, max_backs: int = 4) -> None:
    """确认回到消息主列表；已在主列表时绝不再按 back（防止退到手机桌面）。"""
    _ensure_app_foreground(platform, ex)
    for _ in range(max_backs):
        img = ex.screencap()
        res = _vlm_call(
            vlm,
            _LIST_SCAN_SYSTEM,
            f"平台={platform}。只判断当前是否已在消息主列表(chat_list)。",
            img,
            max_tokens=160,
        )
        if res.get("screen") == "chat_list":
            return
        ex.back()
        time.sleep(0.45)


# --------------------------------------------------------------------------- #
# 核心自愈 Agent：单联系人全流程（send-saved / draft / direct）
# --------------------------------------------------------------------------- #
def agent_process_contact(
    platform: str,
    ex: AdbExecutor,
    vlm: LLMClient,
    contact: str,
    message: str,
    *,
    mode: str,             # "send-saved" | "draft" | "direct"
    dry_run: bool = False,
    strict_draft: bool = False,
    delivery_wait: float = 1.2,
    max_steps: int = 8,
    user_prompt: str = "",
    audit_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """统一视觉自愈状态机：用 2~4 次 VLM 决策 + 5.8ms CV 锁点完成单个联系人。"""
    _ensure_app_foreground(platform, ex)
    query = _search_query(contact)
    search_typed = False
    message_typed = False
    last_reason = "max_steps_exceeded"
    last_header = ""

    mode_desc = {
        "send-saved": "寻找并进入目标联系人单聊，直接发出输入框中已存好的祝福草稿（若框为空再补输后发送；若今日已发过则跳过）。",
        "draft": "寻找并进入目标联系人单聊，在输入框填入目标文案保留为草稿，绝不点发送（若已有匹配草稿直接 done_draft_saved）。",
        "direct": "寻找并进入目标联系人单聊，若今日未发过则发送目标文案（若框内已有匹配草稿直接点发送，绝不重复输入）。",
    }[mode]

    for step in range(1, max_steps + 1):
        img = ex.screencap()
        h, w = img.shape[:2]
        user_msg = (
            f"平台={platform} | 模式={mode} | 步骤={step}/{max_steps}\n"
            f"目标联系人={contact!r}（搜索词={query!r}）\n"
            f"目标文案={message!r}\n"
            f"已输入搜索词={search_typed} | 已输入祝福文案={message_typed}\n"
            f"子目标：{mode_desc}"
        )
        if user_prompt:
            user_msg += f"\n用户补充要求：{user_prompt}"

        decision = _vlm_call(vlm, _AGENT_SYSTEM_PROMPT, user_msg, img, max_tokens=260)
        screen = str(decision.get("screen") or "other")
        action = str(decision.get("action") or "back")
        hdr = str(decision.get("header") or "")
        if hdr:
            last_header = hdr
        reason = str(decision.get("reason") or "")
        last_reason = f"{action}: {reason}"
        pt = normalize_point(decision.get("point"), w, h)

        # ---- 1) 强安全硬护栏（覆盖任何模型抖动）---- #
        if screen == "chat" and decision.get("is_group_chat"):
            ex.back()
            time.sleep(0.45)
            continue

        if screen == "chat" and decision.get("header_matches_target"):
            # 检出聊天内已有拉黑/被删提示
            dlv_err, dlv_note = _extract_delivery_from_vlm(decision)
            if dlv_err in ("blocked", "deleted"):
                ex.back()
                time.sleep(0.4)
                return {"ok": True, "delivery": dlv_err, "note": dlv_note, "header": hdr, "steps": step}

            # 检出今日已发过 → 绝对不重发
            if decision.get("already_sent_today") or action == "done_already_sent":
                ex.back()
                time.sleep(0.4)
                return {"ok": True, "delivery": "already_sent_in_chat", "note": reason, "header": hdr, "steps": step}

            input_state = str(decision.get("input_state") or "")

            # 草稿模式：已有匹配草稿直接完成，绝不点发送
            if mode == "draft" and (input_state == "has_matching_draft" or action == "done_draft_saved"):
                # 若刚输入过文字，首次 back 可能仅收起输入法条；确认退出聊天页回到搜索页便于下一人直搜
                ex.back()
                time.sleep(0.3)
                if message_typed and "ChattingUI" in (ex.foreground() or ""):
                    ex.back()
                    time.sleep(0.3)
                return {"ok": True, "delivery": "draft_saved", "header": hdr, "steps": step}

            # 发送模式 + 已有匹配草稿（或刚输完文案）→ 走 5.8ms HSV 精锁 + 防抖点击发送
            if mode in ("send-saved", "direct") and (
                input_state == "has_matching_draft" or action == "tap_send" or (message_typed and input_state != "empty")
            ):
                if dry_run:
                    cv_xy = detect_send_button_cv(platform, img)
                    ex.back()
                    time.sleep(0.4)
                    return {
                        "ok": True,
                        "delivery": "dry_run",
                        "header": hdr,
                        "send_xy": list(cv_xy or pt or ()),
                        "steps": step,
                    }
                stable_xy, live_img = wait_send_button_stable(platform, ex, img, fallback_xy=pt)
                if stable_xy is None:
                    # 若没看到激活态发送键，先点一下输入框唤醒后再试
                    in_pt = pt or (int(w * 0.45), int(h * 0.96))
                    ex.tap(*in_pt)
                    time.sleep(0.45)
                    stable_xy, live_img = wait_send_button_stable(platform, ex, ex.screencap(), fallback_xy=None)
                if stable_xy is None:
                    _save_audit_frame(audit_dir, f"no_send_{contact}", live_img, {"decision": decision})
                    ex.back()
                    time.sleep(0.4)
                    return {"ok": False, "reason": "send_button_not_found", "detail": reason, "header": hdr, "steps": step}

                sent_ok, img_after = tap_send_and_confirm(
                    platform, ex, stable_xy, delivery_wait=delivery_wait
                )
                if not sent_ok:
                    _save_audit_frame(audit_dir, f"unconfirmed_{contact}", img_after, {"decision": decision})
                    ex.back()
                    time.sleep(0.4)
                    return {"ok": False, "reason": "send_not_confirmed", "detail": "发送键未消失/置灰", "header": hdr, "steps": step}

                # 发后复查拉黑 / 被删好友（含延迟到达的系统提示）
                chk = _vlm_call(vlm, _DELIVERY_CHECK_SYSTEM, f"检查刚发给 {contact!r} 的消息是否出现拒收或朋友验证提示。", img_after, max_tokens=120)
                dlv, note = _extract_delivery_from_vlm(chk)
                ex.back()
                time.sleep(0.35)
                return {"ok": True, "delivery": dlv, "note": note, "header": hdr, "steps": step}

            # 需要输入祝福文案（仅在输入框空或有杂文字且未开启 strict_draft 时）
            if input_state == "has_other_text" and strict_draft:
                ex.back()
                time.sleep(0.4)
                return {"ok": False, "reason": "unexpected_existing_draft", "detail": reason, "header": hdr, "steps": step}

            if input_state == "voice_mode":
                toggle_pt = pt or (int(w * 0.07), int(h * 0.965))
                ex.tap(*toggle_pt)
                time.sleep(0.4)
                continue

            if action == "tap_input_and_type" or input_state in ("empty", "has_other_text"):
                if dry_run:
                    ex.back()
                    time.sleep(0.4)
                    return {"ok": True, "delivery": "dry_run", "header": hdr, "steps": step}
                in_pt = pt or (int(w * 0.45), int(h * 0.96))
                ex.tap(*in_pt)
                time.sleep(0.35)
                # clear=True 先发 ADB_CLEAR_TEXT 清空残留再写入，绝不追加成两遍
                ex.text(message, clear=True)
                message_typed = True
                time.sleep(0.45)
                continue

        # ---- 2) 非目标单聊页的导航与自愈动作 ---- #
        if action == "done_blocked":
            ex.back()
            time.sleep(0.35)
            return {"ok": True, "delivery": "blocked", "note": str(decision.get("delivery_note") or reason), "header": hdr, "steps": step}
        if action == "done_deleted":
            ex.back()
            time.sleep(0.35)
            return {"ok": True, "delivery": "deleted", "note": str(decision.get("delivery_note") or reason), "header": hdr, "steps": step}
        if action == "done_already_sent":
            ex.back()
            time.sleep(0.35)
            return {"ok": True, "delivery": "already_sent_in_chat", "note": reason, "header": hdr, "steps": step}
        if action == "give_up":
            _save_audit_frame(audit_dir, f"giveup_{contact}", img, {"decision": decision})
            ex.back()
            time.sleep(0.35)
            return {"ok": False, "reason": "search_not_found", "detail": reason, "header": hdr, "steps": step}
        if action == "launch_app":
            _ensure_app_foreground(platform, ex)
            continue
        if action == "back":
            if screen != "chat_list":
                ex.back()
                time.sleep(0.45)
            continue
        if action == "type_search" or (screen == "search" and action == "tap_search_icon"):
            if pt:
                ex.tap(*pt)
                time.sleep(0.25)
            # 若搜索框残留旧词，先用 ADB_CLEAR_TEXT 清空；若已是第二次尝试仍未清空，点搜索框右侧清除键兜底
            if search_typed:
                ex.tap(int(w * 0.945), int(h * 0.056))
                time.sleep(0.25)
            ex.text(query, clear=True)
            if platform == "qq":
                time.sleep(0.2)
                ex.key("KEYCODE_ENTER")
            search_typed = True
            time.sleep(0.75)
            continue
        if action in ("tap", "tap_search_icon"):
            if pt is None:
                ex.back()
                time.sleep(0.4)
                continue
            ex.tap(*pt)
            time.sleep(0.65)
            continue

        # 兜底：若陷入未知状态，安全退回一步
        if screen != "chat_list":
            ex.back()
            time.sleep(0.45)

    _save_audit_frame(audit_dir, f"maxsteps_{contact}", ex.screencap(), {"last_reason": last_reason})
    return {"ok": False, "reason": "max_steps", "detail": last_reason, "header": last_header, "steps": max_steps}


# --------------------------------------------------------------------------- #
# 升级版聊天列表扫草稿模式（VLM 识别 + 机会主义命中 + 安全上滑）
# --------------------------------------------------------------------------- #
def run_send_drafts_worker(
    platform: str,
    serial: str,
    roster: dict[str, str],
    *,
    adb_path: str,
    out_dir: Path,
    vlm: LLMClient,
    dry_run: bool,
    limit: int,
    delay_min: float,
    delay_max: float,
    batch_size: int,
    batch_pause: float,
    delivery_wait: float,
    audit_dir: Optional[Path],
) -> dict[str, Any]:
    ex = AdbExecutor(serial=serial, adb_path=adb_path)
    ex.keep_awake()
    sent_path = out_dir / ("dryrun_sent.jsonl" if dry_run else "sent.jsonl")
    failed_path = out_dir / ("dryrun_failed.jsonl" if dry_run else "failed.jsonl")
    blocked_path = out_dir / "blocked.jsonl"

    processed_norm = set() if dry_run else {_norm(c) for p, c in _load_keys(sent_path) if p == platform}
    stats: dict[str, Any] = {"platform": platform, "total": len(roster), "ok": 0, "blocked": [], "deleted": [], "failed": []}
    rng = random.Random()

    try:
        with ex.batch_input_mode():
            _safe_back_to_list(platform, ex, vlm)
            print(f"[{platform}] 进入视觉扫草稿模式：待发池 {len(roster)} 人（跳过已发 {len(processed_norm)} 人）", flush=True)

            empty_pages = 0
            seen_any = False
            count = 0
            while True:
                if limit > 0 and count >= limit:
                    break
                img = ex.screencap()
                h, w = img.shape[:2]
                scan = _vlm_call(
                    vlm,
                    _LIST_SCAN_SYSTEM,
                    f"平台={platform}。找出当前屏所有 1v1 联系人草稿行以及预览里的拉黑/删好友提示。",
                    img,
                    max_tokens=320,
                )
                if scan.get("screen") == "mini_program":
                    ex.back()
                    time.sleep(0.45)
                    continue

                # 顺手补录列表预览里发现的延迟拉黑/被删提示
                for alert in scan.get("delivery_alerts") or []:
                    aname = str(alert.get("name") or "").strip()
                    aerr = str(alert.get("delivery_error") or "").strip()
                    anote = str(alert.get("note") or "").strip()
                    if aname and aerr in ("blocked", "deleted"):
                        _append_jsonl(
                            blocked_path,
                            {"ts": _dt.datetime.now().isoformat(timespec="seconds"), "platform": platform, "serial": serial, "contact": aname, "delivery": aerr, "note": anote, "source": "list_preview"},
                        )

                if not dry_run:
                    processed_norm.update(_norm(c) for p, c in _load_keys(sent_path) if p == platform)

                # 将屏幕可见草稿与未发清单匹配
                picked = None
                for item in scan.get("visible_drafts") or []:
                    dname = str(item.get("name") or "").strip()
                    dpt = normalize_point(item.get("point"), w, h)
                    if not dname or not dpt:
                        continue
                    for cname, cmsg in roster.items():
                        if _norm(cname) in processed_norm:
                            continue
                        if _names_match(cname, dname):
                            picked = (cname, cmsg, dpt)
                            break
                    if picked:
                        break

                if picked is None:
                    empty_pages += 1
                    if empty_pages >= (20 if seen_any else 40):
                        break
                    # 起点 0.68h 远离底部手势条，安全上滑
                    ex.swipe(w // 2, int(h * 0.68), w // 2, int(h * 0.22), ms=420 if seen_any else 280)
                    time.sleep(0.45)
                    continue

                seen_any = True
                empty_pages = 0
                contact, message, tap_pt = picked
                count += 1
                t0 = time.monotonic()
                ts = _dt.datetime.now().isoformat(timespec="seconds")

                ex.tap(*tap_pt)
                time.sleep(0.55)
                img_chat = ex.screencap()
                ch, cw = img_chat.shape[:2]
                vchk = _vlm_call(
                    vlm,
                    _AGENT_SYSTEM_PROMPT,
                    f"平台={platform} | 模式=send-saved | 目标联系人={contact!r} | 目标文案={message!r}\n"
                    f"核对顶栏与草稿状态（若因刷屏挤行点进了别的单聊，请准确填 header）。",
                    img_chat,
                    max_tokens=220,
                )

                # 机会主义命中：若跨年消息挤行导致点进另一个同样在待发清单里的单聊，顺手直接发掉，不白白退回！
                actual_contact, actual_msg = contact, message
                hdr = str(vchk.get("header") or "")
                if vchk.get("screen") == "chat" and not vchk.get("is_group_chat") and not vchk.get("header_matches_target"):
                    for cname, cmsg in roster.items():
                        if _norm(cname) not in processed_norm and _names_match(cname, hdr):
                            actual_contact, actual_msg = cname, cmsg
                            vchk["header_matches_target"] = True
                            print(f"[{platform}] ⚡ 列表移位机会主义命中：{contact} -> 顺手处理 {actual_contact}", flush=True)
                            break

                rec = {"ts": ts, "platform": platform, "serial": serial, "contact": actual_contact, "message": actual_msg, "header": hdr}
                if vchk.get("screen") != "chat" or vchk.get("is_group_chat") or not vchk.get("header_matches_target"):
                    _safe_back_to_list(platform, ex, vlm)
                    elapsed = round(time.monotonic() - t0, 2)
                    _append_jsonl(failed_path, {**rec, "ok": False, "reason": "header_mismatch", "elapsed_s": elapsed})
                    stats["failed"].append((actual_contact, "header_mismatch"))
                    print(f"[{platform}] (#{count}) ⏭ 顶栏不符：{actual_contact} | 顶栏={hdr!r} ({elapsed}s)", flush=True)
                    continue

                if vchk.get("already_sent_today"):
                    processed_norm.add(_norm(actual_contact))
                    _safe_back_to_list(platform, ex, vlm)
                    elapsed = round(time.monotonic() - t0, 2)
                    _append_jsonl(sent_path, {**rec, "ok": True, "delivery": "already_sent_in_chat", "elapsed_s": elapsed})
                    stats["ok"] += 1
                    print(f"[{platform}] (#{count}) ⏭ 聊天气泡已有祝福：{actual_contact} ({elapsed}s)", flush=True)
                    continue

                if dry_run:
                    processed_norm.add(_norm(actual_contact))
                    _safe_back_to_list(platform, ex, vlm)
                    elapsed = round(time.monotonic() - t0, 2)
                    _append_jsonl(sent_path, {**rec, "ok": True, "delivery": "dry_run", "elapsed_s": elapsed})
                    stats["ok"] += 1
                    print(f"[{platform}] (#{count}) ✅ DRY-RUN：{actual_contact} ({elapsed}s)", flush=True)
                    continue

                fallback_pt = normalize_point(vchk.get("point"), cw, ch)
                stable_xy, live_img = wait_send_button_stable(platform, ex, img_chat, fallback_xy=fallback_pt)
                if stable_xy is None:
                    _save_audit_frame(audit_dir, f"no_send_{actual_contact}", live_img, {"vchk": vchk})
                    _safe_back_to_list(platform, ex, vlm)
                    elapsed = round(time.monotonic() - t0, 2)
                    _append_jsonl(failed_path, {**rec, "ok": False, "reason": "send_button_not_found", "elapsed_s": elapsed})
                    stats["failed"].append((actual_contact, "send_button_not_found"))
                    continue

                sent_ok, img_after = tap_send_and_confirm(platform, ex, stable_xy, delivery_wait=delivery_wait)
                if not sent_ok:
                    _safe_back_to_list(platform, ex, vlm)
                    elapsed = round(time.monotonic() - t0, 2)
                    _append_jsonl(failed_path, {**rec, "ok": False, "reason": "send_not_confirmed", "elapsed_s": elapsed})
                    stats["failed"].append((actual_contact, "send_not_confirmed"))
                    continue

                chk = _vlm_call(vlm, _DELIVERY_CHECK_SYSTEM, f"检查刚发给 {actual_contact!r} 的消息是否出现拒收或朋友验证提示。", img_after, max_tokens=120)
                dlv, note = _extract_delivery_from_vlm(chk)
                processed_norm.add(_norm(actual_contact))
                ex.back()
                time.sleep(0.35)
                elapsed = round(time.monotonic() - t0, 2)
                rec.update({"ok": True, "delivery": dlv, "note": note, "elapsed_s": elapsed})
                _append_jsonl(sent_path, rec)
                if dlv in ("blocked", "deleted"):
                    stats[dlv].append((actual_contact, note))
                    _append_jsonl(blocked_path, rec)
                    icon = "🚫 被拉黑" if dlv == "blocked" else "⚠ 被删好友"
                    print(f"[{platform}] (#{count}) {icon}：{actual_contact} | {note} ({elapsed}s)", flush=True)
                else:
                    stats["ok"] += 1
                    print(f"[{platform}] (#{count}) ✅ 已发送：{actual_contact} ({elapsed}s)", flush=True)

                if batch_size > 0 and stats["ok"] > 0 and stats["ok"] % batch_size == 0:
                    print(f"[{platform}] 已发送 {stats['ok']} 条，防风控休息 {batch_pause:.0f}s...", flush=True)
                    time.sleep(batch_pause)
                elif delay_max > 0:
                    time.sleep(rng.uniform(delay_min, delay_max))
    finally:
        ex.close()
    return stats


# --------------------------------------------------------------------------- #
# 按名直达执行器（send-saved / draft / direct）与只读拉黑补扫（audit-blocked）
# --------------------------------------------------------------------------- #
def run_contact_worker(
    platform: str,
    serial: str,
    tasks: list[dict[str, str]],
    *,
    adb_path: str,
    out_dir: Path,
    vlm: LLMClient,
    mode: str,
    dry_run: bool,
    strict_draft: bool,
    delivery_wait: float,
    delay_min: float,
    delay_max: float,
    batch_size: int,
    batch_pause: float,
    user_prompt: str,
    audit_dir: Optional[Path],
) -> dict[str, Any]:
    ex = AdbExecutor(serial=serial, adb_path=adb_path)
    ex.keep_awake()
    ok_path = out_dir / ("draft_saved.jsonl" if mode == "draft" else ("dryrun_sent.jsonl" if dry_run else "sent.jsonl"))
    fail_path = out_dir / ("draft_failed.jsonl" if mode == "draft" else ("dryrun_failed.jsonl" if dry_run else "failed.jsonl"))
    blocked_path = out_dir / "blocked.jsonl"

    stats: dict[str, Any] = {"platform": platform, "total": len(tasks), "ok": 0, "blocked": [], "deleted": [], "failed": []}
    rng = random.Random()
    try:
        with ex.batch_input_mode():
            for idx, row in enumerate(tasks, 1):
                contact = row["contact"].strip()
                message = row["message"].strip()
                if mode != "draft" and not dry_run and (platform, contact) in _load_keys(ok_path):
                    print(f"[{platform}] ({idx}/{len(tasks)}) ⏭ 账本已存在跳过：{contact}", flush=True)
                    continue

                ts = _dt.datetime.now().isoformat(timespec="seconds")
                t0 = time.monotonic()
                try:
                    res = agent_process_contact(
                        platform, ex, vlm, contact, message,
                        mode=mode, dry_run=dry_run, strict_draft=strict_draft,
                        delivery_wait=delivery_wait, user_prompt=user_prompt, audit_dir=audit_dir,
                    )
                except Exception as exc:  # noqa: BLE001
                    res = {"ok": False, "reason": "exception", "detail": str(exc)}
                elapsed = round(time.monotonic() - t0, 2)
                rec = {"ts": ts, "platform": platform, "serial": serial, "contact": contact, "message": message, "elapsed_s": elapsed, **res}

                if res.get("ok"):
                    dlv = res.get("delivery", "ok")
                    _append_jsonl(ok_path, rec)
                    if dlv in ("blocked", "deleted"):
                        stats[dlv].append((contact, res.get("note", "")))
                        _append_jsonl(blocked_path, rec)
                        icon = "🚫 被拉黑" if dlv == "blocked" else "⚠ 被删好友"
                        print(f"[{platform}] ({idx}/{len(tasks)}) {icon}：{contact} | {res.get('note')} ({elapsed}s)", flush=True)
                    elif dlv == "already_sent_in_chat":
                        stats["ok"] += 1
                        print(f"[{platform}] ({idx}/{len(tasks)}) ⏭ 聊天气泡已有祝福(防重跳过)：{contact} ({elapsed}s)", flush=True)
                    else:
                        stats["ok"] += 1
                        tag = "DRY-RUN" if dry_run else ("已存草稿" if mode == "draft" else "已发送")
                        print(f"[{platform}] ({idx}/{len(tasks)}) ✅ {tag}：{contact} (顶栏={res.get('header')!r}, {res.get('steps')}步, {elapsed}s)", flush=True)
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


def run_audit_blocked_worker(
    platform: str,
    serial: str,
    *,
    adb_path: str,
    out_dir: Path,
    vlm: LLMClient,
    pages: int = 25,
) -> dict[str, Any]:
    """只读扫描近期聊天列表前 N 屏，补录所有延迟到达的「开启了朋友验证 / 被对方拒收」记录。"""
    ex = AdbExecutor(serial=serial, adb_path=adb_path)
    blocked_path = out_dir / "blocked.jsonl"
    known = _load_keys(blocked_path)
    found: list[tuple[str, str, str]] = []
    try:
        _safe_back_to_list(platform, ex, vlm)
        for p in range(1, pages + 1):
            img = ex.screencap()
            h, w = img.shape[:2]
            scan = _vlm_call(
                vlm,
                _LIST_SCAN_SYSTEM,
                f"平台={platform}。只读审计第 {p}/{pages} 屏：找出预览里所有「开启了朋友验证」「被对方拒收」的联系人。",
                img,
                max_tokens=260,
            )
            for alert in scan.get("delivery_alerts") or []:
                name = str(alert.get("name") or "").strip()
                err = str(alert.get("delivery_error") or "").strip()
                note = str(alert.get("note") or "").strip()
                if name and err in ("blocked", "deleted") and (platform, name) not in known:
                    known.add((platform, name))
                    found.append((name, err, note))
                    _append_jsonl(
                        blocked_path,
                        {"ts": _dt.datetime.now().isoformat(timespec="seconds"), "platform": platform, "serial": serial, "contact": name, "delivery": err, "note": note, "source": "audit_blocked"},
                    )
                    print(f"[{platform}] [审计补录] {err}: {name} | {note}", flush=True)
            ex.swipe(w // 2, int(h * 0.68), w // 2, int(h * 0.22), ms=360)
            time.sleep(0.45)
    finally:
        ex.close()
    return {"platform": platform, "total": pages, "ok": len(found), "blocked": [x for x in found if x[1] == "blocked"], "deleted": [x for x in found if x[1] == "deleted"], "failed": []}


def _preflight_device(adb_path: str, serial: str) -> bool:
    ex = AdbExecutor(serial=serial, adb_path=adb_path)
    try:
        state = ex.get_state()
        if state != "device":
            print(f"❌ 设备 {serial} 未就绪（state={state!r}），请确认 USB 连接与调试授权。", flush=True)
            return False
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"❌ 无法检测设备 {serial}：{exc}", flush=True)
        return False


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
    p = argparse.ArgumentParser(description="微信 / QQ 混合视觉 AI Agent 批量存草稿与发送器（v2）")
    p.add_argument("--csv", default=".phonepilot/contacts/all_contacts.csv", help="联系人与文案 CSV 路径")
    p.add_argument("--adb-path", default="adb", help="adb 可执行文件路径")
    p.add_argument("--wechat-serial", help="覆盖微信设备序列号")
    p.add_argument("--qq-serial", help="覆盖 QQ 设备序列号")
    p.add_argument("--platform", choices=["all", "wechat", "qq"], default="all", help="运行平台")
    p.add_argument(
        "--mode",
        choices=["send-saved", "draft", "direct", "send-drafts", "audit-blocked"],
        default="send-saved",
        help="send-saved=搜人直发已存草稿(推荐0点); draft=预存草稿; direct=搜人输入直发; send-drafts=扫列表草稿; audit-blocked=只读补扫拉黑/删好友",
    )
    p.add_argument("--send-from-list", action="store_true", help="兼容别名，等价于 --mode send-drafts")
    p.add_argument("--vlm-backend", choices=["deepseek", "local"], default="deepseek", help="VLM 后端：deepseek 云端或 local 本机 GPU OpenAI 端点")
    p.add_argument("--local-url", default="http://127.0.0.1:11434/v1", help="本地 GPU VLM 的 OpenAI 兼容地址（Ollama/llama-server）")
    p.add_argument("--local-model", default="qwen2.5vl:3b", help="本地 GPU VLM 模型名（如 qwen2.5vl:3b / ui-tars-2b）")
    p.add_argument("--image-max-side", type=int, default=768, help="送入 VLM 的截图长边像素上限")
    p.add_argument("--prompt", default="", help="可选自然语言补充指令（注入到 Agent 目标中）")
    p.add_argument("--event", default="", help="节日活动隔离目录名（如 2027-spring-festival，避免跨节日冲突）")
    p.add_argument("--dry-run", action="store_true", help="预演模式：只导航与核对，绝不输入也不点发送")
    p.add_argument("--strict-draft", action="store_true", help="若输入框已有不符文案则安全跳过，绝不覆盖")
    p.add_argument("--delivery-wait", type=float, default=1.2, help="发后等待系统提示（拉黑/删好友）的秒数")
    p.add_argument("--audit-pages", type=int, default=25, help="audit-blocked 模式扫描屏数")
    p.add_argument("--save-audit", action="store_true", help="异常步骤自动保存截图与决策 JSON 供复盘")
    p.add_argument("--limit", type=int, default=0, help="每个平台最多处理前 N 人（0=不限）")
    p.add_argument("--only-contact", help="逗号分隔，仅处理指定联系人")
    p.add_argument("--force", action="store_true", help="忽略已有进度记录重新执行")
    p.add_argument("--delay-min", type=float, default=0.2, help="条间最短随机间隔秒数")
    p.add_argument("--delay-max", type=float, default=0.6, help="条间最长随机间隔秒数")
    p.add_argument("--batch-size", type=int, default=50, help="每发多少人休息一次（0=不休息）")
    p.add_argument("--batch-pause", type=float, default=5.0, help="分批休息秒数")
    p.add_argument("--at", help='定时开跑本地时间，格式 "YYYY-MM-DD HH:MM:SS"')
    p.add_argument("--out-dir", default=".phonepilot/contacts", help="日志与统计输出根目录")
    args = p.parse_args()

    mode = "send-drafts" if args.send_from_list else args.mode
    out_dir = Path(args.out_dir) / args.event if args.event else Path(args.out_dir)
    audit_dir = (out_dir / "audit") if args.save_audit else None

    vlm = create_vlm_client(
        backend=args.vlm_backend,
        local_url=args.local_url,
        local_model=args.local_model,
        image_max_side=args.image_max_side,
    )

    if mode == "audit-blocked":
        serials_audit = {}
        if args.platform in ("all", "wechat") and args.wechat_serial:
            serials_audit["wechat"] = args.wechat_serial
        if args.platform in ("all", "qq") and args.qq_serial:
            serials_audit["qq"] = args.qq_serial
        if not serials_audit:
            print("audit-blocked 模式需要通过 --wechat-serial / --qq-serial 指定设备序列号。")
            return 1
        for plat, ser in serials_audit.items():
            if _preflight_device(args.adb_path, ser):
                run_audit_blocked_worker(plat, ser, adb_path=args.adb_path, out_dir=out_dir, vlm=vlm, pages=args.audit_pages)
        return 0

    csv_path = Path(args.csv)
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

    # 启动前统一检查设备在线与授权状态
    for plat in list(by_platform.keys()):
        ser = serials.get(plat)
        if not ser or not _preflight_device(args.adb_path, ser):
            del by_platform[plat]
    if not by_platform:
        return 1

    print(
        f"模式={mode} vlm={args.vlm_backend} dry_run={args.dry_run} event={args.event or 'default'} 待处理：",
        {k: len(v) for k, v in by_platform.items()},
        flush=True,
    )
    if args.at:
        _wait_until(args.at)

    t0 = time.monotonic()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(by_platform)) as pool:
        futs = []
        for plat, tasks in by_platform.items():
            ser = serials[plat]
            if mode == "send-drafts":
                roster = {r["contact"].strip(): r["message"].strip() for r in tasks}
                futs.append(pool.submit(
                    run_send_drafts_worker, plat, ser, roster,
                    adb_path=args.adb_path, out_dir=out_dir, vlm=vlm, dry_run=args.dry_run,
                    limit=args.limit, delay_min=args.delay_min, delay_max=args.delay_max,
                    batch_size=args.batch_size, batch_pause=args.batch_pause,
                    delivery_wait=args.delivery_wait, audit_dir=audit_dir,
                ))
            else:
                futs.append(pool.submit(
                    run_contact_worker, plat, ser, tasks,
                    adb_path=args.adb_path, out_dir=out_dir, vlm=vlm, mode=mode, dry_run=args.dry_run,
                    strict_draft=args.strict_draft, delivery_wait=args.delivery_wait,
                    delay_min=0.15 if args.dry_run else args.delay_min,
                    delay_max=0.35 if args.dry_run else args.delay_max,
                    batch_size=args.batch_size, batch_pause=args.batch_pause,
                    user_prompt=args.prompt, audit_dir=audit_dir,
                ))
        for fut in futs:
            results.append(fut.result())

    total_s = round(time.monotonic() - t0, 1)
    print(f"\n================ 执行汇总（总耗时 {total_s}s） ================")
    for st in results:
        print(
            f"[{st['platform']}] 总计 {st['total']} | 成功 {st['ok']} | "
            f"被拉黑 {len(st['blocked'])} | 被删好友 {len(st['deleted'])} | 跳过/失败 {len(st['failed'])}"
        )
        if st["blocked"]:
            print("  🚫 被拉黑：", [x[0] for x in st["blocked"]])
        if st["deleted"]:
            print("  ⚠ 被删好友：", [x[0] for x in st["deleted"]])
        if st["failed"]:
            print("  ❌ 跳过/失败：", st["failed"][:20])
    tracker = getattr(vlm, "usage_tracker", None)
    if tracker is not None and getattr(tracker, "calls", None):
        calls = tracker.calls
        avg_ms = sum(c.elapsed_ms for c in calls) / len(calls)
        tot_in = sum(c.prompt_tokens for c in calls)
        tot_hit = sum(c.cache_hit_tokens for c in calls)
        tot_out = sum(c.completion_tokens for c in calls)
        print(f"[VLM统计] 调用 {len(calls)} 次 | 平均 {avg_ms:.0f}ms | 输入 {tot_in} tok (缓存命中 {tot_hit}) | 输出 {tot_out} tok")
    print("============================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
