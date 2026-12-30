"""微信 / QQ 双设备并发个性化批量发送器（纯本地 ADB + RapidOCR，零 LLM 成本）。

特性：
  - 读取 CSV 清单（默认 `.phonepilot/contacts/all_contacts.csv`），只发送 `message` 非空的行
  - 支持手机微信 + 平板 QQ 双线程并发，按设备 serial 完全隔离
  - 确定性流程 + 严格防误发：
      1) 搜索联系人，仅点击「联系人/好友」分组下的匹配项（跳过「群聊」「聊天记录」「功能」）
      2) 进入聊天后，对顶部标题栏做 OCR 核对，标题与目标不符则立刻返回、记入 `failed.jsonl`，绝不误发
  - 自动检测拉黑与被删好友：
      发送后等待片刻并截屏 OCR，识别微信/QQ 拒收与朋友验证系统提示，记录到 `blocked.jsonl` 并汇总报告
  - 断点续传：每完成 1 人立刻追加 `sent.jsonl`，重跑自动跳过已发送联系人
  - 防风控节流：条间随机停顿 + 分批休眠
  - 支持 `--dry-run`（搜索 + 进聊天 + 核对顶栏，绝不输入也不点发送）与 `--at "YYYY-MM-DD HH:MM:SS"` 定时开跑

用法示例：
  # 预演（不发送，只验证搜索和顶栏核对）
  python scripts/batch_send.py --adb-path adb --dry-run --limit 2

  # 仅演练指定联系人
  python scripts/batch_send.py --adb-path adb --dry-run --only-contact "王信"

  # 元旦 0 点定时双端并发正式发送
  python scripts/batch_send.py --adb-path adb --at "2027-01-01 00:00:00"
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

from phonepilot.executor.adb import AdbExecutor
from phonepilot.perception.rapidocr_engine import RapidOcrEngine


# 拉黑 / 被删好友系统提示关键词
BLOCKED_MARKERS = (
    "被对方拒收",
    "对方拒绝接收",
    "拒绝接收你的消息",
    "拒收了",
)
DELETED_MARKERS = (
    "开启了朋友验证",
    "还不是他",
    "还不是她",
    "发送朋友验证",
    "开启了好友验证",
    "不在对方好友",
    "不是对方的好友",
)

# 搜索结果中非联系人的止损分组标题（出现这些词之后的行一律不点，避免误进群聊/聊天记录）
STOP_SECTION_HEADERS = (
    "群聊",
    "聊天记录",
    "功能",
    "公众号",
    "服务号",
    "小程序",
    "搜一搜",
    "网络查找",
    "全网搜索",
    "更多联系人",
    "更多群聊",
    "找人",
    "频道",
)

_LOCK = threading.Lock()


def _norm(s: str) -> str:
    return re.sub(r"[\s·•\-_—()（）\[\]【】.,，。!！?？~～:：'\"]+", "", (s or "")).lower()


def _search_query_for(contact: str) -> str:
    """生成搜索关键词：去掉末尾 OCR 截断省略号，避免搜不到。"""
    q = contact.strip()
    q = re.sub(r"\.{2,}$", "", q).rstrip("…").strip()
    return q or contact.strip()


def _names_match(expected: str, actual: str) -> bool:
    """核对搜索结果 / 聊天顶栏是否与目标联系人匹配（容忍轻微标点/空格差异与截断）。"""
    ne = _norm(_search_query_for(expected))
    na = _norm(actual)
    if not ne or not na:
        return False
    if ne == na:
        return True
    # 容忍一边因屏幕宽度被截断（至少前 4 个字符一致，或完整包含较短的一方且长度 >= 2）
    if len(ne) >= 2 and (ne in na or na in ne):
        # 避免单字/极短误撞：较短串至少占较长串 45%，或 >= 4 字符
        short_len = min(len(ne), len(na))
        long_len = max(len(ne), len(na))
        if short_len >= 4 or (short_len >= 2 and short_len / long_len >= 0.45):
            return True
    # 容忍 1 个字的 OCR 识别偏差（长度 >= 3 时，编辑距离或重叠率 >= 0.75）
    if len(ne) >= 3 and len(na) >= 3:
        common = sum(1 for ch in ne if ch in na)
        if common / max(len(ne), len(na)) >= 0.75:
            return True
    return False


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_sent_keys(sent_path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not sent_path.is_file():
        return done
    for line in sent_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            done.add((obj.get("platform", ""), obj.get("contact", "")))
        except Exception:  # noqa: BLE001
            continue
    return done


def _detect_delivery_status(els) -> tuple[str, str]:
    """检查发送后聊天屏 OCR：返回 ('ok' | 'blocked' | 'deleted', 命中的提示原文)。"""
    full_texts = [e.text.strip() for e in els if e.text and e.text.strip()]
    joined = "\n".join(full_texts)
    for kw in BLOCKED_MARKERS:
        if kw in joined:
            hit = next((t for t in full_texts if kw in t), kw)
            return "blocked", hit
    for kw in DELETED_MARKERS:
        if kw in joined:
            hit = next((t for t in full_texts if kw in t), kw)
            return "deleted", hit
    return "ok", ""


def _pick_contact_from_search(
    els,
    w: int,
    h: int,
    target: str,
    *,
    y_search_bar_bottom: int,
) -> Optional[tuple[int, int, str]]:
    """从搜索结果页精准挑选「联系人/好友」下的匹配项，严格忽略群聊和聊天记录。"""
    sorted_els = sorted(els, key=lambda e: (e.center[1], e.center[0]))

    y_min = y_search_bar_bottom
    y_max = int(h * 0.85)

    # 找到「联系人 / 最常使用 / 好友」分组起始 y，以及首个「群聊 / 聊天记录 / 功能」止损 y
    sec_start: Optional[int] = None
    sec_stop: int = y_max
    for e in sorted_els:
        t = e.text.strip()
        y = e.center[1]
        if y < y_min:
            continue
        if e.center[0] < int(w * 0.45) and t in {"联系人", "最常使用", "好友", "我的好友"}:
            if sec_start is None:
                sec_start = y
            continue
        if e.center[0] < int(w * 0.45) and any(t == st or t.startswith(st) for st in STOP_SECTION_HEADERS):
            if sec_start is None or y > sec_start:
                sec_stop = min(sec_stop, y - 15)
                break

    lo = (sec_start + 15) if sec_start is not None else y_min
    hi = sec_stop
    if hi <= lo:
        return None

    # 在 [lo, hi] 区间内找最匹配目标名字的候选行（跳过右侧按钮/时间）
    candidates: list[tuple[int, int, int, str]] = []
    q_norm = _norm(_search_query_for(target))
    for e in sorted_els:
        x, y = e.center
        if not (lo <= y <= hi) or x > int(w * 0.78):
            continue
        t = e.text.strip()
        if not t or t in {"取消", "搜索", "联系人", "最常使用", "好友"}:
            continue
        if _names_match(target, t):
            # 精确相等优先（score 0），否则包含匹配（score 1）
            score = 0 if _norm(t) == q_norm else 1
            candidates.append((score, y, x, t))

    if not candidates:
        return None
    candidates.sort(key=lambda c: (c[0], c[1]))
    _, y, x, matched_text = candidates[0]
    return x, y, matched_text


def _verify_chat_header(els, w: int, h: int, target: str) -> tuple[bool, str]:
    """核对聊天页面顶部标题栏是否出现目标联系人名称。"""
    y_top = int(h * 0.03)
    y_bot = int(h * 0.13)
    header_texts = [
        e.text.strip()
        for e in sorted(els, key=lambda x: (x.center[1], x.center[0]))
        if y_top <= e.center[1] <= y_bot and int(w * 0.08) <= e.center[0] <= int(w * 0.88)
    ]
    for t in header_texts:
        if _names_match(target, t):
            return True, t
    # 也尝试拼接顶栏文字（防止带空格/括号被拆成两段）
    joined = " ".join(header_texts)
    if _names_match(target, joined):
        return True, joined
    return False, " | ".join(header_texts[:4])


# --------------------------------------------------------------------------- #
# 微信单条发送状态机
# --------------------------------------------------------------------------- #
def _wechat_back_to_main(ex: AdbExecutor, ocr: RapidOcrEngine) -> tuple[int, int]:
    w, h = 1316, 2832
    if "com.tencent.mm" not in (ex.foreground() or ""):
        ex.launch_app("com.tencent.mm")
        time.sleep(1.0)
    for _ in range(6):
        img = ex.screencap()
        h, w = img.shape[:2]
        els = ocr.read(img)
        bottom = {e.text.strip() for e in els if e.center[1] > int(h * 0.92)}
        if "微信" in bottom and "通讯录" in bottom:
            # 切到「微信」主 tab，确保顶部搜索图标固定在右上角「+」左侧
            wx_tab = [e for e in els if e.text.strip() == "微信" and e.center[1] > int(h * 0.92)]
            top_titles = {e.text.strip() for e in els if e.center[1] < int(h * 0.12)}
            if wx_tab and not any(t.startswith("微信") for t in top_titles):
                ex.tap(*wx_tab[0].center)
                time.sleep(0.5)
            return w, h
        ex.back()
        time.sleep(0.55)
    return w, h


def send_one_wechat(
    ex: AdbExecutor,
    ocr: RapidOcrEngine,
    contact: str,
    message: str,
    *,
    dry_run: bool,
) -> dict[str, Any]:
    w, h = _wechat_back_to_main(ex, ocr)

    # 1. 点击微信顶部搜索图标（右上角「+」左侧，约 0.815*w, 0.076*h）
    ex.tap(int(w * 0.815), int(h * 0.076))
    time.sleep(0.7)

    # 2. 输入搜索词
    query = _search_query_for(contact)
    ex.prepare_input()
    ex.text(query)
    time.sleep(0.95)

    # 3. 在搜索结果中挑「联系人/最常使用」下的匹配项
    img = ex.screencap()
    els = ocr.read(img)
    picked = _pick_contact_from_search(els, w, h, contact, y_search_bar_bottom=int(h * 0.13))
    if picked is None:
        _wechat_back_to_main(ex, ocr)
        return {"ok": False, "reason": "search_not_found", "detail": f"未在联系人分组下搜到 {query!r}"}

    px, py, matched_text = picked
    ex.tap(px, py)
    time.sleep(0.85)

    # 4. 进入聊天后核对顶栏标题
    img_chat = ex.screencap()
    els_chat = ocr.read(img_chat)
    ok_hdr, hdr_text = _verify_chat_header(els_chat, w, h, contact)
    if not ok_hdr:
        _wechat_back_to_main(ex, ocr)
        return {
            "ok": False,
            "reason": "header_mismatch",
            "detail": f"搜索点中 {matched_text!r}，但顶栏为 {hdr_text!r}，拒绝发送",
        }

    if dry_run:
        _wechat_back_to_main(ex, ocr)
        return {"ok": True, "delivery": "dry_run", "matched": matched_text, "header": hdr_text}

    # 5. 点击底部输入框（中间偏下，约 0.45*w, 0.968*h），聚焦并输入文案
    ex.prepare_input()
    ex.tap(int(w * 0.45), int(h * 0.968))
    time.sleep(0.45)
    ex.text(message)
    time.sleep(0.55)

    # 6. 找到「发送」按钮并点击
    els_ready = ocr.read(ex.screencap())
    send_btns = [
        e for e in els_ready
        if e.text.strip() == "发送" and e.center[0] > int(w * 0.75) and e.center[1] > int(h * 0.45)
    ]
    if not send_btns:
        _wechat_back_to_main(ex, ocr)
        return {"ok": False, "reason": "send_button_not_found", "detail": "输入后未找到「发送」按钮"}

    send_btns.sort(key=lambda e: e.center[1], reverse=True)
    ex.tap(*send_btns[0].center)
    time.sleep(0.95)

    # 7. 发送后检测是否被拉黑 / 被删好友
    els_after = ocr.read(ex.screencap())
    delivery, note = _detect_delivery_status(els_after)
    _wechat_back_to_main(ex, ocr)
    return {
        "ok": True,
        "delivery": delivery,
        "note": note,
        "matched": matched_text,
        "header": hdr_text,
    }


# --------------------------------------------------------------------------- #
# QQ 单条发送状态机
# --------------------------------------------------------------------------- #
def _qq_back_to_contacts(ex: AdbExecutor, ocr: RapidOcrEngine) -> tuple[int, int]:
    w, h = 1600, 2560
    if "com.tencent.mobileqq" not in (ex.foreground() or ""):
        ex.launch_app("com.tencent.mobileqq")
        time.sleep(1.0)
    for _ in range(6):
        img = ex.screencap()
        h, w = img.shape[:2]
        els = ocr.read(img)
        bottom = {e.text.strip() for e in els if e.center[1] > int(h * 0.93)}
        if "消息" in bottom and "联系人" in bottom:
            titles = {e.text.strip() for e in els if e.center[1] < int(h * 0.10)}
            if "联系人" not in titles:
                tab = [e for e in els if e.text.strip() == "联系人" and e.center[1] > int(h * 0.93)]
                if tab:
                    ex.tap(*tab[0].center)
                    time.sleep(0.65)
            return w, h
        ex.back()
        time.sleep(0.55)
    return w, h


def _qq_find_search_bar(ex: AdbExecutor, ocr: RapidOcrEngine, w: int, h: int) -> Optional[tuple[int, int]]:
    """定位 QQ 联系人页顶部「搜索 / Q搜索」栏；若页面已下拉导致搜索框滚出，先向下滑回顶部露出搜索栏。"""
    for _ in range(5):
        els = ocr.read(ex.screencap())
        hit = [
            e for e in els
            if e.center[1] < int(h * 0.22)
            and e.text.strip() in {"搜索", "Q搜索", "O搜索"}
        ]
        if hit:
            return hit[0].center
        # 滑回顶部露出搜索栏
        ex.swipe(w // 2, int(h * 0.30), w // 2, int(h * 0.85), ms=320)
        time.sleep(0.5)
    return None


def send_one_qq(
    ex: AdbExecutor,
    ocr: RapidOcrEngine,
    contact: str,
    message: str,
    *,
    dry_run: bool,
) -> dict[str, Any]:
    w, h = _qq_back_to_contacts(ex, ocr)

    # 1. 动态定位并点击联系人页顶部「搜索」栏（避免页面滚动后盲点错位）
    search_xy = _qq_find_search_bar(ex, ocr, w, h)
    if search_xy is None:
        return {"ok": False, "reason": "search_bar_not_found", "detail": "未在 QQ 联系人顶部找到搜索栏"}
    ex.tap(*search_xy)
    time.sleep(0.75)

    # 2. 输入搜索词
    query = _search_query_for(contact)
    ex.prepare_input()
    ex.text(query)
    time.sleep(0.4)
    ex.key("KEYCODE_ENTER")
    time.sleep(0.95)

    # 3. 从搜索结果中挑「联系人」下的匹配项
    img = ex.screencap()
    els = ocr.read(img)
    picked = _pick_contact_from_search(els, w, h, contact, y_search_bar_bottom=int(h * 0.10))
    if picked is None:
        _qq_back_to_contacts(ex, ocr)
        return {"ok": False, "reason": "search_not_found", "detail": f"未在 QQ 联系人分组下搜到 {query!r}"}

    px, py, matched_text = picked
    ex.tap(px, py)
    time.sleep(0.85)

    # 4. 核对聊天页顶部标题
    img_chat = ex.screencap()
    els_chat = ocr.read(img_chat)
    ok_hdr, hdr_text = _verify_chat_header(els_chat, w, h, contact)
    if not ok_hdr:
        _qq_back_to_contacts(ex, ocr)
        return {
            "ok": False,
            "reason": "header_mismatch",
            "detail": f"搜索点中 {matched_text!r}，但顶栏为 {hdr_text!r}，拒绝发送",
        }

    if dry_run:
        _qq_back_to_contacts(ex, ocr)
        return {"ok": True, "delivery": "dry_run", "matched": matched_text, "header": hdr_text}

    # 5. 点击底部输入框聚焦并输入文案（QQ 聊天底部输入框在约 0.42*w, 0.945*h）
    ex.prepare_input()
    ex.tap(int(w * 0.42), int(h * 0.945))
    time.sleep(0.45)
    ex.text(message)
    time.sleep(0.55)

    # 6. 找到「发送」按钮并点击
    els_ready = ocr.read(ex.screencap())
    send_btns = [
        e for e in els_ready
        if e.text.strip() == "发送" and e.center[0] > int(w * 0.78) and e.center[1] > int(h * 0.45)
    ]
    if not send_btns:
        _qq_back_to_contacts(ex, ocr)
        return {"ok": False, "reason": "send_button_not_found", "detail": "输入后未找到「发送」按钮"}

    send_btns.sort(key=lambda e: e.center[1], reverse=True)
    ex.tap(*send_btns[0].center)
    time.sleep(0.95)

    # 7. 发送后检测是否被拉黑 / 被删好友
    els_after = ocr.read(ex.screencap())
    delivery, note = _detect_delivery_status(els_after)
    _qq_back_to_contacts(ex, ocr)
    return {
        "ok": True,
        "delivery": delivery,
        "note": note,
        "matched": matched_text,
        "header": hdr_text,
    }


# --------------------------------------------------------------------------- #
# 平台批处理工作线程
# --------------------------------------------------------------------------- #
def run_platform_worker(
    platform: str,
    serial: str,
    tasks: list[dict[str, str]],
    *,
    adb_path: str,
    out_dir: Path,
    dry_run: bool,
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

    stats = {"platform": platform, "total": len(tasks), "ok": 0, "blocked": [], "deleted": [], "failed": []}
    rng = random.Random()
    send_fn = send_one_wechat if platform == "wechat" else send_one_qq

    try:
        for idx, row in enumerate(tasks, 1):
            contact = row["contact"].strip()
            message = row["message"].strip()
            ts = _dt.datetime.now().isoformat(timespec="seconds")
            t0 = time.monotonic()
            try:
                res = send_fn(ex, ocr, contact, message, dry_run=dry_run)
            except Exception as exc:  # noqa: BLE001
                res = {"ok": False, "reason": "exception", "detail": str(exc)}
            elapsed = round(time.monotonic() - t0, 2)

            rec = {
                "ts": ts,
                "platform": platform,
                "serial": serial,
                "contact": contact,
                "groups": row.get("groups", ""),
                "message": message,
                "elapsed_s": elapsed,
                **res,
            }

            if res.get("ok"):
                delivery = res.get("delivery", "ok")
                _append_jsonl(sent_path, rec)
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
                    tag = "DRY-RUN" if dry_run else "已发送"
                    print(f"[{platform}] ({idx}/{len(tasks)}) ✅ {tag}：{contact} (顶栏={res.get('header')!r}, {elapsed}s)", flush=True)
            else:
                stats["failed"].append((contact, res.get("reason"), res.get("detail")))
                _append_jsonl(failed_path, rec)
                print(f"[{platform}] ({idx}/{len(tasks)}) ❌ 跳过：{contact} | {res.get('reason')}: {res.get('detail')} ({elapsed}s)", flush=True)

            # 防风控随机停顿 & 分批休息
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
        now = _dt.datetime.now()
        rem = (target - now).total_seconds()
        if rem <= 0:
            print(f"\n🎆 已到定时时间 {at_str}，正式开跑！", flush=True)
            return
        if rem > 60:
            print(f"⏳ 距离定时发送（{at_str}）还有 {int(rem // 60)} 分 {int(rem % 60)} 秒...", flush=True)
            time.sleep(min(30.0, rem - 10.0))
        else:
            print(f"⏳ 倒计时 {rem:.1f} 秒...", flush=True)
            time.sleep(min(5.0, rem))


def main() -> int:
    p = argparse.ArgumentParser(description="微信 / QQ 双设备并发个性化批量发送器")
    p.add_argument("--csv", default=".phonepilot/contacts/all_contacts.csv", help="联系人与文案 CSV 路径")
    p.add_argument("--adb-path", default="adb", help="adb 可执行文件路径")
    p.add_argument("--wechat-serial", help="覆盖 CSV 中微信设备序列号")
    p.add_argument("--qq-serial", help="覆盖 CSV 中 QQ 设备序列号")
    p.add_argument("--platform", choices=["all", "wechat", "qq"], default="all", help="只跑指定平台或双端并发")
    p.add_argument("--dry-run", action="store_true", help="预演模式：只搜人、进聊天、核对顶栏，绝不输入也不点发送")
    p.add_argument("--limit", type=int, default=0, help="每个平台最多处理前 N 人（0=不限，测试时有用）")
    p.add_argument("--only-contact", help="逗号分隔，仅处理指定联系人（如 '王信,曾畅'）")
    p.add_argument("--force", action="store_true", help="忽略 sent.jsonl 断点记录，重新发送")
    p.add_argument("--delay-min", type=float, default=1.5, help="条间最短随机间隔秒数（默认 1.5）")
    p.add_argument("--delay-max", type=float, default=3.5, help="条间最长随机间隔秒数（默认 3.5）")
    p.add_argument("--batch-size", type=int, default=25, help="每发多少人休息一次（默认 25，0=不休息）")
    p.add_argument("--batch-pause", type=float, default=15.0, help="分批休息秒数（默认 15）")
    p.add_argument("--at", help='定时开跑本地时间，格式 "YYYY-MM-DD HH:MM:SS"')
    p.add_argument("--out-dir", default=".phonepilot/contacts", help="日志与统计输出目录")
    args = p.parse_args()

    csv_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    if not csv_path.is_file():
        print(f"找不到清单文件：{csv_path}")
        return 1

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))

    only_set = {x.strip() for x in args.only_contact.split(",") if x.strip()} if args.only_contact else None
    sent_keys = set() if (args.force or args.dry_run) else _load_sent_keys(out_dir / "sent.jsonl")

    by_platform: dict[str, list[dict[str, str]]] = {"wechat": [], "qq": []}
    serials: dict[str, str] = {}

    for r in all_rows:
        plat = (r.get("platform") or "").strip().lower()
        if plat not in by_platform:
            continue
        if args.platform != "all" and plat != args.platform:
            continue
        msg = (r.get("message") or "").strip()
        contact = (r.get("contact") or "").strip()
        if not msg or not contact:
            continue
        if only_set is not None and not any(o in contact for o in only_set):
            continue
        if (plat, contact) in sent_keys:
            continue
        by_platform[plat].append(r)
        if r.get("serial") and plat not in serials:
            serials[plat] = r["serial"].strip()

    if args.wechat_serial:
        serials["wechat"] = args.wechat_serial
    if args.qq_serial:
        serials["qq"] = args.qq_serial

    for plat in list(by_platform.keys()):
        if args.limit > 0:
            by_platform[plat] = by_platform[plat][: args.limit]
        if not by_platform[plat]:
            del by_platform[plat]

    if not by_platform:
        print("没有待发送的联系人（均为空文案或已发送）。")
        return 0

    mode_label = "【DRY-RUN 预演模式（不点发送）】" if args.dry_run else "【正式发送模式】"
    print(f"{mode_label} 待处理队列：", {k: len(v) for k, v in by_platform.items()}, flush=True)

    if args.at:
        _wait_until(args.at)

    t0 = time.monotonic()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(by_platform)) as pool:
        futs = []
        for plat, tasks in by_platform.items():
            ser = serials.get(plat)
            if not ser:
                print(f"⚠ 平台 {plat} 缺少设备序列号，跳过")
                continue
            futs.append(
                pool.submit(
                    run_platform_worker,
                    plat,
                    ser,
                    tasks,
                    adb_path=args.adb_path,
                    out_dir=out_dir,
                    dry_run=args.dry_run,
                    delay_min=0.3 if args.dry_run else args.delay_min,
                    delay_max=0.6 if args.dry_run else args.delay_max,
                    batch_size=args.batch_size,
                    batch_pause=args.batch_pause,
                )
            )
        for fut in futs:
            results.append(fut.result())

    total_s = time.monotonic() - t0
    print(f"\n================ 执行汇总（总耗时 {total_s:.1f}s） ================", flush=True)
    for st in results:
        print(
            f"[{st['platform']}] 总计 {st['total']} | 正常 {st['ok']} | "
            f"被拉黑 {len(st['blocked'])} | 被删好友 {len(st['deleted'])} | 跳过/失败 {len(st['failed'])}"
        )
        if st["blocked"]:
            print("  🚫 被拉黑名单：", [b[0] for b in st["blocked"]])
        if st["deleted"]:
            print("  ⚠ 被删好友名单：", [d[0] for d in st["deleted"]])
        if st["failed"]:
            print("  ❌ 跳过/失败名单：", [(f[0], f[1]) for f in st["failed"]])
    print("============================================================", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
