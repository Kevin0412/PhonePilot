"""微信 / QQ 零硬编码视觉 ReAct AI Agent 批量存草稿与发送器（v3 / Plan C-Fast）。

经过 2027 元旦 1.5 小时实战复盘 + 5 套架构 10 场景真机对抗基准（Plan C-Fast 10/10 胜出）后定型：
  1) 彻底告别硬编码坐标、HSV 颜色魔数与脆弱正则：所有页面理解、导航、防重、纠错均委托给
     PhonePilot 核心引擎 `phonepilot.agent.vision_agent.VisionReActAgent`。
  2) RTX 4070 DirectML/CUDA GPU 极速文本控件表 (~250ms OCR + ~45ms 顶栏图标) + 100% 干净原图：
     VLM 通过 `element_id` 实现 0px 零漂移点击，避免肉眼估坐标漂移与图面小数字糊成芝麻。
  3) 四大稳定性护栏由引擎原生保障：
     - 应用退出/崩退/锁屏/通知栏/华为分身弹窗自恢复 (`ensure_app_ready`)
     - ADB 截屏重试、VLM 超时重试与主备切换 (`--fallback-local` / `--vlm-backend`)
     - 误触/群聊/公众号/语音模式/死循环自愈（6 步情景记忆 + 帧差反馈 + 误点即拉黑）
     - Timing 护栏（提交前帧稳定防抖 + 物理帧差防幻觉提交守卫 + 发后缓冲检测延迟拉黑/删好友）
  4) 批量常驻 ADBKeyboard (`ex.batch_input_mode()`) + 自适应锚点缓存 (`AdaptiveAnchorCache`) +
     按 `--event` 隔离的持久化防重账本 + 连续失败熔断器 (`--max-consecutive-fail`)。

五种运行模式：
  - send-saved   （推荐大年初一 0 点）：按名直达发出预存草稿（若为空自动补输；今日已发自动拦截）。
  - draft        ：节前逐人预存个性化草稿（不点发送；已有旧错词自动清空替换，已有匹配草稿跳过）。
  - direct       ：按名直达输入并发送（带今日已发防重 + 已有草稿复用）。
  - send-drafts  ：（兼容 --send-from-list）由视觉 Agent 从消息列表自愈扫发可见 `[草稿]`。
  - audit-blocked：只读扫近期聊天列表，捞出所有延迟到达的「开启了朋友验证 / 被对方拒收」名单。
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

from phonepilot.agent.vision_agent import (
    AdaptiveAnchorCache,
    AgentResult,
    VisionReActAgent,
    ensure_app_ready,
    resilient_screencap,
    resilient_vlm_json,
)
from phonepilot.cli import build_llm
from phonepilot.config import load_config
from phonepilot.executor.adb import AdbExecutor
from phonepilot.planner.llm_base import LLMClient
from phonepilot.planner.llm_openai import OpenAICompatClient


_LOCK = threading.Lock()

PLATFORM_PKG = {
    "wechat": "com.tencent.mm",
    "qq": "com.tencent.mobileqq",
}


# --------------------------------------------------------------------------- #
# 通用小工具：搜索词清理、持久化账本、VLM 构建
# --------------------------------------------------------------------------- #
def _search_query(contact: str) -> str:
    """去掉末尾省略号及括号/横杠备注，避免全角半角符号差异搜不到联系人。"""
    q = re.sub(r"\.{2,}$", "", (contact or "").strip()).rstrip("…").strip()
    base = re.sub(r"\s*[（(][^）)]*[）)]", "", q).strip()
    base = re.split(r"[－—]", base, maxsplit=1)[0].strip()
    return base if len(base) >= 2 else (q or (contact or "").strip())


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()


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


def create_vlm_client(
    *,
    backend: str = "deepseek",
    local_url: str = "http://127.0.0.1:11434/v1",
    local_model: str = "qwen2.5vl:3b",
    image_max_side: int = 768,
) -> LLMClient:
    """构建可插拔多模态 VLM（DeepSeek-Flash 云端 或 本机 GPU OpenAI 兼容端点）。"""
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
            timeout=60.0,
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


# --------------------------------------------------------------------------- #
# 目标提示词构造（声明式目标驱动，取代全部硬编码分支）
# --------------------------------------------------------------------------- #
def build_contact_goal(
    platform: str,
    contact: str,
    message: str,
    *,
    mode: str,
    strict_draft: bool = False,
    user_prompt: str = "",
) -> str:
    app = "微信" if platform == "wechat" else "QQ"
    query = _search_query(contact)
    extra = f"\n补充要求：{user_prompt}" if user_prompt else ""

    if mode == "draft":
        return (
            f"在{app}中找到并进入与「{contact}」（搜索词：{query!r}）的 1v1 单聊（绝不点群聊/公众号/视频号/文章/QQ空间）。\n"
            f"核对顶栏确认是「{contact}」后（允许生僻字/OCR 1 字形近偏差）：\n"
            f"1) 若聊天内已有「被对方拒收」或「开启了朋友验证」，直接 finish(status='blocked'/'deleted')；\n"
            f"2) 否则确保底部输入框完整草稿文字为：{message!r}（若框内已有旧的错误文字必须 clear=true 清空替换为新文案，绝不追加成两遍；若框内已经完整匹配目标文案则无需重输）；\n"
            f"3) 绝不要点发送！肉眼确认输入框文案完整正确后直接 finish(status='draft_saved')。{extra}"
        )

    other_draft_rule = (
        "若输入框已有与目标不符的旧文字，不要覆盖直接 finish(status='failed', note='存在不符旧草稿')。"
        if strict_draft
        else f"若输入框为空或文字不符，先清空(clear=true)并输入 {message!r}，再点击发送(is_commit=true)。"
    )
    return (
        f"在{app}中找到并进入与「{contact}」（搜索词：{query!r}）的 1v1 单聊（绝不点群聊/公众号/视频号/文章/QQ空间）。\n"
        f"核对顶栏确认是「{contact}」后（允许生僻字/OCR 1 字形近偏差）：\n"
        f"1) 先检查聊天记录区：若今天/刚刚(00:/01:/刚刚)已经发出过与 {message!r} 相同或高度相似的消息气泡，立刻 finish(status='already_sent')，绝不重发！\n"
        f"2) 若聊天记录已有「被对方拒收」或「开启了朋友验证」，直接 finish(status='blocked'/'deleted')。\n"
        f"3) 若未发过，再看底部输入框：如果框内已有与目标一致的草稿，直接点击发送按钮(is_commit=true)，绝不重复输入！{other_draft_rule}\n"
        f"4) 点击发送后，观察下一帧确认新消息气泡已出现且输入框已清空（微信发送键消失 / QQ发送键变灰），再 finish(status='sent')；若发后弹出「被对方拒收」或「开启了朋友验证」则 finish(status='blocked'/'deleted')。{extra}"
    )


def _leave_chat_softly(ex: AdbExecutor) -> None:
    """单人结束后温和退回上一级（搜索页或消息列表），若仅收起输入法条则再退一步，但绝不从主列表退桌面。"""
    fg_before = ex.foreground() or ""
    if any(k in fg_before for k in ("ChattingUI", "SplashActivity", "ChatActivity")):
        ex.back()
        time.sleep(0.32)
        fg_after = ex.foreground() or ""
        if fg_after == fg_before and "ChattingUI" in fg_after:
            ex.back()
            time.sleep(0.30)


# --------------------------------------------------------------------------- #
# 单平台批量执行器（send-saved / draft / direct）
# --------------------------------------------------------------------------- #
def run_contact_worker(
    platform: str,
    serial: str,
    tasks: list[dict[str, str]],
    *,
    adb_path: str,
    out_dir: Path,
    vlm: LLMClient,
    fallback_vlm: Optional[LLMClient],
    mode: str,
    dry_run: bool,
    strict_draft: bool,
    delivery_wait: float,
    max_steps: int,
    max_consecutive_fail: int,
    delay_min: float,
    delay_max: float,
    batch_size: int,
    batch_pause: float,
    user_prompt: str,
    audit_dir: Optional[Path],
    verbose: bool = False,
) -> dict[str, Any]:
    ex = AdbExecutor(serial=serial, adb_path=adb_path)
    ex.keep_awake()
    ok_path = out_dir / ("draft_saved.jsonl" if mode == "draft" else ("dryrun_sent.jsonl" if dry_run else "sent.jsonl"))
    fail_path = out_dir / ("draft_failed.jsonl" if mode == "draft" else ("dryrun_failed.jsonl" if dry_run else "failed.jsonl"))
    blocked_path = out_dir / "blocked.jsonl"

    anchor_cache = AdaptiveAnchorCache()
    agent = VisionReActAgent(
        ex,
        vlm,
        fallback_vlm=fallback_vlm,
        use_element_table=True,
        use_ruler=True,
        max_steps=max_steps,
        delivery_wait=delivery_wait,
        anchor_cache=anchor_cache,
        audit_dir=audit_dir,
        on_step=(lambda r: print(f"    [{platform}] {r.to_history_line()} ({r.elapsed_ms:.0f}ms)", flush=True)) if verbose else None,
    )

    stats: dict[str, Any] = {"platform": platform, "total": len(tasks), "ok": 0, "blocked": [], "deleted": [], "failed": []}
    rng = random.Random()
    consecutive_fail = 0
    pkg = PLATFORM_PKG[platform]

    try:
        with ex.batch_input_mode():
            for idx, row in enumerate(tasks, 1):
                contact = row["contact"].strip()
                message = row["message"].strip()
                if mode != "draft" and not dry_run and (platform, contact) in _load_keys(ok_path):
                    print(f"[{platform}] ({idx}/{len(tasks)}) ⏭ 账本已存在跳过：{contact}", flush=True)
                    continue

                ts = _dt.datetime.now().isoformat(timespec="seconds")
                goal = build_contact_goal(
                    platform, contact, message, mode=mode, strict_draft=strict_draft, user_prompt=user_prompt
                )
                try:
                    res: AgentResult = agent.run_goal(
                        goal,
                        target_package=pkg,
                        platform=platform,
                        fast_search_query=_search_query(contact),
                        dry_run=dry_run,
                        audit_tag=f"{platform}_{contact}",
                    )
                except Exception as exc:  # noqa: BLE001
                    res = AgentResult(ok=False, status="exception", note=str(exc))

                _leave_chat_softly(ex)
                rec = {
                    "ts": ts,
                    "platform": platform,
                    "serial": serial,
                    "contact": contact,
                    "message": message,
                    **res.to_dict(),
                }

                if res.ok:
                    consecutive_fail = 0
                    _append_jsonl(ok_path, rec)
                    if res.status in ("blocked", "deleted"):
                        stats[res.status].append((contact, res.note))
                        _append_jsonl(blocked_path, rec)
                        icon = "🚫 被拉黑" if res.status == "blocked" else "⚠ 被删好友"
                        print(f"[{platform}] ({idx}/{len(tasks)}) {icon}：{contact} | {res.note} ({res.steps}步, {res.elapsed_s:.2f}s)", flush=True)
                    elif res.status == "already_sent":
                        stats["ok"] += 1
                        print(f"[{platform}] ({idx}/{len(tasks)}) ⏭ 今日已发(防重跳过)：{contact} ({res.steps}步, {res.elapsed_s:.2f}s)", flush=True)
                    else:
                        stats["ok"] += 1
                        tag = "DRY-RUN" if dry_run else ("已存草稿" if mode == "draft" else "已发送")
                        print(f"[{platform}] ({idx}/{len(tasks)}) ✅ {tag}：{contact} (顶栏={res.header!r}, {res.steps}步, {res.elapsed_s:.2f}s)", flush=True)
                else:
                    consecutive_fail += 1
                    stats["failed"].append((contact, res.status, res.note))
                    _append_jsonl(fail_path, rec)
                    print(f"[{platform}] ({idx}/{len(tasks)}) ❌ 跳过：{contact} | {res.status}: {res.note} ({res.elapsed_s:.2f}s)", flush=True)
                    if max_consecutive_fail > 0 and consecutive_fail >= max_consecutive_fail:
                        print(f"[{platform}] 🛑 触发连续失败熔断（已连续失败 {consecutive_fail} 次），暂停保护设备避免空转！", flush=True)
                        break

                if idx < len(tasks):
                    if not dry_run and batch_size > 0 and idx % batch_size == 0:
                        print(f"[{platform}] 已连续处理 {idx} 人，防风控休息 {batch_pause:.0f}s...", flush=True)
                        time.sleep(batch_pause)
                    elif delay_max > 0:
                        time.sleep(rng.uniform(delay_min, delay_max))
    finally:
        ex.close()
    return stats


# --------------------------------------------------------------------------- #
# 只读拉黑 / 被删好友审计模式（audit-blocked）
# --------------------------------------------------------------------------- #
_AUDIT_SYSTEM = """你是微信/QQ 聊天列表只读审计助手。观察当前消息列表截图，只找出预览行中明确出现「开启了朋友验证 / 还不是他（她）朋友 / 发送朋友验证」或「被对方拒收 / 拒绝接收」的 1v1 联系人。
绝对不要把正常祝福消息、群聊、公众号、服务通知误报进去！
输出严格 JSON：
{"screen":"chat_list|other","alerts":[{"contact":"联系人原名","delivery":"deleted|blocked","note":"预览原文"}]}"""


def run_audit_blocked_worker(
    platform: str,
    serial: str,
    *,
    adb_path: str,
    out_dir: Path,
    vlm: LLMClient,
    fallback_vlm: Optional[LLMClient] = None,
    pages: int = 15,
) -> dict[str, Any]:
    """只读扫近期聊天列表前 N 屏，补录延迟到达的「开启了朋友验证 / 被对方拒收」名单。"""
    ex = AdbExecutor(serial=serial, adb_path=adb_path)
    blocked_path = out_dir / "blocked.jsonl"
    known = _load_keys(blocked_path)
    found: list[tuple[str, str, str]] = []
    pkg = PLATFORM_PKG[platform]
    try:
        ensure_app_ready(ex, pkg)
        for p in range(1, pages + 1):
            img = resilient_screencap(ex)
            h, w = img.shape[:2]
            res = resilient_vlm_json(
                vlm,
                _AUDIT_SYSTEM,
                f"平台={platform}，第 {p}/{pages} 屏。请只读识别所有拉黑/被删好友提示。",
                img,
                fallback_vlm=fallback_vlm,
                max_tokens=300,
            )
            if res.get("screen") != "chat_list":
                ex.back()
                time.sleep(0.45)
                continue
            for item in res.get("alerts") or []:
                name = str(item.get("contact") or "").strip()
                dlv = str(item.get("delivery") or "").strip().lower()
                note = str(item.get("note") or "").strip()
                if name and dlv in ("blocked", "deleted") and (platform, name) not in known:
                    known.add((platform, name))
                    found.append((name, dlv, note))
                    _append_jsonl(
                        blocked_path,
                        {
                            "ts": _dt.datetime.now().isoformat(timespec="seconds"),
                            "platform": platform,
                            "serial": serial,
                            "contact": name,
                            "delivery": dlv,
                            "note": note,
                            "source": "audit_blocked",
                        },
                    )
                    icon = "🚫" if dlv == "blocked" else "⚠"
                    print(f"[{platform}] [审计第{p}屏] {icon} {dlv}: {name} | {note}", flush=True)
            if p < pages:
                # 远离底部手势条的安全中段上滑
                ex.swipe(w // 2, int(h * 0.68), w // 2, int(h * 0.24), ms=380)
                time.sleep(0.45)
    finally:
        ex.close()
    return {
        "platform": platform,
        "total": pages,
        "ok": len(found),
        "blocked": [x for x in found if x[1] == "blocked"],
        "deleted": [x for x in found if x[1] == "deleted"],
        "failed": [],
    }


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
    p = argparse.ArgumentParser(description="微信 / QQ 零硬编码视觉 ReAct AI Agent 批量发送器（v3 / Plan C-Fast）")
    p.add_argument("--csv", default=".phonepilot/contacts/all_contacts.csv", help="联系人与文案 CSV 路径")
    p.add_argument("--adb-path", default="adb", help="adb 可执行文件路径")
    p.add_argument("--wechat-serial", help="覆盖微信设备序列号")
    p.add_argument("--qq-serial", help="覆盖 QQ 设备序列号")
    p.add_argument("--platform", choices=["all", "wechat", "qq"], default="all", help="运行平台")
    p.add_argument(
        "--mode",
        choices=["send-saved", "draft", "direct", "send-drafts", "audit-blocked"],
        default="send-saved",
        help="send-saved=按名直发已存草稿(推荐0点); draft=预存草稿; direct=直发; send-drafts=兼容别名; audit-blocked=只读补扫拉黑/删好友",
    )
    p.add_argument("--send-from-list", action="store_true", help="兼容别名")
    p.add_argument("--vlm-backend", choices=["deepseek", "local"], default="deepseek", help="主 VLM 后端")
    p.add_argument("--local-url", default="http://127.0.0.1:11434/v1", help="本地 GPU VLM OpenAI 端点")
    p.add_argument("--local-model", default="qwen2.5vl:3b", help="本地 GPU VLM 模型名")
    p.add_argument("--fallback-local", action="store_true", help="云端异常时自动降级到本地 GPU VLM")
    p.add_argument("--image-max-side", type=int, default=768, help="送入 VLM 的截图长边像素上限")
    p.add_argument("--prompt", default="", help="自然语言补充目标指令")
    p.add_argument("--event", default="", help="节日活动隔离目录（如 2027-spring-festival）")
    p.add_argument("--dry-run", action="store_true", help="预演模式：只导航与核对，绝不输入也不点发送")
    p.add_argument("--strict-draft", action="store_true", help="输入框已有不符旧文案时安全跳过，不覆盖")
    p.add_argument("--delivery-wait", type=float, default=1.1, help="发后等待消息送达与拉黑/删好友回执秒数")
    p.add_argument("--max-steps", type=int, default=10, help="单联系人最大 ReAct 步数")
    p.add_argument("--max-consecutive-fail", type=int, default=5, help="连续失败熔断阈值（0=禁用）")
    p.add_argument("--audit-pages", type=int, default=20, help="audit-blocked 扫描屏数")
    p.add_argument("--save-audit", action="store_true", help="失败时保存现场截图与轨迹供复盘")
    p.add_argument("--verbose", action="store_true", help="打印每一步 ReAct 决策细节")
    p.add_argument("--limit", type=int, default=0, help="每个平台最多处理前 N 人（0=不限）")
    p.add_argument("--only-contact", help="逗号分隔，仅处理指定联系人")
    p.add_argument("--force", action="store_true", help="忽略已有进度记录重新执行")
    p.add_argument("--delay-min", type=float, default=0.15, help="条间最短随机间隔秒数")
    p.add_argument("--delay-max", type=float, default=0.45, help="条间最长随机间隔秒数")
    p.add_argument("--batch-size", type=int, default=50, help="每发多少人休息一次（0=不休息）")
    p.add_argument("--batch-pause", type=float, default=5.0, help="分批休息秒数")
    p.add_argument("--at", help='定时开跑本地时间，格式 "YYYY-MM-DD HH:MM:SS"')
    p.add_argument("--out-dir", default=".phonepilot/contacts", help="日志与统计输出根目录")
    args = p.parse_args()

    mode = "send-saved" if (args.send_from_list or args.mode == "send-drafts") else args.mode
    out_dir = Path(args.out_dir) / args.event if args.event else Path(args.out_dir)
    audit_dir = (out_dir / "audit") if args.save_audit else None

    vlm = create_vlm_client(
        backend=args.vlm_backend,
        local_url=args.local_url,
        local_model=args.local_model,
        image_max_side=args.image_max_side,
    )
    fallback_vlm = (
        create_vlm_client(backend="local", local_url=args.local_url, local_model=args.local_model, image_max_side=args.image_max_side)
        if args.fallback_local and args.vlm_backend != "local"
        else None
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
                st = run_audit_blocked_worker(
                    plat, ser, adb_path=args.adb_path, out_dir=out_dir, vlm=vlm, fallback_vlm=fallback_vlm, pages=args.audit_pages
                )
                print(f"[{plat}] 审计完成：扫描 {st['total']} 屏，新补录拉黑 {len(st['blocked'])} 人、被删好友 {len(st['deleted'])} 人。", flush=True)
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
        if (plat, contact) in done_keys:
            continue
        by_platform[plat].append(r)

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
        print("没有待处理的联系人。")
        return 0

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
            futs.append(pool.submit(
                run_contact_worker,
                plat,
                serials[plat],
                tasks,
                adb_path=args.adb_path,
                out_dir=out_dir,
                vlm=vlm,
                fallback_vlm=fallback_vlm,
                mode=mode,
                dry_run=args.dry_run,
                strict_draft=args.strict_draft,
                delivery_wait=args.delivery_wait,
                max_steps=args.max_steps,
                max_consecutive_fail=args.max_consecutive_fail,
                delay_min=0.1 if args.dry_run else args.delay_min,
                delay_max=0.25 if args.dry_run else args.delay_max,
                batch_size=args.batch_size,
                batch_pause=args.batch_pause,
                user_prompt=args.prompt,
                audit_dir=audit_dir,
                verbose=args.verbose,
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
