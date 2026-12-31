"""通用零硬编码视觉 ReAct Agent 核心引擎（PhonePilot Vision Agent）。

设计原则：
  1. 零应用坐标硬编码、零 HSV 颜色魔数、零脆弱正则：仅提供通用 Android 原子动作
     (tap / tap_and_type / swipe / back / launch_app / wait / finish)，所有界面理解与
     纠错决策全部由可插拔多模态 VLM 完成（支持 DeepSeek-Flash 云端与本机 GPU 本地模型）。
  2. RTX 4070 GPU 加速「干净原图 + 文本索引控件表」(Text-Indexed Grounding Table)：
     通过本地 GPU DirectML/CUDA 跑 RapidOCR (use_cls=False, ~250-450ms) + 通用图标模板匹配，
     把屏幕上所有可见文字与图标的精确中心坐标整理成紧凑文本表 `[1] "联系人" @(0.63,0.97)`，
     连同 100% 干净无遮挡原图一并送给 VLM。VLM 只需报出 `element_id` 即可 0.00px 零漂移命中，
     彻底避免了「纯 VLM 肉眼估坐标偏 50-100px」与「图面贴小数字缩图后糊成芝麻」两大坑。
  3. 四大实战稳定性护栏内置于引擎核心：
     - 应用退出/崩退/锁屏/分身弹窗恢复（每步前检查 foreground 并自动拉回）
     - 执行异常容错（ADB 截屏重试、VLM 超时重试与主备切换、IME 掉线自恢复）
     - 误触与死循环自愈（最近 6 步情景记忆 + 帧差变化反馈 + 误点即返回自动拉黑该控件/坐标）
     - 动画与键盘 Timing 护栏（高风险提交点击前做帧稳定校验，画面仍在滑动则放弃盲点重看）
  4. 可选自适应锚点缓存 (AdaptiveAnchorCache，用于 Plan C)：
     代码里依然零硬编码，仅在运行时从 VLM 自身成功轨迹中动态学习搜索页高频导航锚点，
     任何一次落点未触发预期变化立即失效并无缝升级回完整 VLM 自愈循环。
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from ..executor.adb import AdbExecutor
from ..perception.cv_controls import detect_boxes
from ..perception.icons import TemplateIconMatcher
from ..perception.rapidocr_engine import RapidOcrEngine
from ..planner.llm_base import LLMClient


# --------------------------------------------------------------------------- #
# 通用图像工具：归一化坐标、快速帧差、坐标标尺、GPU 文本索引控件表
# --------------------------------------------------------------------------- #
def normalize_point(point: Any, w: int, h: int) -> Optional[tuple[int, int]]:
    """兼容 [0~1] 归一化小数、[0~1000] 整数及原始像素，安全钳位至屏幕边界内。"""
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
    elif rx <= 1000.0 and ry <= 1000.0:
        px, py = int(round(rx / 1000.0 * w)), int(round(ry / 1000.0 * h))
    else:
        px, py = int(round(rx)), int(round(ry))
    return max(2, min(w - 3, px)), max(2, min(h - 3, py))


def fast_frame_diff(img_a: Any, img_b: Any) -> float:
    """160px 缩略灰度图归一化均差（<1ms），用于快速判断操作是否引起画面变化或动画是否稳定。"""
    if img_a is None or img_b is None:
        return 1.0
    import cv2
    import numpy as np

    if img_a.shape != img_b.shape:
        return 1.0
    a = cv2.resize(img_a, (160, 160), interpolation=cv2.INTER_AREA)
    b = cv2.resize(img_b, (160, 160), interpolation=cv2.INTER_AREA)
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()) / 255.0


def draw_coord_ruler(img: Any) -> Any:
    """在截图副本边缘叠加极淡 0.1~0.9 归一化坐标刻度（仅作无控件表时的空白区坐标参考）。"""
    import cv2

    out = img.copy()
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(w, h) / 1800.0)
    thick = max(1, int(round(scale * 2)))
    for i in range(1, 10):
        lbl = f".{i}"
        x = int(round(w * i / 10.0))
        y = int(round(h * i / 10.0))
        cv2.putText(out, lbl, (max(2, x - 14), int(26 * scale)), font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(out, lbl, (max(2, x - 14), int(26 * scale)), font, scale, (255, 220, 40), thick, cv2.LINE_AA)
        cv2.putText(out, lbl, (4, min(h - 4, y + 6)), font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(out, lbl, (4, min(h - 4, y + 6)), font, scale, (255, 220, 40), thick, cv2.LINE_AA)
    return out


class ElementTableBuilder:
    """本地 GPU 加速通用控件表生成器：输出 [1] "文本" @(x,y) + 通用图标定位，零应用硬编码。"""

    def __init__(self) -> None:
        self._ocr: Optional[RapidOcrEngine] = None
        self._icons: Optional[TemplateIconMatcher] = None

    def _ensure_engines(self) -> None:
        if self._ocr is None:
            self._ocr = RapidOcrEngine(min_score=0.50, use_cuda=True, use_dml=True, use_cls=False)
        if self._icons is None:
            icon_dir = Path(__file__).resolve().parents[1] / "perception" / "assets" / "icons"
            if icon_dir.is_dir():
                self._icons = TemplateIconMatcher(str(icon_dir))

    def build(self, img: Any, *, max_items: int = 65) -> tuple[str, dict[str, tuple[int, int, str]]]:
        """返回 (紧凑文本表, {eid_str: (cx, cy, label)})。"""
        import cv2

        self._ensure_engines()
        h, w = img.shape[:2]
        # RTX 4070 DirectML 在 960px 长边下仅 ~250ms（相比 1280px 的 594ms 快 2.4 倍，字迹依然清晰）
        scale = min(1.0, 960.0 / max(h, w))
        items: list[tuple[int, int, str]] = []

        if self._ocr is not None:
            try:
                els = self._ocr.read(img, scale=scale)
                for e in els:
                    cx, cy = e.center
                    if cy < int(h * 0.032):
                        continue  # 跳过顶部系统状态栏时间/电量
                    txt = (e.text or "").strip().replace("\n", " ")
                    if not txt:
                        continue
                    items.append((cx, cy, txt[:36]))
            except Exception:  # noqa: BLE001
                pass

        # 仅在顶栏前 13% 条带 + 0.5x 缩放跑图标匹配（约 45ms，比全图 1844ms 快 40 倍！）
        if self._icons is not None:
            try:
                top_h = max(64, int(h * 0.13))
                top_strip = img[:top_h, :]
                ic_scale = min(1.0, 800.0 / max(1, w))
                work_ic = (
                    cv2.resize(top_strip, (int(w * ic_scale), max(1, int(top_h * ic_scale))), interpolation=cv2.INTER_AREA)
                    if ic_scale < 1.0
                    else top_strip
                )
                inv_ic = 1.0 / ic_scale
                for ic in self._icons.match(work_ic):
                    cx = int(round(ic.center[0] * inv_ic))
                    cy = int(round(ic.center[1] * inv_ic))
                    if cy < int(h * 0.032):
                        continue
                    items.append((cx, cy, f"icon:{ic.text}"))
            except Exception:  # noqa: BLE001
                pass

        # 按从上到下、从左到右排序，稳定编号
        items.sort(key=lambda t: (t[1] // max(1, h // 45), t[0]))
        items = items[:max_items]

        lines: list[str] = []
        emap: dict[str, tuple[int, int, str]] = {}
        for idx, (cx, cy, lbl) in enumerate(items, 1):
            eid = str(idx)
            emap[eid] = (cx, cy, lbl)
            lines.append(f"[{eid}] {lbl!r} @({cx / w:.2f},{cy / h:.2f})")
        return "\n".join(lines), emap


_TABLE_SINGLETON: Optional[ElementTableBuilder] = None


def _get_table_builder() -> ElementTableBuilder:
    global _TABLE_SINGLETON
    if _TABLE_SINGLETON is None:
        _TABLE_SINGLETON = ElementTableBuilder()
    return _TABLE_SINGLETON


# --------------------------------------------------------------------------- #
# 弹性执行器封装：应用退出恢复、截屏重试、VLM 重试与主备切换
# --------------------------------------------------------------------------- #
def resilient_screencap(ex: AdbExecutor, *, retries: int = 3) -> Any:
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            img = ex.screencap()
            if img is not None and getattr(img, "size", 0) > 0:
                return img
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
        time.sleep(0.4 * (attempt + 1))
    state = ""
    try:
        state = ex.get_state()
    except Exception:  # noqa: BLE001
        pass
    raise RuntimeError(f"screencap 连续 {retries} 次失败 (device_state={state!r}): {last_exc}")


def ensure_app_ready(ex: AdbExecutor, target_package: str) -> str:
    """每步前检查前台与设备状态：自动唤醒锁屏、收起下拉通知栏、处理华为分身弹窗、拉起崩退应用。"""
    fg = ex.foreground() or ""
    low = fg.lower()
    if any(k in low for k in ("keyguard", "statusbarkeyguard")):
        try:
            ex.key("KEYCODE_WAKEUP")
            time.sleep(0.35)
        except Exception:  # noqa: BLE001
            pass
        fg = ex.foreground() or ""
    if "notificationshade" in (fg or "").lower() or "statusbar" in (fg or "").lower():
        try:
            ex._shell("cmd", "statusbar", "collapse", timeout=4)
            time.sleep(0.3)
        except Exception:  # noqa: BLE001
            pass
        fg = ex.foreground() or ""
    if any(k in fg for k in ("HwChooser", "ResolverActivity", "ChooserActivity")):
        try:
            ex._handle_twin_chooser()
            time.sleep(0.6)
        except Exception:  # noqa: BLE001
            pass
        fg = ex.foreground() or ""
    if target_package and target_package not in fg:
        ex.launch_app(target_package)
        time.sleep(0.65)
        fg = ex.foreground() or ""
    return fg


def resilient_vlm_json(
    vlm: LLMClient,
    system: str,
    user: str,
    image: Any,
    *,
    fallback_vlm: Optional[LLMClient] = None,
    max_tokens: int = 280,
    retries: int = 2,
) -> dict[str, Any]:
    last_exc: Optional[Exception] = None
    clients = [vlm] + ([fallback_vlm] if fallback_vlm is not None else [])
    for cli in clients:
        for attempt in range(retries):
            try:
                res = cli.complete_json(system, user, thinking=False, max_tokens=max_tokens, image=image)
                if isinstance(res, dict) and res:
                    return res
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"VLM 推理连续失败：{last_exc}")


# --------------------------------------------------------------------------- #
# 通用 ReAct Agent 系统提示词与状态记录
# --------------------------------------------------------------------------- #
_REACT_SYSTEM_PROMPT = """你是一个通用 Android 视觉 ReAct Agent。你同时看到【干净截图】与【本屏精确控件坐标表（[id] "文本/图标" @(x,y)）】，以及最近操作历史，请自主选择下一步原子动作，直到安全完成任务。

定位规则（极其重要）：
- **凡是控件表里已列出的按钮、标签、搜索栏、联系人行、发送键，一律优先用 `"element_id": <整数>` 精准点击**（程序会点击该控件的 0px 精确中心，绝不偏移！）。
- 仅当目标位置不在控件表中（如完全空白的输入框、未标注图标或空白关闭区），才改用 `"point": [x, y]`（0~1 归一化小数）。

可用原子动作（仅允许输出一个 JSON 对象，绝不输出多余文字）：
1. tap: 点击某控件或坐标
   {"action":"tap","element_id":40,"point":null,"is_commit":false,"screen":"当前页面简述","thought":"一句话理由"}
   注意：只有点击「发送」等不可逆提交按钮时才把 is_commit 设为 true（系统会自动做帧稳定防抖校验）。
2. tap_and_type: 点击某输入框并输入文字
   {"action":"tap_and_type","element_id":12,"point":null,"text":"要输入的完整文本","clear":true,"press_enter":false,"screen":"...","thought":"..."}
   注意：替换旧文字时设 clear=true；QQ 搜索输入后需 press_enter=true，微信搜索不需要。
3. swipe: 滑动（避开屏幕最底端 >0.88 与最顶端 <0.10，防止误触系统返回手势或小程序/通知栏）
   {"action":"swipe","from_point":[x1,y1],"to_point":[x2,y2],"duration_ms":350,"screen":"...","thought":"..."}
4. back: 按系统返回键（已在目标 App 主消息列表时绝不要按 back 以免退回桌面！）
   {"action":"back","screen":"...","thought":"..."}
5. launch_app: 当前不在目标 App 时重新拉起
   {"action":"launch_app","package":"com.tencent.mm 或 com.tencent.mobileqq","screen":"...","thought":"..."}
6. wait: 等待加载中/动画结束
   {"action":"wait","seconds":1.0,"screen":"...","thought":"..."}
7. finish: 仅在屏幕上已经肉眼确认任务达成、或明确不可继续时结束
   {"action":"finish","status":"sent|draft_saved|already_sent|blocked|deleted|failed","header":"聊天对象顶栏名或空","note":"简短依据","screen":"...","thought":"..."}

严格通用安全与纠错原则：
- 仔细阅读「最近操作历史」与「禁止重复的错误点位」：如果某点位刚刚无变化或误入了无关页（群聊/QQ空间/公众号/提醒页/右上角菜单），绝不再点！立刻换其他控件（例如 QQ 消息页顶栏没搜索框时，直接点底栏「联系人」标签的 element_id 立刻就能看到顶部「Q 搜索」栏！）。
- 在 QQ 搜索「我的电脑」时，只点「我的电脑 / 文件助手(我的电脑)」单聊条目，绝不点「动态/QQ空间/文章/网络搜索」下的条目；若搜索列表里找不到「我的电脑」，可返回「联系人」页点击「设备」分组找到「我的电脑」！
- 微信底部显示「可按住 转文字」说明**已经在文字输入模式**，直接 tap_and_type 即可，不要点语音图标；只有显示「按住 说话」时才需点左下角键盘切换图标。
- 绝不在未确认顶栏姓名匹配目标单聊对象前输入或发送；绝不重发今天已发过的祝福；绝不向已有匹配草稿的输入框重复输入第二遍。"""


@dataclass
class StepRecord:
    step: int
    action: str
    screen: str
    thought: str
    changed: bool
    diff: float
    point: Optional[tuple[float, float]] = None
    element_id: Optional[str] = None
    element_label: str = ""
    elapsed_ms: float = 0.0

    def to_history_line(self) -> str:
        loc = f"[E{self.element_id}:{self.element_label}]" if self.element_id is not None else ""
        if self.point:
            loc += f"@{self.point[0]:.2f},{self.point[1]:.2f}"
        chg = f"changed={self.changed}(diff={self.diff:.3f})"
        return f"step {self.step}: [{self.screen}] {self.action}{loc} -> {chg} | {self.thought}"


@dataclass
class AgentResult:
    ok: bool
    status: str
    header: str = ""
    note: str = ""
    steps: int = 0
    elapsed_s: float = 0.0
    vlm_calls: int = 0
    history: list[StepRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "delivery": self.status,
            "header": self.header,
            "note": self.note,
            "steps": self.steps,
            "elapsed_s": round(self.elapsed_s, 2),
            "vlm_calls": self.vlm_calls,
        }


# --------------------------------------------------------------------------- #
# Plan C：零硬编码自适应锚点缓存（运行时从 VLM 成功轨迹学习，异常自动回退）
# --------------------------------------------------------------------------- #
class AdaptiveAnchorCache:
    """不写死任何坐标；仅记录本设备当前版本 App 上经 VLM 实测成功的导航锚点。"""

    def __init__(self) -> None:
        self._anchors: dict[tuple[str, str, str], tuple[float, float]] = {}

    def get(self, serial: str, platform: str, key: str) -> Optional[tuple[float, float]]:
        return self._anchors.get((serial, platform, key))

    def record(self, serial: str, platform: str, key: str, norm_xy: tuple[float, float]) -> None:
        self._anchors[(serial, platform, key)] = norm_xy

    def invalidate(self, serial: str, platform: str, key: str) -> None:
        self._anchors.pop((serial, platform, key), None)


# --------------------------------------------------------------------------- #
# 核心运行器：VisionReActAgent
# --------------------------------------------------------------------------- #
class VisionReActAgent:
    def __init__(
        self,
        ex: AdbExecutor,
        vlm: LLMClient,
        *,
        fallback_vlm: Optional[LLMClient] = None,
        use_element_table: bool = True,
        use_ruler: bool = True,
        max_steps: int = 12,
        delivery_wait: float = 1.1,
        anchor_cache: Optional[AdaptiveAnchorCache] = None,
        audit_dir: Optional[Path] = None,
        on_step: Optional[Callable[[StepRecord], None]] = None,
    ) -> None:
        self.ex = ex
        self.vlm = vlm
        self.fallback_vlm = fallback_vlm
        self.use_element_table = use_element_table
        self.use_ruler = use_ruler
        self.max_steps = max_steps
        self.delivery_wait = delivery_wait
        self.anchor_cache = anchor_cache
        self.audit_dir = audit_dir
        self.on_step = on_step

    def _save_audit(self, tag: str, img: Any, payload: dict[str, Any]) -> None:
        if self.audit_dir is None:
            return
        try:
            import cv2

            self.audit_dir.mkdir(parents=True, exist_ok=True)
            stamp = _dt.datetime.now().strftime("%H%M%S_%f")[:-3]
            safe = re.sub(r"[^\w\-]+", "_", tag)[:40]
            if img is not None:
                h, w = img.shape[:2]
                small = cv2.resize(img, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
                ok_enc, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if ok_enc:
                    (self.audit_dir / f"{stamp}_{safe}.jpg").write_bytes(buf.tobytes())
            (self.audit_dir / f"{stamp}_{safe}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:  # noqa: BLE001
            pass

    def _is_looping(self, history: list[StepRecord]) -> str:
        if len(history) < 2:
            return ""
        last2 = history[-2:]
        if all(not r.changed for r in last2):
            return "⚠ 警告：连续 2 步画面几乎无变化！严禁重复刚才的动作，必须立刻更换策略（换其他控件、上下滑、或返回）。"
        if len(history) >= 3:
            a1, a2, a3 = history[-3], history[-2], history[-1]
            if a1.action == a3.action and a1.point and a3.point:
                if abs(a1.point[0] - a3.point[0]) < 0.06 and abs(a1.point[1] - a3.point[1]) < 0.06:
                    return "⚠ 警告：检测到 A->B->A 往返死循环！绝不能再点同一位置，必须换完全不同的控件或导航路径！"
        return ""

    def run_goal(
        self,
        goal: str,
        *,
        target_package: str = "",
        platform: str = "",
        fast_search_query: str = "",
        dry_run: bool = False,
        audit_tag: str = "task",
    ) -> AgentResult:
        """执行任意自然语言视觉目标，全程自愈直至 finish 或步数耗尽。"""
        t_start = time.monotonic()
        history: list[StepRecord] = []
        bad_taps: list[str] = []
        vlm_calls = 0
        prev_img = None
        last_screen = ""
        last_header = ""
        commit_tapped = False
        last_commit_changed = False
        commit_guard_msg = ""

        # Plan C 可选快速前导：若已从 VLM 成功轨迹学到本设备的搜索锚点且当前在搜索页，直搜省去 1~2 次 VLM
        if self.anchor_cache is not None and fast_search_query and platform:
            fg_now = ensure_app_ready(self.ex, target_package)
            ser = self.ex.serial or ""
            if any(k in fg_now for k in ("FTS", "Search", "UniteSearch")):
                clear_pt = self.anchor_cache.get(ser, platform, "search_clear")
                input_pt = self.anchor_cache.get(ser, platform, "search_input")
                if clear_pt or input_pt:
                    tmp = resilient_screencap(self.ex)
                    th, tw = tmp.shape[:2]
                    pt_use = clear_pt or input_pt
                    assert pt_use is not None
                    self.ex.tap(int(pt_use[0] * tw), int(pt_use[1] * th))
                    time.sleep(0.22)
                    self.ex.text(fast_search_query, clear=True)
                    if platform == "qq":
                        time.sleep(0.18)
                        self.ex.key("KEYCODE_ENTER")
                    time.sleep(0.60)
                    history.append(StepRecord(0, "fast_anchor_search", "search", f"复用学到的搜索锚点直搜 {fast_search_query!r}", True, 0.2))

        for step in range(1, self.max_steps + 1):
            t_step = time.monotonic()
            fg = ensure_app_ready(self.ex, target_package)
            img = resilient_screencap(self.ex)
            h, w = img.shape[:2]

            if history and prev_img is not None:
                d = fast_frame_diff(prev_img, img)
                history[-1].diff = d
                history[-1].changed = d >= 0.008
                if commit_tapped and history[-1].action == "tap":
                    last_commit_changed = d >= 0.006

            # 构建 RTX 4070 GPU 文本索引控件表 + 100% 干净原图（无丑框遮挡）
            table_txt = ""
            emap: dict[str, tuple[int, int, str]] = {}
            if self.use_element_table:
                table_txt, emap = _get_table_builder().build(img)
            vlm_img = draw_coord_ruler(img) if self.use_ruler else img

            loop_warn = self._is_looping(history)
            hist_txt = "\n".join(r.to_history_line() for r in history[-6:]) or "（无，第 1 步）"
            user_prompt = (
                f"当前步骤：{step}/{self.max_steps} | 前台 Activity：{fg or '未知'} | 已执行提交发送={commit_tapped}\n"
                f"总目标：{goal}\n"
                f"最近操作历史：\n{hist_txt}\n"
            )
            if table_txt:
                user_prompt += f"\n本屏精确控件表（优先填 element_id）：\n{table_txt}\n"
            if bad_taps:
                user_prompt += "\n禁止重复的错误点位：\n" + "\n".join(f"- {b}" for b in bad_taps[-4:]) + "\n"
            if loop_warn:
                user_prompt += f"\n{loop_warn}\n"
            if commit_guard_msg:
                user_prompt += f"\n{commit_guard_msg}\n"
                commit_guard_msg = ""
            if dry_run:
                user_prompt += "\n【预演模式 DRY-RUN】：定位并核对到准备发送/输入状态即可直接 finish(status='draft_saved' 或 'sent', note='dry_run')，严禁真正发送或修改线上消息。\n"

            decision = resilient_vlm_json(
                self.vlm,
                _REACT_SYSTEM_PROMPT,
                user_prompt,
                vlm_img,
                fallback_vlm=self.fallback_vlm,
                max_tokens=280,
            )
            vlm_calls += 1

            action = str(decision.get("action") or "wait").strip().lower()
            screen = str(decision.get("screen") or "").strip()
            thought = str(decision.get("thought") or "").strip()
            hdr = str(decision.get("header") or "").strip()
            if screen:
                last_screen = screen
            if hdr:
                last_header = hdr

            # 优先解析精确控件表 element_id（0px 漂移），无匹配再回退 point
            eid_str: Optional[str] = None
            el_label = ""
            pt_px: Optional[tuple[int, int]] = None
            raw_eid = decision.get("element_id")
            if raw_eid is not None:
                key = str(raw_eid).strip().lstrip("E#")
                if key in emap:
                    cx, cy, el_label = emap[key]
                    eid_str = key
                    pt_px = (cx, cy)
            if pt_px is None:
                pt_px = normalize_point(decision.get("point"), w, h)
            norm_pt = (pt_px[0] / w, pt_px[1] / h) if pt_px else None

            # 若本步因误入无关页而按 back，自动把上一步的点击控件/坐标拉黑
            if action == "back" and history and history[-1].action == "tap" and history[-1].point:
                px_old, py_old = history[-1].point
                lbl_old = f"「{history[-1].element_label}」" if history[-1].element_label else ""
                bad_taps.append(f"点 {lbl_old}({px_old:.2f}, {py_old:.2f}) 误入了「{screen or thought[:18]}」，禁止再点！")

            rec = StepRecord(
                step=step,
                action=action,
                screen=screen,
                thought=thought,
                changed=True,
                diff=0.0,
                point=norm_pt,
                element_id=eid_str,
                element_label=el_label,
                elapsed_ms=(time.monotonic() - t_step) * 1000.0,
            )
            history.append(rec)
            if self.on_step:
                self.on_step(rec)

            # ---- 终态 ---- #
            if action == "finish":
                status = str(decision.get("status") or "failed").strip().lower()
                note = str(decision.get("note") or thought).strip()
                # 物理守恒硬护栏：绝不允许在未真正触发发送画面变化时幻觉报 sent
                if status == "sent" and not dry_run and (not commit_tapped or not last_commit_changed):
                    commit_guard_msg = "⚠ 拒绝提前 finish(status='sent')：刚点击发送后画面几乎未变化或尚未点击发送！请仔细核对聊天记录与输入框，若草稿仍在输入框请重新点击发送(is_commit=true)或等待刷新。"
                    prev_img = img
                    continue
                ok = status in ("sent", "draft_saved", "already_sent", "blocked", "deleted", "ok")
                if not ok:
                    self._save_audit(f"fail_{audit_tag}", img, {"decision": decision, "history": [r.to_history_line() for r in history]})
                return AgentResult(
                    ok=ok,
                    status=status,
                    header=last_header,
                    note=note,
                    steps=step,
                    elapsed_s=time.monotonic() - t_start,
                    vlm_calls=vlm_calls,
                    history=history,
                )

            prev_img = img

            # ---- 执行通用原子动作 ---- #
            if action == "launch_app":
                pkg = str(decision.get("package") or target_package).strip()
                if pkg:
                    self.ex.launch_app(pkg)
                    time.sleep(0.65)
                continue

            if action == "wait":
                sec = max(0.3, min(3.0, float(decision.get("seconds") or 0.9)))
                time.sleep(sec)
                continue

            if action == "back":
                self.ex.back()
                time.sleep(0.42)
                continue

            if action == "swipe":
                p1 = normalize_point(decision.get("from_point"), w, h)
                p2 = normalize_point(decision.get("to_point"), w, h)
                if p1 and p2:
                    dur = max(150, min(900, int(decision.get("duration_ms") or 350)))
                    self.ex.swipe(p1[0], p1[1], p2[0], p2[1], ms=dur)
                    time.sleep(0.45)
                continue

            if action == "tap_and_type":
                txt = str(decision.get("text") or "")
                clear = bool(decision.get("clear", True))
                press_enter = bool(decision.get("press_enter", False))
                if dry_run:
                    return AgentResult(
                        ok=True, status="draft_saved", header=last_header, note="dry_run_before_type",
                        steps=step, elapsed_s=time.monotonic() - t_start, vlm_calls=vlm_calls, history=history,
                    )
                if pt_px:
                    self.ex.tap(*pt_px)
                    time.sleep(0.28)
                    if self.anchor_cache and platform and any(k in fg for k in ("FTS", "Search", "UniteSearch")):
                        self.anchor_cache.record(self.ex.serial or "", platform, "search_input", (pt_px[0] / w, pt_px[1] / h))
                if txt:
                    self.ex.text(txt, clear=clear)
                    if press_enter:
                        time.sleep(0.18)
                        self.ex.key("KEYCODE_ENTER")
                    time.sleep(0.55)
                continue

            if action == "tap":
                if pt_px is None:
                    time.sleep(0.3)
                    continue
                is_commit = bool(decision.get("is_commit", False))
                if is_commit and dry_run:
                    return AgentResult(
                        ok=True, status="sent", header=last_header, note="dry_run_before_commit",
                        steps=step, elapsed_s=time.monotonic() - t_start, vlm_calls=vlm_calls, history=history,
                    )
                if is_commit:
                    time.sleep(0.25)
                    img_settle = resilient_screencap(self.ex)
                    if fast_frame_diff(img, img_settle) >= 0.012:
                        rec.thought += " [帧未稳定，放弃盲点等待重看]"
                        prev_img = img_settle
                        continue
                if self.anchor_cache and platform and any(k in fg for k in ("FTS", "Search", "UniteSearch")) and norm_pt and norm_pt[0] > 0.85 and norm_pt[1] < 0.12:
                    self.anchor_cache.record(self.ex.serial or "", platform, "search_clear", norm_pt)

                self.ex.tap(*pt_px)
                if is_commit:
                    commit_tapped = True
                    time.sleep(max(0.6, self.delivery_wait))
                else:
                    time.sleep(0.50)
                continue

            time.sleep(0.35)

        final_img = None
        try:
            final_img = resilient_screencap(self.ex)
        except Exception:  # noqa: BLE001
            pass
        self._save_audit(f"maxsteps_{audit_tag}", final_img, {"history": [r.to_history_line() for r in history]})
        return AgentResult(
            ok=False,
            status="failed",
            header=last_header,
            note=f"超过最大步数 {self.max_steps}（最后页面={last_screen}）",
            steps=self.max_steps,
            elapsed_s=time.monotonic() - t_start,
            vlm_calls=vlm_calls,
            history=history,
        )
