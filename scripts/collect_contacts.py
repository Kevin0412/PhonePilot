"""从已连接的 Android 设备采集微信/QQ 联系人名单与分组/标签（纯本地 ADB + RapidOCR，零 LLM 成本）。

默认输出到 `.phonepilot/contacts/`（已被 `.gitignore` 忽略，避免个人隐私名单误入 Git）：
  - wechat_contacts.json：微信各标签成员与去重总名单
  - qq_contacts.json：QQ 各分组（含空分组）及成员名单
  - all_contacts.csv：合并后的总表（UTF-8-SIG，含 platform/contact/groups/message 列，便于后续填写个性化祝福语）

用法示例：
  python scripts/collect_contacts.py \\
    --adb-path adb \\
    --wechat-serial <WECHAT_DEVICE_SERIAL> \\
    --qq-serial <QQ_DEVICE_SERIAL>
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from phonepilot.executor.adb import AdbExecutor
from phonepilot.perception.rapidocr_engine import RapidOcrEngine


TAG_RE = re.compile(r"^(.+?)\s*[（(](\d+)[）)]$")
QQ_COUNT_RE = re.compile(r"^(\d+)\s*/\s*(\d+)$")
QQ_STATUS_HINTS = (
    "在线",
    "离线",
    "请留言",
    "WiFi",
    "WIFI",
    "5G",
    "4G",
    "3G",
    "2G",
    "TIM",
    "Mac",
    "iPad",
    "iPhone",
    "PC",
    "手机",
    "平板",
    "电脑",
    "听歌中",
    "学习中",
    "恋爱中",
    "游戏中",
    "睡觉中",
    "摸鱼中",
    "忙碌",
    "离开",
    "隐身",
    "请勿打扰",
)


def _img_diff(a: Any, b: Any) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 1.0
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()) / 255.0


def _box_xy(el) -> tuple[int, int, int, int]:
    xs = [p[0] for p in el.box]
    ys = [p[1] for p in el.box]
    return min(xs), min(ys), max(xs), max(ys)


def _group_rows(els, *, y_tol: int = 28) -> list[list[tuple[int, int, int, int, str]]]:
    items = []
    for e in els:
        txt = (e.text or "").strip()
        if not txt:
            continue
        x0, y0, x1, y1 = _box_xy(e)
        items.append((x0, y0, x1, y1, txt))
    items.sort(key=lambda it: ((it[1] + it[3]) // 2, it[0]))
    rows: list[list[tuple[int, int, int, int, str]]] = []
    for it in items:
        yc = (it[1] + it[3]) // 2
        if rows:
            prev_yc = sum((r[1] + r[3]) // 2 for r in rows[-1]) / len(rows[-1])
            if abs(yc - prev_yc) <= y_tol:
                rows[-1].append(it)
                continue
        rows.append([it])
    for r in rows:
        r.sort(key=lambda it: it[0])
    return rows


# --------------------------------------------------------------------------- #
# 微信通讯录标签 + 成员采集
# --------------------------------------------------------------------------- #
def _extract_wechat_tag_rows(els, w: int, h: int) -> list[dict[str, Any]]:
    """从「通讯录标签」页面解析 (标签名, 人数, y_center)。"""
    tags: list[dict[str, Any]] = []
    y_min = int(h * 0.16)
    y_max = int(h * 0.92)
    for row in _group_rows(els, y_tol=26):
        left = [it for it in row if it[0] < int(w * 0.65) and y_min <= (it[1] + it[3]) // 2 <= y_max]
        if not left:
            continue
        # 标签标题行左边距很小（x0 < 0.12*w）且字高偏大（>= 44）
        if left[0][0] > int(w * 0.12):
            continue
        text = "".join(it[4] for it in left).strip()
        m = TAG_RE.match(text)
        if m:
            yc = (left[0][1] + left[0][3]) // 2
            tags.append({"name": m.group(1).strip(), "expected": int(m.group(2)), "y": yc})
    return tags


def _extract_wechat_member_names(els, w: int, h: int) -> list[str]:
    """从微信标签成员页（或通讯录页）提取当前屏的联系人名称。"""
    y_min = int(h * 0.115)       # 兼容无搜索框的「未设置标签的朋友」页（首行在 y≈460）
    y_max = int(h * 0.935)
    x_name_min = int(w * 0.15)   # 跳过左侧字母标题(x~45)和头像内文字(x~135)
    x_name_max = int(w * 0.24)   # 联系人名左对齐在 ~0.18*w
    x_right_cut = int(w * 0.92)  # 跳过右侧 A-Z 索引栏
    min_h = max(28, int(h * 0.013))

    names: list[str] = []
    for row in _group_rows(els, y_tol=26):
        kept = [
            it for it in row
            if it[0] < x_right_cut and y_min <= (it[1] + it[3]) // 2 <= y_max
        ]
        if not kept:
            continue
        # 取该行位于姓名起始区之后的文字块（忽略头像上误识的英文/数字）
        name_parts = [it for it in kept if it[0] >= x_name_min]
        if not name_parts:
            continue
        first = name_parts[0]
        if first[0] > x_name_max:
            continue
        if max(it[3] - it[1] for it in name_parts) < min_h:
            continue
        joined = "".join(it[4] for it in name_parts).strip()
        if not joined or joined in {"搜索", "添加", "移出", "批量设置", "通讯录", "微信", "发现", "我"}:
            continue
        names.append(joined)
    return names


def collect_wechat_tags(executor: AdbExecutor, ocr: RapidOcrEngine) -> dict[str, Any]:
    """从当前已打开的微信「通讯录标签」页（或「通讯录」页）采集所有标签及全部成员。"""
    img = executor.screencap()
    h, w = img.shape[:2]
    els = ocr.read(img)

    # 若当前停在某个标签详情页（例如「未设置标签的朋友」或某具体标签内），先 back 回「通讯录标签」
    for _ in range(3):
        texts = [e.text.strip() for e in els]
        if any("通讯录标签" in t for t in texts) or ("通讯录" in texts and "标签" in texts):
            break
        executor.back()
        time.sleep(0.8)
        img = executor.screencap()
        els = ocr.read(img)

    # 若当前还在「通讯录」主页，自动点「标签」进入「通讯录标签」
    texts = [e.text.strip() for e in els]
    if not any("通讯录标签" in t for t in texts):
        tag_entry = [e for e in els if e.text.strip() == "标签" and e.center[1] < int(h * 0.6)]
        if tag_entry:
            executor.tap(*tag_entry[0].center)
            time.sleep(0.9)
            img = executor.screencap()
            els = ocr.read(img)

    # 先扫一遍「通讯录标签」页（支持标签较多时向下翻页）
    discovered_tags: OrderedDict[str, int] = OrderedDict()
    prev_img = None
    for _ in range(6):
        cur_tags = _extract_wechat_tag_rows(els, w, h)
        for t in cur_tags:
            discovered_tags.setdefault(t["name"], t["expected"])
        if prev_img is not None and _img_diff(prev_img, img) < 0.004:
            break
        # 若底部留白明显（最后一个标签距底部 > 20% 屏高），无需再滑
        if cur_tags and cur_tags[-1]["y"] < int(h * 0.78):
            break
        prev_img = img
        executor.swipe(w // 2, int(h * 0.78), w // 2, int(h * 0.30), ms=420)
        time.sleep(0.55)
        img = executor.screencap()
        els = ocr.read(img)

    # 回到标签页顶部
    if prev_img is not None:
        for _ in range(5):
            executor.swipe(w // 2, int(h * 0.30), w // 2, int(h * 0.80), ms=350)
            time.sleep(0.35)

    print(f"[WeChat] 发现 {len(discovered_tags)} 个标签：{dict(discovered_tags)}", flush=True)

    tag_members: dict[str, dict[str, Any]] = {}
    contact_to_tags: OrderedDict[str, list[str]] = OrderedDict()

    for tag_name, expected in discovered_tags.items():
        # 在当前标签页找该标签坐标（必要时向下滑找到它）
        found_y = None
        for _ in range(6):
            img = executor.screencap()
            els = ocr.read(img)
            for t in _extract_wechat_tag_rows(els, w, h):
                if t["name"] == tag_name:
                    found_y = t["y"]
                    break
            if found_y is not None:
                break
            executor.swipe(w // 2, int(h * 0.78), w // 2, int(h * 0.32), ms=400)
            time.sleep(0.5)

        if found_y is None:
            print(f"[WeChat] ⚠ 未定位到标签 {tag_name}，跳过", flush=True)
            continue

        executor.tap(int(w * 0.25), found_y)
        time.sleep(0.85)

        members: list[str] = []
        seen: set[str] = set()
        prev_page_img = None
        stagnant = 0
        max_pages = max(5, expected // 4 + 12)

        for page in range(max_pages):
            pimg = executor.screencap()
            pels = ocr.read(pimg)
            page_names = _extract_wechat_member_names(pels, w, h)
            new_cnt = 0
            for nm in page_names:
                if nm not in seen:
                    seen.add(nm)
                    members.append(nm)
                    new_cnt += 1

            if expected <= 8 and page == 0 and len(members) >= expected:
                break
            if prev_page_img is not None and _img_diff(prev_page_img, pimg) < 0.004:
                stagnant += 1
                if stagnant >= 2:
                    break
            elif new_cnt == 0 and page > 0:
                stagnant += 1
                if stagnant >= 2:
                    break
            else:
                stagnant = 0

            prev_page_img = pimg
            executor.swipe(w // 2, int(h * 0.78), w // 2, int(h * 0.30), ms=650)
            time.sleep(0.45)

        tag_members[tag_name] = {
            "expected": expected,
            "collected": len(members),
            "members": members,
        }
        is_untagged = "未设置标签" in tag_name
        for nm in members:
            tags_list = contact_to_tags.setdefault(nm, [])
            if not is_untagged and tag_name not in tags_list:
                tags_list.append(tag_name)

        print(f"[WeChat] 标签「{tag_name}」完成：采集 {len(members)} / 标称 {expected}", flush=True)
        executor.back()
        time.sleep(0.75)

    return {
        "platform": "wechat",
        "serial": executor.serial,
        "tags": tag_members,
        "unique_contacts": len(contact_to_tags),
        "contacts": [
            {"name": nm, "tags": tlist if tlist else ["未分组"]}
            for nm, tlist in contact_to_tags.items()
        ],
    }


# --------------------------------------------------------------------------- #
# QQ 联系人分组 + 成员采集
# --------------------------------------------------------------------------- #
def _extract_qq_group_headers(els, w: int, h: int) -> list[dict[str, Any]]:
    """识别 QQ 分组页上的分组行：左侧分组名 + 右侧 `online/total`。"""
    headers: list[dict[str, Any]] = []
    y_min = int(h * 0.14)
    y_max = int(h * 0.94)
    for row in _group_rows(els, y_tol=26):
        yc = int(sum((it[1] + it[3]) // 2 for it in row) / len(row))
        if not (y_min <= yc <= y_max):
            continue
        right_cnt = None
        for it in row:
            if it[0] > int(w * 0.82):
                m = QQ_COUNT_RE.match(it[4].strip())
                if m:
                    right_cnt = (int(m.group(1)), int(m.group(2)))
                    break
        if right_cnt is None:
            continue
        left_parts = [it for it in row if it[0] < int(w * 0.55)]
        if not left_parts:
            continue
        raw_name = "".join(it[4] for it in left_parts).strip()
        # 去掉折叠箭头被 OCR 识别成的前缀点/三角符号
        clean_name = re.sub(r"^[·•▸▾▶▼>\.\s]+", "", raw_name).strip()
        if not clean_name:
            continue
        headers.append({
            "name": clean_name,
            "online": right_cnt[0],
            "total": right_cnt[1],
            "y": yc,
        })
    return headers


def _is_qq_status_line(text: str) -> bool:
    t = text.strip()
    if not t:
        return True
    if t.startswith(("·", "•", "[", "【")) and any(k in t for k in QQ_STATUS_HINTS):
        return True
    if t in {"在线", "离线", "手机在线", "电脑在线", "WiFi在线", "4G在线", "5G在线"}:
        return True
    if any(k in t for k in ("在线", "离线请留言", "手机在线", "电脑在线", "WiFi在线", "5G在线", "4G在线")):
        return True
    return False


def _extract_qq_member_rows(
    els,
    w: int,
    h: int,
    *,
    y_start: int,
    y_end: int,
) -> list[dict[str, str]]:
    """从展开的 QQ 分组区域 [y_start, y_end] 提取好友昵称/备注和状态签名。"""
    x_min = int(w * 0.08)   # 头像在 x < 140，文字起始在 x ≈ 150~170
    x_max = int(w * 0.22)
    rows: list[tuple[int, int, str]] = []
    for r in _group_rows(els, y_tol=20):
        # 过滤掉含右侧 N/M 计数的分组头
        if any(it[0] > int(w * 0.82) and QQ_COUNT_RE.match(it[4].strip()) for it in r):
            continue
        parts = [it for it in r if it[0] >= x_min and it[0] < int(w * 0.90)]
        if not parts:
            continue
        yc = (parts[0][1] + parts[0][3]) // 2
        if not (y_start < yc < y_end):
            continue
        if parts[0][0] > x_max:
            continue
        txt = "".join(it[4] for it in parts).strip()
        if not txt or txt in {"消息", "频道", "联系人", "动态", "分组", "好友", "群聊", "机器人", "设备"}:
            continue
        rows.append((yc, parts[0][3] - parts[0][1], txt))

    rows.sort(key=lambda x: x[0])

    # 按行距配对：同一好友的「名字行」与「状态/个性签名行」间距在 32~82px；相邻好友间距 > 95px
    members: list[dict[str, str]] = []
    i = 0
    while i < len(rows):
        yc, _, txt = rows[i]
        # 若孤立出现一条明显是状态的行（顶部滚入的残行），直接跳过
        if _is_qq_status_line(txt):
            i += 1
            continue
        status = ""
        if i + 1 < len(rows):
            dy = rows[i + 1][0] - yc
            if 28 <= dy <= 85:
                status = rows[i + 1][2]
                i += 2
            else:
                i += 1
        else:
            i += 1
        # 去掉 QQ 列表里紧贴昵称右侧的 VIP/SVIP 铭牌误拼接（不动真实姓名尾字如「年」）
        clean_name = re.sub(r"(?:SVIP|VIP)\d*$", "", txt).strip()
        if not clean_name:
            clean_name = txt
        members.append({"name": clean_name, "status": status})
    return members


def collect_qq_groups(executor: AdbExecutor, ocr: RapidOcrEngine) -> dict[str, Any]:
    """从当前已打开的 QQ「联系人 -> 分组」页采集所有分组及成员。"""
    img = executor.screencap()
    h, w = img.shape[:2]
    els = ocr.read(img)

    # 若页面上「bilibili」或其他分组已被展开，先把它们统一检查并收起
    headers = _extract_qq_group_headers(els, w, h)
    # 探测是否某个分组下面紧跟非分组行（已展开）
    for idx, hd in enumerate(headers):
        next_y = headers[idx + 1]["y"] if idx + 1 < len(headers) else int(h * 0.92)
        if next_y - hd["y"] > 180:
            # 该分组当前是展开的，先点击收起，恢复干净的初始折叠态
            executor.tap(int(w * 0.12), hd["y"])
            time.sleep(0.55)
            img = executor.screencap()
            els = ocr.read(img)
            headers = _extract_qq_group_headers(els, w, h)
            break

    # 记录全部分组元数据（按顺序）
    all_groups: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for hd in headers:
        all_groups[hd["name"]] = {"online": hd["online"], "total": hd["total"], "members": []}

    print(f"[QQ] 发现 {len(all_groups)} 个分组：{ {k: v['total'] for k, v in all_groups.items()} }", flush=True)

    group_names = list(all_groups.keys())
    for g_idx, gname in enumerate(group_names):
        meta = all_groups[gname]
        if meta["total"] == 0:
            continue

        # 滑回顶部找到该分组并点开
        target_y = None
        for _ in range(4):
            img = executor.screencap()
            els = ocr.read(img)
            for hd in _extract_qq_group_headers(els, w, h):
                if hd["name"] == gname:
                    target_y = hd["y"]
                    break
            if target_y is not None:
                break
            executor.swipe(w // 2, int(h * 0.35), w // 2, int(h * 0.85), ms=350)
            time.sleep(0.45)

        if target_y is None:
            print(f"[QQ] ⚠ 未找到分组「{gname}」，跳过", flush=True)
            continue

        # 点击展开分组；若首帧展开区内无成员（可能原本已展开被点成了收起），再点一次展开
        executor.tap(int(w * 0.12), target_y)
        time.sleep(0.75)

        # 后续分组名称集合（用来判断何时滑出了本分组）
        later_groups = set(group_names[g_idx + 1:])
        members: list[dict[str, str]] = []
        seen: set[str] = set()
        prev_img = None
        stagnant = 0
        max_pages = max(6, meta["total"] // 5 + 15)

        for page in range(max_pages):
            pimg = executor.screencap()
            pels = ocr.read(pimg)
            pheaders = _extract_qq_group_headers(pels, w, h)

            cur_hd = next((hd for hd in pheaders if hd["name"] == gname), None)
            next_hd = next((hd for hd in pheaders if hd["name"] in later_groups), None)

            y_start = (cur_hd["y"] + 45) if cur_hd else int(h * 0.11)
            y_end = (next_hd["y"] - 35) if next_hd else int(h * 0.945)

            page_members = (
                _extract_qq_member_rows(pels, w, h, y_start=y_start, y_end=y_end)
                if y_end > y_start + 30
                else []
            )
            if page == 0 and not page_members and cur_hd is not None:
                executor.tap(int(w * 0.12), cur_hd["y"])
                time.sleep(0.75)
                pimg = executor.screencap()
                pels = ocr.read(pimg)
                pheaders = _extract_qq_group_headers(pels, w, h)
                cur_hd = next((hd for hd in pheaders if hd["name"] == gname), None)
                next_hd = next((hd for hd in pheaders if hd["name"] in later_groups), None)
                y_start = (cur_hd["y"] + 45) if cur_hd else int(h * 0.11)
                y_end = (next_hd["y"] - 35) if next_hd else int(h * 0.945)
                if y_end > y_start + 30:
                    page_members = _extract_qq_member_rows(pels, w, h, y_start=y_start, y_end=y_end)

            for m in page_members:
                if m["name"] not in seen:
                    seen.add(m["name"])
                    members.append(m)

            # 看到下一个分组头，说明本分组已经到底了
            if next_hd is not None:
                break
            if prev_img is not None and _img_diff(prev_img, pimg) < 0.004:
                stagnant += 1
                if stagnant >= 2:
                    break
            else:
                stagnant = 0

            prev_img = pimg
            executor.swipe(w // 2, int(h * 0.78), w // 2, int(h * 0.32), ms=680)
            time.sleep(0.45)

        meta["collected"] = len(members)
        meta["members"] = members
        print(f"[QQ] 分组「{gname}」完成：采集 {len(members)} / 标称 {meta['total']}", flush=True)

        # 滑回顶部并收起该分组，以便下一个分组定位干净
        for _ in range(min(18, max_pages)):
            cimg = executor.screencap()
            cels = ocr.read(cimg)
            cheaders = _extract_qq_group_headers(cels, w, h)
            cur_hd = next((hd for hd in cheaders if hd["name"] == gname), None)
            if cur_hd is not None:
                executor.tap(int(w * 0.12), cur_hd["y"])
                time.sleep(0.6)
                break
            executor.swipe(w // 2, int(h * 0.22), w // 2, int(h * 0.88), ms=260)
            time.sleep(0.3)

    return {
        "platform": "qq",
        "serial": executor.serial,
        "groups": all_groups,
        "total_collected": sum(len(v["members"]) for v in all_groups.values()),
    }


# --------------------------------------------------------------------------- #
# 导出与入口
# --------------------------------------------------------------------------- #
def export_csv(out_csv: Path, wechat_data: dict | None, qq_data: dict | None) -> int:
    rows: list[dict[str, str]] = []
    if wechat_data:
        for c in wechat_data.get("contacts", []):
            rows.append({
                "platform": "wechat",
                "serial": wechat_data.get("serial") or "",
                "contact": c["name"],
                "groups": " | ".join(c.get("tags", [])),
                "status": "",
                "message": "",
            })
    if qq_data:
        for gname, ginfo in qq_data.get("groups", {}).items():
            for m in ginfo.get("members", []):
                rows.append({
                    "platform": "qq",
                    "serial": qq_data.get("serial") or "",
                    "contact": m["name"],
                    "groups": gname,
                    "status": m.get("status", ""),
                    "message": "",
                })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["platform", "serial", "contact", "groups", "status", "message"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> int:
    p = argparse.ArgumentParser(description="从手机微信 / 平板 QQ 采集联系人名单与分组/标签")
    p.add_argument("--adb-path", default="adb", help="adb 可执行文件路径")
    p.add_argument("--wechat-serial", help="微信所在设备序列号")
    p.add_argument("--qq-serial", help="QQ 所在设备序列号")
    p.add_argument("--out", default=".phonepilot/contacts", help="输出目录（默认 .phonepilot/contacts，已被 gitignore）")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    wechat_res = None
    qq_res = None

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = {}
        if args.wechat_serial:
            ex_wx = AdbExecutor(serial=args.wechat_serial, adb_path=args.adb_path)
            ocr_wx = RapidOcrEngine(min_score=0.55)
            futs["wechat"] = pool.submit(collect_wechat_tags, ex_wx, ocr_wx)
        if args.qq_serial:
            ex_qq = AdbExecutor(serial=args.qq_serial, adb_path=args.adb_path)
            ocr_qq = RapidOcrEngine(min_score=0.55)
            futs["qq"] = pool.submit(collect_qq_groups, ex_qq, ocr_qq)

        if "wechat" in futs:
            wechat_res = futs["wechat"].result()
            (out_dir / "wechat_contacts.json").write_text(
                json.dumps(wechat_res, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        if "qq" in futs:
            qq_res = futs["qq"].result()
            (out_dir / "qq_contacts.json").write_text(
                json.dumps(qq_res, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    # 仅重跑单一平台时，保留另一平台已落盘的 JSON 一起合并到 all_contacts.csv
    if wechat_res is None and (out_dir / "wechat_contacts.json").is_file():
        wechat_res = json.loads((out_dir / "wechat_contacts.json").read_text(encoding="utf-8"))
    if qq_res is None and (out_dir / "qq_contacts.json").is_file():
        qq_res = json.loads((out_dir / "qq_contacts.json").read_text(encoding="utf-8"))

    total_rows = export_csv(out_dir / "all_contacts.csv", wechat_res, qq_res)
    elapsed = time.monotonic() - t0
    print(f"\n=== 采集完成（耗时 {elapsed:.1f}s），共导出 {total_rows} 条记录到 {out_dir} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
