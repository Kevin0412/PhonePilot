"""Bounded screen -> decision -> recheck -> dispatch loop."""

import http.client
import subprocess
import time

import cv2
import numpy as np

from ..agent.gestures import execute_action
from ..agent.safety import validate_point


def describe(a, size):
    if a.point:
        return f"{a.kind} {validate_point(a.point, size)}"
    if a.from_norm:
        return f"{a.kind} {validate_point(a.from_norm, size)} -> {validate_point(a.to_norm, size)}"
    if a.kind == "text":
        return f"type ({len(a.text)}字符)"
    return (a.kind + " " + (a.key or a.direction)).strip()


def changed(before, after, a=None):
    if before.shape != after.shape:
        return True
    h, w = before.shape[:2]

    def differs(x, y, fraction):
        delta = cv2.absdiff(x, y).max(axis=2)
        return np.count_nonzero(delta > 36) > fraction * delta.size

    if differs(cv2.resize(before, (128, 128)), cv2.resize(after, (128, 128)), 0.055):
        return True
    for pt in (a.point, a.from_norm, a.to_norm) if a else ():
        if pt:
            x, y = validate_point(pt, (w, h))
            r = max(4, min(h, w) // 32)
            region = np.s_[max(0, y - r) : y + r, max(0, x - r) : x + r]
            if differs(before[region], after[region], 0.08):
                return True
    return False


def similar(a, b):
    if (a.kind, a.key, a.direction, a.text) != (b.kind, b.key, b.direction, b.text):
        return False
    return all(
        abs(x - y) < 0.035
        for p, q in zip((a.point, a.from_norm, a.to_norm), (b.point, b.from_norm, b.to_norm))
        if p and q
        for x, y in zip(p, q)
    )


def run(
    device,
    model,
    task,
    *,
    approve=None,
    steps=24,
    seconds=90,
    emit=print,
    sleep=time.sleep,
    clock=time.monotonic,
):
    """approve=None is a single proposal. Only observation errors may be retried."""
    start = clock()
    history, actions = [], []
    previous = candidate = None
    candidate_fg = None
    stalled = failures = unchanged_inputs = 0
    checking = False
    for step in range(steps):
        if clock() - start >= seconds:
            return "deadline"
        if stalled >= 5:
            return "stalled"
        if step:
            sleep(min(1.2, 0.35 + 0.2 * stalled))
        detail = bool(stalled or failures or checking)
        try:
            image, fg = device.frame()
            stamp = clock()
            h, w = image.shape[:2]
            if np.ptp(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)) < 8:
                stalled += 1
                checking = False
                emit("blank")
                continue
            if previous is not None and previous.shape != image.shape:
                actions.clear()
                history.clear()
                previous = None
                checking = False
                detail = True
            static = previous is not None and not changed(previous, image, actions[-1])
            if static:
                detail = True
            else:
                unchanged_inputs = 0
            budget = seconds - (clock() - start)
            if budget <= 0:
                return "deadline"
            a = model(image, task, history, detail, min(8, budget))
            elapsed = clock() - stamp
            desc = describe(a, (w, h))
            emit(f"{step + 1} {w}x{h} {'detail' if detail else 'fast'} {elapsed:.2f}s {desc}")
            if a.kind == "stop":
                return "stop"
            if approve is None:
                return "preview"
            if a.kind == "wait":
                stalled += 1
                checking = False
                history.append("wait")
                continue
            if elapsed > 4:
                stalled += 1
                checking = False
                emit("expired")
                continue
            if not a.is_terminal:
                if static and unchanged_inputs >= 2:
                    return "no-effect"
                if static and similar(actions[-1], a):
                    history.append("上次操作后画面未变化，禁止重复该操作，重新判断")
                    stalled += 1
                    checking = False
                    emit("no progress")
                    continue
                seq = actions + [a]
                for n in () if a.kind in ("scroll", "fling") else (1, 2, 3):
                    if len(seq) >= 2 * n + 1 and all(
                        similar(seq[-i], seq[-i - n]) for i in range(1, n + 2)
                    ):
                        return "cycle"
                if not approve(a, desc, fg):
                    return "declined"
            fresh, new_fg = device.frame()
            if clock() - start >= seconds:
                return "deadline"
            if clock() - stamp > 15 or fg != new_fg or changed(image, fresh, a):
                stalled += 1
                checking = False
                emit("stale")
                continue
            failures = 0
            if a.kind == "done":
                if checking and fg == candidate_fg and not changed(candidate, image):
                    return "done"
                candidate, candidate_fg = image, fg
                checking = True
                stalled += 1
                continue
        except (
            OSError,
            http.client.HTTPException,
            subprocess.TimeoutExpired,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            cv2.error,
        ) as exc:
            failures += 1
            emit("observation failed: " + type(exc).__name__)
            checking = False
            if failures >= 3:
                return "unavailable"
            sleep(0.25 * 2**failures)
            continue

        # Never replay an input if the transport timed out after dispatch.
        point = validate_point(a.point, (w, h)) if a.point else None
        try:
            if a.kind == "drag":
                device.drag(
                    *validate_point(a.from_norm, (w, h)), *validate_point(a.to_norm, (w, h))
                )
            else:
                execute_action(device, a, point=point, image_wh=(w, h))
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            emit("execution uncertain: " + type(exc).__name__)
            return "uncertain"
        unchanged_inputs = unchanged_inputs + 1 if static else 1
        previous = image
        actions.append(a)
        history.append(describe(a, (1001, 1001)))
        checking = False
        stalled = 0
    return "step-limit"
