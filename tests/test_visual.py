"""No ADB or model required. Replay BGR images and adversarial responses."""

import subprocess
from itertools import chain, repeat

import numpy as np
import pytest

pytest.importorskip("cv2")

from phonepilot.executor.base import Executor
from phonepilot.visual.__main__ import Device, policy
from phonepilot.visual.controller import changed, run
from phonepilot.visual.model import parse, resize


def screen(h=200, w=100, value=150):
    a = np.zeros((h, w, 3), np.uint8)
    a[h // 4 :, :] = value
    return a


class Fake(Executor):
    def __init__(self, *frames):
        self.frames = chain(frames, repeat(frames[-1]))
        self.events = []

    def frame(self):
        item = next(self.frames)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, tuple) else (item, "pkg/Main")

    def tap(self, *args):
        self.events.append(("tap", *args))

    def swipe(self, *args):
        self.events.append(("swipe", *args))

    def drag(self, *args):
        self.events.append(("drag", *args))

    def key(self, code):
        self.events.append(code)

    def text(self, text):
        self.events.append(text)

    def foreground(self):
        return "pkg/Main"

    def screencap(self):
        return self.frame()[0]


def simulate(dev, *commands, **kwargs):
    stream = chain(commands, repeat(commands[-1]))

    def model(*args):
        item = next(stream)
        if isinstance(item, Exception):
            raise item
        return parse(item)

    kwargs.setdefault("approve", lambda *_: True)
    return run(dev, model, "test", sleep=lambda _: None, **kwargs)


@pytest.mark.parametrize(
    "command",
    [
        "tap -1 78",
        "tap 1001 0",
        "tap NaN 0",
        "tap 1 1 done",
        "swipe 1 2 1 2",
        "type hi;id",
        "type \n",
        "key power",
        "type $(id)",
        "type  ",
        "scroll north",
        "done\nback",
    ],
)
def test_strict(command):
    with pytest.raises(ValueError):
        parse(command)


@pytest.mark.parametrize("h,w", [(1280, 720), (720, 1280), (720, 720), (2400, 1080), (1600, 2560)])
def test_layout(h, w):
    image = screen(h, w)
    small = resize(image, False)
    assert max(small.shape[:2]) <= 1200
    assert abs(small.shape[1] - small.shape[0] * w / h) <= 1.5
    dev = Fake(image)
    assert simulate(dev, "tap 1000 1000", "done") == "done"
    assert dev.events == [("tap", w - 1, h - 1)]


@pytest.mark.parametrize(
    "command,event",
    [
        ("long_press 0 0", ("swipe", 0, 0, 0, 0, 700)),
        ("swipe 0 0 1000 1000", ("swipe", 0, 0, 99, 199, 300)),
        ("scroll down", ("swipe", 50, 144, 50, 60, 350)),
        ("fling left", ("swipe", 80, 100, 20, 100, 120)),
        ("drag 1000 0 0 1000", ("drag", 99, 0, 0, 199)),
        ("home", "KEYCODE_HOME"),
        ("back", "KEYCODE_BACK"),
        ("enter", "ENTER"),
        ("type 中文 hello", "中文 hello"),
    ],
)
def test_dispatch(command, event):
    dev = Fake(screen())
    assert simulate(dev, command, "done") == "done"
    assert dev.events == [event]


def test_rotate_during_inference():
    dev = Fake(screen(), screen(100, 200))
    assert simulate(dev, "tap 0 0", "tap 1000 0", "done") == "done"
    assert dev.events == [("tap", 199, 0)]


def test_tiny_target_change():
    before = screen()
    after = before.copy()
    after[96:104, 46:54] = 0
    assert not changed(before, after)
    dev = Fake(before, after)
    assert simulate(dev, "tap 500 500", "stop") == "stop"
    assert not dev.events


def test_switch_app():
    dev = Fake(screen(), (screen(), "other/Main"))
    assert simulate(dev, "enter", "stop") == "stop"
    assert not dev.events


def test_stuck_or_blank():
    for command in ("wait", "tap 530 400", "type hello"):
        dev = Fake(screen())
        assert simulate(dev, command) == "stalled"
        assert len(dev.events) <= 1
    blank = Fake(np.zeros_like(screen()))
    assert simulate(blank, "tap 20 30") == "stalled"
    assert not blank.events


def test_cycle():
    a, b = screen(), screen(value=35)
    dev = Fake(a, a, b, b, a, a, b, b, a)
    assert simulate(dev, "back", "tap 200 200", "back", "tap 210 205", "back") == "cycle"
    assert len(dev.events) == 4


def test_confirmation_and_limits():
    dev = Fake(screen())
    assert simulate(dev, "back", approve=None) == "preview"
    assert simulate(dev, "back", approve=lambda *_: False) == "declined"
    assert simulate(dev, "done", steps=1) == "step-limit"
    assert simulate(dev, "done", "stop") == "stop"
    assert simulate(dev, "back", seconds=0) == "deadline"
    assert not dev.events


def test_expiry():
    dev = Fake(screen())
    times = chain([0, 0, 0, 0, 5], repeat(5))
    assert simulate(dev, "back", "stop", clock=lambda: next(times)) == "stop"
    assert not dev.events


def test_retry_and_uncertain():
    dev = Fake(OSError(), screen())
    assert simulate(dev, "oops", "done") == "done"
    assert simulate(dev, TimeoutError()) == "unavailable"
    assert simulate(Fake(OSError()), "back") == "unavailable"

    def uncertain(*args):
        dev.events.append(args)
        raise subprocess.TimeoutExpired("adb", 4)

    dev.tap = uncertain
    assert simulate(dev, "tap 100 300") == "uncertain"
    assert len(dev.events) == 1


def test_emulator_policy():
    allow = policy("输入 battery", ["pkg"])
    assert allow(parse("type battery"), "", "pkg/Main")
    assert not allow(parse("type other"), "", "pkg/Main")
    assert not allow(parse("tap 1 2"), "", "pkg.other/Main")
    assert not policy("立即支付", ["pkg"])(parse("tap 1 2"), "", "pkg/Main")
    assert not policy("删除", ["pkg"])(parse("tap 1 2"), "", "pkg/Main")


def test_bad_adb_exit(monkeypatch):
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 1, b"", b"")
    )
    with pytest.raises(OSError):
        Device().tap(12, 10)


def test_no_effect_changing_targets():
    dev = Fake(screen())
    assert simulate(dev, "tap 100 300", "tap 700 300", "tap 300 700") == "no-effect"
    assert len(dev.events) == 2


def test_refine_after_wait_and_done():
    detail = []

    def decide(image, task, history, refine, timeout):
        detail.append(refine)
        return parse("wait" if len(detail) == 1 else "done")

    assert (
        run(Fake(screen()), decide, "test", approve=lambda *_: True, sleep=lambda _: None) == "done"
    )
    assert detail == [False, True, True]


def test_late_approval():
    dev = Fake(screen())
    times = chain([0] * 5, repeat(16))
    assert simulate(dev, "tap 200 500", "stop", clock=lambda: next(times)) == "stop"
    assert not dev.events


def test_cli_text_no_shell(monkeypatch):
    dev = Device()
    calls = []
    monkeypatch.setattr(dev, "_shell", lambda *args: calls.append(args) or "other/IME")
    dev.text("abc hello")
    assert calls == [("input", "text", "abc%shello")]
    with pytest.raises(RuntimeError):
        dev.text("中文")
    assert len(calls) == 2
