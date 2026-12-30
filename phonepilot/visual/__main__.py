"""python -m phonepilot.visual --help"""

import argparse
import base64
import os
import signal
import subprocess
from pathlib import Path

import numpy as np
import yaml

from ..config import DEFAULTS
from ..executor.adb import AdbExecutor
from ..risk.gate import RiskGate
from .controller import run
from .model import Qwen


class Device(AdbExecutor):
    allowed = None

    def _run(self, *args, timeout=None):
        result = super()._run(*args, timeout=min(timeout or 4, 4))
        if result.returncode or b"Exception" in result.stderr or b"Error:" in result.stderr:
            raise OSError("adb command failed")
        return result

    def frame(self):
        focus = self.foreground()
        if not focus:
            raise OSError("no foreground")
        if self.allowed and focus.split("/", 1)[0] not in self.allowed:
            raise RuntimeError("前台应用超出测试范围")
        try:
            return self.screencap(), focus
        except RuntimeError as exc:
            raise OSError("invalid screenshot") from exc

    def drag(self, x1, y1, x2, y2):
        self._shell("input", "draganddrop", *map(str, (x1, y1, x2, y2, 650)))

    def text(self, value):
        # Do not switch the user's IME or clear an existing field.
        if value.isascii():
            self._shell("input", "text", value.replace(" ", "%s"))
        else:
            ime = self._shell("settings", "get", "secure", "default_input_method").strip()
            if ime != "com.android.adbkeyboard/.AdbIME":
                raise RuntimeError("Chinese input needs active ADBKeyboard")
            msg = base64.b64encode(value.encode()).decode()
            self._shell(
                "am",
                "broadcast",
                "-p",
                "com.android.adbkeyboard",
                "-a",
                "ADB_INPUT_B64",
                "--es",
                "msg",
                msg,
            )


def policy(task, auto_package=None):
    cfg = DEFAULTS["risk"]
    gate = RiskGate(
        auto_confirm_low=False,
        high_risk_markers=cfg["high_risk_markers"],
        forbidden_markers=cfg["forbidden_markers"],
    )

    def approve(a, desc, fg):
        target = f"{task} {desc} {a.text}"
        if gate.is_forbidden(target):
            return False
        if auto_package:
            if fg.split("/", 1)[0] not in auto_package or gate.classify(a, target).value == "high":
                return False
            return not (a.kind in ("home", "long_press", "drag") or a.text and a.text not in task)
        return gate.approve(a, f"{fg} {target}", is_coordinate=True)

    return approve


class Deadline(BaseException):
    pass


def expire(*_):
    raise Deadline()


def main():
    p = argparse.ArgumentParser(description="Qwen4 视觉操作，默认只预览一步")
    p.add_argument("task")
    p.add_argument("--serial", required=True)
    p.add_argument("--adb", default="adb")
    p.add_argument("--valet", type=Path, help="本机网关配置，默认读取环境变量 PHONEPILOT_KEY")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--seconds", type=int, default=90)
    p.add_argument("--warmup", action="store_true", help="先以合成图预热，单独限时 180 秒")
    p.add_argument("--execute", action="store_true", help="逐步确认后执行")
    p.add_argument("--test-package", action="append", help="仅用于隔离模拟器，对指定前台包自动执行")
    args = p.parse_args()
    if not (0 < args.steps <= 100 and 0 < args.seconds <= 600):
        p.error("steps 1..100, seconds 1..600")
    key = os.environ.get("PHONEPILOT_KEY")
    if args.valet:
        key = yaml.safe_load(args.valet.read_text())["server"]["api_key"]
        if isinstance(key, list):
            key = key[0]
    if not key:
        p.error("需要 PHONEPILOT_KEY 或 --valet")
    dev = Device(serial=args.serial, adb_path=args.adb, timeout=4)
    if args.test_package and (
        not args.execute
        or not args.serial.startswith("emulator-")
        or dev._shell("getprop", "ro.kernel.qemu").strip() != "1"
    ):
        p.error("--test-package 需要 --execute 和 Android 模拟器")
    dev.allowed = args.test_package
    gate = policy(args.task, args.test_package) if args.execute else None
    signal.signal(signal.SIGALRM, expire)
    model = Qwen(key)
    try:
        if args.warmup:
            signal.alarm(180)
            print("预热中")
            model(np.zeros((320, 320, 3), np.uint8), "等待", [], False, 180)
        signal.alarm(args.seconds)
        result = run(dev, model, args.task, approve=gate, steps=args.steps, seconds=args.seconds)
    except Deadline:
        result = "deadline"
    except KeyboardInterrupt:
        result = "interrupted"
    except RuntimeError as exc:
        result = str(exc)
    except (OSError, ValueError, subprocess.TimeoutExpired, KeyError, IndexError, TypeError) as exc:
        result = "unavailable " + type(exc).__name__
    finally:
        signal.alarm(0)
        dev.close()
    print(result)
    return 0 if result in ("done", "preview") else 1


if __name__ == "__main__":
    raise SystemExit(main())
