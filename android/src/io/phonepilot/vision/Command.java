package io.phonepilot.vision;

import java.util.*;
import java.util.regex.*;

final class Command {
  static final String XY = "(?: [0-9]{1,3}| 1000)";
  static final Pattern VALID =
      Pattern.compile(
          "(?:tap|long_press)"
              + XY
              + XY
              + "|(?:swipe|drag)"
              + XY
              + XY
              + XY
              + XY
              + "|(?:scroll|fling) (?:up|down|left|right)|type [a-zA-Z0-9一-鿿"
              + " .,!?_@+-]{1,64}|back|home|enter|wait|done|stop");
  final String raw, kind;
  final String[] parts;

  Command(String value) {
    raw = value.trim();
    if (!VALID.matcher(raw).matches()) throw new IllegalArgumentException("无法识别动作");
    parts = raw.split(" ");
    kind = parts[0];
  }

  int px(int index, int length) {
    return Math.round((length - 1) * Integer.parseInt(parts[index]) / 1000f);
  }

  String name() {
    return kind.equals("type") ? "输入 " + (raw.length() - 5) + " 字" : raw;
  }

  boolean points() {
    return kind.equals("tap")
        || kind.equals("long_press")
        || kind.equals("swipe")
        || kind.equals("drag");
  }

  boolean near(Command other) {
    if (other == null || !kind.equals(other.kind)) return false;
    if (!points()) return raw.equals(other.raw);
    for (int i = 1; i < parts.length; i++)
      if (Math.abs(Integer.parseInt(parts[i]) - Integer.parseInt(other.parts[i])) > 35)
        return false;
    return true;
  }

  String[] args(int w, int h) {
    switch (kind) {
      case "tap":
        return new String[] {"input", "tap", "" + px(1, w), "" + px(2, h)};
      case "long_press":
        return swipe(px(1, w), px(2, h), px(1, w), px(2, h), 700);
      case "drag":
      case "swipe":
        return swipe(px(1, w), px(2, h), px(3, w), px(4, h), kind.equals("drag") ? 650 : 300);
      case "scroll":
      case "fling":
        int dx = parts[1].equals("left") ? 1 : parts[1].equals("right") ? -1 : 0;
        int dy = parts[1].equals("down") ? 1 : parts[1].equals("up") ? -1 : 0;
        return swipe(
            w / 2 + dx * w / 5,
            h / 2 + dy * h / 5,
            w / 2 - dx * w / 5,
            h / 2 - dy * h / 5,
            kind.equals("scroll") ? 350 : 120);
      case "back":
      case "home":
      case "enter":
        return new String[] {"input", "keyevent", "KEYCODE_" + kind.toUpperCase(Locale.ROOT)};
      case "type":
        String v = raw.substring(5);
        if (!v.matches("[\\x20-\\x7e]+")) throw new IllegalArgumentException("请人工输入中文");
        return new String[] {"input", "text", v.replace(" ", "%s")};
      default:
        throw new IllegalArgumentException();
    }
  }

  private String[] swipe(int x, int y, int x2, int y2, int ms) {
    return new String[] {
      "input",
      kind.equals("drag") ? "draganddrop" : "swipe",
      "" + x,
      "" + y,
      "" + x2,
      "" + y2,
      "" + ms
    };
  }
}
