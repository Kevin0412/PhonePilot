package io.phonepilot.vision;

import android.app.*;
import android.content.*;
import android.graphics.*;
import android.os.*;
import android.provider.Settings;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.util.*;
import java.util.concurrent.*;
import rikka.shizuku.Shizuku;

public final class Pilot extends Service implements ServiceConnection {
  static volatile Pilot running;

  static void cancel() {
    Pilot p = running;
    if (p != null) p.finish("已手动停止");
  }

  final Handler ui = new Handler(Looper.getMainLooper());
  final ExecutorService worker = Executors.newSingleThreadExecutor();
  final Shizuku.UserServiceArgs args =
      new Shizuku.UserServiceArgs(new ComponentName("io.phonepilot.vision", Shell.class.getName()))
          .daemon(false)
          .processNameSuffix("screen")
          .version(1);
  volatile int epoch = 1;
  volatile boolean ended, paused, approved;
  volatile IScreen screen;
  Vision api;
  String task, locked;
  boolean auto, bound;
  NotificationManager nm;
  WindowManager wm;
  LinearLayout bar;
  TextView info;
  Button pause, ok;
  volatile Rect overlay = new Rect();
  TextView markerView;

  void clearPoint() {
    if (markerView != null && markerView.isAttachedToWindow()) wm.removeViewImmediate(markerView);
    markerView = null;
  }

  void showPoint(Command c, int w, int h) {
    clearPoint();
    if (!c.points()) return;
    markerView = new TextView(this);
    markerView.setText("⊕");
    markerView.setTextColor(0xffff4a37);
    markerView.setGravity(Gravity.CENTER);
    markerView.setTextSize(30);
    WindowManager.LayoutParams lp =
        new WindowManager.LayoutParams(
            dp(44),
            dp(44),
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                | WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
                | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT);
    lp.gravity = Gravity.TOP | Gravity.LEFT;
    lp.x = c.px(1, w) - dp(22);
    lp.y = c.px(2, h) - dp(22);
    lp.alpha = .78f;
    try {
      wm.addView(markerView, lp);
    } catch (Exception e) {
      takeover("标记不可用");
    }
  }

  final Shizuku.OnBinderDeadListener died = () -> ui.post(() -> finish("Shizuku 已断开"));
  static final String CHANNEL = "pilot-task";

  public IBinder onBind(Intent i) {
    return null;
  }

  PendingIntent action(String a) {
    return PendingIntent.getService(
        this, 0, new Intent(this, Pilot.class).setAction(a), PendingIntent.FLAG_IMMUTABLE);
  }

  Notification note(String msg) {
    return new Notification.Builder(this, CHANNEL)
        .setSmallIcon(android.R.drawable.ic_menu_view)
        .setOngoing(true)
        .setOnlyAlertOnce(true)
        .setContentTitle("PhonePilot")
        .setContentText(msg)
        .addAction(android.R.drawable.ic_media_pause, "暂停接管", action("pause"))
        .addAction(android.R.drawable.ic_delete, "停止", action("stop"))
        .build();
  }

  int dp(int x) {
    return Math.round(getResources().getDisplayMetrics().density * x);
  }

  Button button(String name, Runnable r) {
    Button b = new Button(this);
    b.setPadding(0, 0, 0, 0);
    b.setMinWidth(0);
    b.setMinimumWidth(0);
    b.setTextSize(14);
    b.setText(name);
    b.setOnClickListener(v -> r.run());
    bar.addView(b, dp(58), dp(46));
    return b;
  }

  void makeBar() {
    wm = getSystemService(WindowManager.class);
    bar = new LinearLayout(this);
    bar.setBackgroundColor(0xff133541);
    bar.setGravity(Gravity.CENTER_VERTICAL);
    View marker = new View(this);
    marker.setBackgroundColor(0xff23d7b6);
    bar.addView(marker, dp(6), dp(46));
    info = new TextView(this);
    info.setTextColor(Color.WHITE);
    info.setTextSize(12);
    info.setGravity(Gravity.CENTER);
    bar.addView(info, dp(110), dp(46));
    ok =
        button(
            "执行",
            () -> {
              clearPoint();
              ok.setEnabled(false);
              approved = true;
            });
    ok.setEnabled(false);
    pause =
        button(
            "接管",
            () -> {
              if (paused) resumeRun();
              else takeover("人工接管");
            });
    button("停止", () -> finish("已停止")).setTextColor(0xffb00020);
    WindowManager.LayoutParams lp =
        new WindowManager.LayoutParams(
            -2,
            -2,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                | WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL,
            PixelFormat.TRANSLUCENT);
    lp.gravity = Gravity.TOP | Gravity.LEFT;
    lp.y = dp(70);
    info.setOnTouchListener(
        new View.OnTouchListener() {
          float x, y;
          int left, top;

          public boolean onTouch(View v, MotionEvent e) {
            if (e.getAction() == MotionEvent.ACTION_DOWN) {
              x = e.getRawX();
              y = e.getRawY();
              left = lp.x;
              top = lp.y;
            }
            if (e.getAction() == MotionEvent.ACTION_MOVE) {
              lp.x = Math.max(0, left + Math.round(e.getRawX() - x));
              lp.y = Math.max(0, top + Math.round(e.getRawY() - y));
              wm.updateViewLayout(bar, lp);
            }
            return true;
          }
        });
    bar.getViewTreeObserver()
        .addOnPreDrawListener(
            () -> {
              int[] p = new int[2];
              bar.getLocationOnScreen(p);
              overlay = new Rect(p[0], p[1], p[0] + bar.getWidth(), p[1] + bar.getHeight());
              return true;
            });
    wm.addView(bar, lp);
  }

  @Override
  public int onStartCommand(Intent i, int flags, int id) {
    String a = i == null ? "" : i.getAction();
    if (!"start".equals(a)) {
      if ("pause".equals(a) && running == this) takeover("人工接管");
      else if (!"pause".equals(a) || running == null) finish("已停止");
      return START_NOT_STICKY;
    }
    if (running != null) return START_NOT_STICKY;
    running = this;
    api = Main.client;
    task = Main.goal;
    auto = Main.auto;
    Main.client = null;
    nm = getSystemService(NotificationManager.class);
    nm.createNotificationChannel(
        new NotificationChannel(CHANNEL, "任务控制", NotificationManager.IMPORTANCE_LOW));
    startForeground(91, note("正在连接 Shizuku"));
    try {
      if (api == null
          || !nm.areNotificationsEnabled()
          || nm.getNotificationChannel(CHANNEL).getImportance() == 0)
        throw new IllegalStateException();
      makeBar();
      message("连接中");
      Shizuku.addBinderDeadListener(died);
      Shizuku.bindUserService(args, this);
      bound = true;
      ui.postDelayed(
          () -> {
            if (screen == null) finish("连接超时");
          },
          10000);
      ui.postDelayed(() -> finish("已达 3 分钟上限"), 180000);
    } catch (Exception e) {
      finish("请检查 Shizuku、通知和悬浮窗权限");
    }
    return START_NOT_STICKY;
  }

  public void onServiceConnected(ComponentName n, IBinder b) {
    if (ended) return;
    screen = IScreen.Stub.asInterface(b);
    if (!paused) startLoop(5);
  }

  public void onServiceDisconnected(ComponentName n) {
    finish("服务断开");
  }

  void message(String msg) {
    Main.last = msg;
    info.setText(msg);
    nm.notify(91, note(msg));
  }

  void invalidate() {
    clearPoint();
    if (api != null && api.active != null) {
      java.net.HttpURLConnection old = api.active;
      if (old != null) new Thread(old::disconnect).start();
    }
    int token = ++epoch;
    approved = false;
    if (ok != null) ok.setEnabled(false);
    IScreen s = screen;
    if (s != null)
      new Thread(
              () -> {
                try {
                  s.invalidate(token);
                } catch (Exception ignored) {
                }
              })
          .start();
  }

  void takeover(String why) {
    if (ended || paused) return;
    paused = true;
    invalidate();
    pause.setText("继续");
    message(why);
  }

  void resumeRun() {
    if (ended || screen == null) return;
    paused = false;
    invalidate();
    pause.setText("接管");
    startLoop(3);
  }

  void finish(String why) {
    if (ended) return;
    ended = true;
    invalidate();
    Main.last = why;
    if (running == this) running = null;
    Toast.makeText(this, why, Toast.LENGTH_LONG).show();
    stopForeground(true);
    stopSelf();
  }

  @Override
  public void onDestroy() {
    if (!ended) {
      ended = true;
      invalidate();
    }
    clearPoint();
    ui.removeCallbacksAndMessages(null);
    if (running == this) running = null;
    Shizuku.removeBinderDeadListener(died);
    if (bound)
      try {
        Shizuku.unbindUserService(args, this, true);
      } catch (Exception ignored) {
      }
    if (bar != null && bar.isAttachedToWindow()) wm.removeViewImmediate(bar);
    worker.shutdownNow();
    super.onDestroy();
  }

  boolean valid(int token) {
    return epoch == token && !ended && !paused;
  }

  void post(int token, Runnable work) {
    ui.post(
        () -> {
          if (valid(token)) work.run();
        });
  }

  void startLoop(int seconds) {
    int token = epoch;
    worker.submit(
        () -> {
          try {
            for (int i = seconds; i > 0 && valid(token); i--) {
              String msg = i + " 秒切回目标";
              post(token, () -> message(msg));
              Thread.sleep(1000);
            }
            if (!valid(token)) return;
            screen.invalidate(token);
            String result = loop(token);
            post(token, () -> finish(result));
          } catch (Vision.Refused e) {
            post(token, () -> finish(e.getMessage()));
          } catch (Exception e) {
            post(token, () -> takeover("连接异常，请检查"));
          }
        });
  }

  Bitmap capture() throws Exception {
    ParcelFileDescriptor pipe = screen.capture();
    if (pipe == null) throw new IOException();
    try (InputStream in = new ParcelFileDescriptor.AutoCloseInputStream(pipe)) {
      Bitmap b = BitmapFactory.decodeStream(in);
      if (b == null) throw new IOException();
      return b;
    }
  }

  static boolean differs(Bitmap a, Bitmap b, Command c, Rect skip) {
    int w = a.getWidth(), h = a.getHeight();
    if (b.getWidth() != w || b.getHeight() != h) return true;
    int changed = 0, total = 0;
    for (int y = 0; y < h; y += Math.max(1, h / 96))
      for (int x = 0; x < w; x += Math.max(1, w / 96)) {
        if (skip.contains(x, y)) continue;
        total++;
        if (delta(a.getPixel(x, y), b.getPixel(x, y))) changed++;
      }
    if (changed > total * .05) return true;
    if (c != null && c.points()) {
      int r = Math.min(w, h) / 35;
      for (int i = 1; i < c.parts.length; i += 2) {
        int cx = c.px(i, w), cy = c.px(i + 1, h);
        changed = total = 0;
        for (int x = Math.max(0, cx - r); x < Math.min(cx + r, w); x += 2)
          for (int y = Math.max(0, cy - r); y < Math.min(cy + r, h); y += 2) {
            total++;
            if (delta(a.getPixel(x, y), b.getPixel(x, y))) changed++;
          }
        if (changed > total * .08) return true;
      }
    }
    return false;
  }

  static boolean delta(int a, int b) {
    return Math.abs(Color.red(a) - Color.red(b))
            + Math.abs(Color.green(a) - Color.green(b))
            + Math.abs(Color.blue(a) - Color.blue(b))
        > 90;
  }

  boolean allowed(String fg) {
    if (fg.isEmpty()
        || !fg.contains("/")
        || getSystemService(KeyguardManager.class).isKeyguardLocked()
        || !getSystemService(PowerManager.class).isInteractive()
        || !Settings.canDrawOverlays(this)) return false;
    if (!nm.areNotificationsEnabled() || nm.getNotificationChannel(CHANNEL).getImportance() == 0)
      return false;
    String pkg = fg.split("/")[0];
    if (pkg.equals(getPackageName())
        || pkg.equals("com.android.systemui")
        || pkg.contains("permissioncontroller")
        || pkg.equals("moe.shizuku.privileged.api")) return false;
    if (pkg.contains("launcher") || pkg.contains("systemui")) return false;
    if (locked == null) locked = pkg;
    return pkg.equals(locked);
  }

  // Android may hide an attached overlay on security-sensitive screens.
  boolean controlsShown(Bitmap b, Rect r) {
    if (r.isEmpty()
        || r.left < 0
        || r.top < 0
        || r.right > b.getWidth()
        || r.bottom > b.getHeight()) return false;
    for (int y = r.top + dp(5); y < r.bottom - dp(4); y += dp(8)) {
      if (delta(b.getPixel(r.left + dp(3), y), 0xff23d7b6)) return false;
      if (delta(b.getPixel(r.left + dp(7), y), 0xff133541)) return false;
    }
    return true;
  }

  boolean blank(Bitmap image, Rect skip) {
    int lo = 255, hi = 0;
    for (int y = 0; y < image.getHeight(); y += 15)
      for (int x = 0; x < image.getWidth(); x += 15) {
        if (skip.contains(x, y)) continue;
        int v = Color.green(image.getPixel(x, y));
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }
    return hi - lo < 10;
  }

  int requests;

  String loop(int token) throws Exception {
    List<String> history = new ArrayList<>();
    ArrayList<Command> recent = new ArrayList<>();
    int stalls = 0, errors = 0, noEffect = 0;
    Bitmap previous = null, check = null;
    String checkFocus = "";
    while (valid(token) && requests < 24) {
      if (stalls >= 5) return handoff(token, "无进展，请接管");
      String focus = screen.foreground();
      if (!allowed(focus)) return handoff(token, "请切回目标应用");
      post(token, () -> message("观察中"));
      Thread.sleep(350 + stalls * 180);
      if (!valid(token)) break;
      Bitmap image = capture();
      Rect barArea = overlay;
      if (!valid(token)) break;
      if (!controlsShown(image, barArea)) return handoff(token, "控制条被隐藏，已暂停");
      if (blank(image, barArea)) {
        stalls++;
        check = null;
        continue;
      }
      if (!focus.equals(screen.foreground())) {
        stalls++;
        check = null;
        continue;
      }
      int w = image.getWidth(), h = image.getHeight();
      if (previous != null && (previous.getWidth() != w || previous.getHeight() != h)) {
        history.clear();
        recent.clear();
        previous = check = null;
        noEffect = 0;
      }
      boolean same =
          previous != null && !differs(previous, image, recent.get(recent.size() - 1), barArea);
      if (!same) noEffect = 0;
      long start = SystemClock.elapsedRealtime();
      Command c;
      if (!valid(token)) break;
      requests++;
      try {
        c =
            api.next(
                image, task, history.toString(), same || stalls > 0 || errors > 0 || check != null);
        errors = 0;
      } catch (Vision.Refused e) {
        throw e;
      } catch (Exception e) {
        check = null;
        if (++errors >= 3) return handoff(token, "接口异常或格式错误");
        Thread.sleep(errors * 800);
        continue;
      }
      if (!valid(token)) break;
      if (c.kind.equals("stop")) return handoff(token, "模型请求接管");
      if (c.kind.equals("wait") || SystemClock.elapsedRealtime() - start > 12000) {
        stalls++;
        check = null;
        continue;
      }
      boolean done = c.kind.equals("done");
      if (!done) {
        check = null;
        if (c.points())
          for (int i = 1; i < c.parts.length; i += 2)
            if (barArea.contains(c.px(i, w), c.px(i + 1, h))) return handoff(token, "请拖走控制条");
        if (same && noEffect >= 2) return handoff(token, "操作未生效");
        if (same && c.near(recent.get(recent.size() - 1))) {
          stalls++;
          continue;
        }
        int n = recent.size();
        if (n >= 4
            && c.near(recent.get(n - 2))
            && c.near(recent.get(n - 4))
            && recent.get(n - 1).near(recent.get(n - 3))) return handoff(token, "检测到循环");
        if (c.kind.equals("type") && !c.raw.substring(5).matches("[\\x20-\\x7e]+"))
          return handoff(token, "请手动输入中文");
        boolean ask =
            !auto
                || !Arrays.asList("tap", "scroll", "swipe", "fling", "back").contains(c.kind)
                || task.matches(".*(支付|付款|转账|授权|删除|发送|卸载|密码|购买|提交|登录).*");
        if (c.kind.equals("type") && !task.contains(c.raw.substring(5)))
          return handoff(token, "请核对并手动输入");
        if (ask) {
          approved = false;
          post(
              token,
              () -> {
                message(c.name());
                ok.setEnabled(true);
                showPoint(c, w, h);
              });
          long until = SystemClock.elapsedRealtime() + 20000;
          while (valid(token) && !approved && SystemClock.elapsedRealtime() < until)
            Thread.sleep(80);
          if (!valid(token)) break;
          if (!approved) return handoff(token, "确认超时");
          Thread.sleep(200);
        }
      }
      if (!valid(token)) break;
      Bitmap fresh = capture();
      if (!valid(token)) break;
      if (!controlsShown(fresh, overlay)) return handoff(token, "控制条被隐藏，已暂停");
      if (SystemClock.elapsedRealtime() - start > 30000
          || !barArea.equals(overlay)
          || !focus.equals(screen.foreground())
          || !allowed(focus)
          || differs(image, fresh, c, barArea)) {
        stalls++;
        check = null;
        continue;
      }
      if (done) {
        if (check != null && focus.equals(checkFocus) && !differs(check, fresh, null, barArea))
          return "模型已两次确认完成";
        check = fresh;
        checkFocus = focus;
        stalls++;
        continue;
      }
      if (!valid(token)) break;
      if (!screen.act(c.raw, w, h, focus, token)) return "执行状态不明，已停止";
      previous = image;
      recent.add(c);
      history.add(c.name());
      if (history.size() > 6) history.remove(0);
      stalls = 0;
      noEffect++;
    }
    return "已达请求上限";
  }

  String handoff(int token, String why) {
    post(token, () -> takeover(why));
    return why;
  }
}
