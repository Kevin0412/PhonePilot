package io.phonepilot.vision;

import android.app.*;
import android.content.*;
import android.graphics.*;
import android.net.Uri;
import android.os.*;
import android.provider.Settings;
import android.text.InputType;
import android.view.*;
import android.widget.*;
import rikka.shizuku.Shizuku;

public final class Main extends Activity {
  static volatile String last = "尚未开始";
  static String memoryKey = "", memoryTask = "";
  static Vision client;
  static String goal;
  static boolean auto;
  EditText base, model, key, task;
  TextView info;
  CheckBox unattended, consent;
  SharedPreferences prefs;
  final Shizuku.OnRequestPermissionResultListener granted = (code, result) -> refresh();
  final Shizuku.OnBinderReceivedListener connected = () -> refresh();

  int dp(int n) {
    return Math.round(n * getResources().getDisplayMetrics().density);
  }

  LinearLayout panel;

  TextView label(String s, int size) {
    TextView t = new TextView(this);
    t.setText(s);
    t.setTextSize(size);
    t.setTextColor(0xff163441);
    t.setPadding(0, dp(7), 0, dp(4));
    panel.addView(t);
    return t;
  }

  EditText field(String name, String value, boolean password) {
    label(name, 13);
    EditText e = new EditText(this);
    e.setSingleLine();
    e.setSaveEnabled(false);
    e.setTextSize(16);
    e.setTextColor(0xff112d34);
    e.setText(value);
    e.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO_EXCLUDE_DESCENDANTS);
    if (password)
      e.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
    panel.addView(e);
    return e;
  }

  void button(String name, Runnable action) {
    Button b = new Button(this);
    b.setText(name);
    b.setAllCaps(false);
    b.setTextColor(Color.WHITE);
    b.setBackgroundColor(0xff006c63);
    b.setOnClickListener(v -> action.run());
    LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, dp(48));
    lp.topMargin = dp(8);
    panel.addView(b, lp);
  }

  void tip(String msg) {
    Toast.makeText(this, msg, Toast.LENGTH_LONG).show();
  }

  boolean ready() {
    return Shizuku.pingBinder() && Shizuku.checkSelfPermission() == 0;
  }

  void refresh() {
    if (info != null)
      info.setText(
          (ready() ? "Shizuku 已授权" : "等待 Shizuku 授权")
              + "  ·  "
              + (Settings.canDrawOverlays(this) ? "悬浮窗已开" : "悬浮窗未开")
              + "\n"
              + last);
  }

  @Override
  public void onCreate(Bundle saved) {
    super.onCreate(saved);
    getWindow().addFlags(WindowManager.LayoutParams.FLAG_SECURE);
    getWindow().setStatusBarColor(0xff163441);
    prefs = getSharedPreferences("api", MODE_PRIVATE);
    ScrollView sv = new ScrollView(this);
    panel = new LinearLayout(this);
    panel.setOrientation(LinearLayout.VERTICAL);
    panel.setPadding(dp(20), dp(18), dp(20), dp(28));
    sv.addView(panel);
    sv.setBackgroundColor(0xfff5f9f8);
    setContentView(sv);
    label("PhonePilot", 29).setTypeface(Typeface.DEFAULT_BOLD);
    info = label("", 14);
    button(
        "连接 Shizuku",
        () -> {
          if (!Shizuku.pingBinder()) {
            tip("请先在 Shizuku 中启动服务");
            return;
          }
          if (!ready()) Shizuku.requestPermission(70);
          else tip("已授权");
        });
    button(
        "允许悬浮控制条",
        () -> {
          try {
            startActivity(
                new Intent(
                    Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                    Uri.parse("package:" + getPackageName())));
          } catch (Exception e) {
            tip("请在系统设置中允许显示在其他应用上层");
          }
        });
    base = field("Base URL", prefs.getString("base", "https://api.openai.com/v1"), false);
    model = field("视觉模型 ID", prefs.getString("model", ""), false);
    key = field("API Key · 仅保存在进程内存", memoryKey, true);
    task = field("任务", memoryTask, false);
    task.setHint("例如：进入显示设置，看到亮度选项就完成");
    consent = new CheckBox(this);
    consent.setText("允许将当前整屏截图、任务和近期动作发送至上方接口");
    panel.addView(consent);
    unattended = new CheckBox(this);
    unattended.setText("在当前应用内连续执行低风险动作（默认逐步确认）");
    panel.addView(unattended);
    label("先打开目标应用，再返回这里。开始后有 5 秒切回目标。请使用全屏，关闭敏感信息通知。点击接管可暂停并手动操作。", 14);
    button("开始任务", this::begin);
    button(
        "停止运行",
        () -> {
          Pilot.cancel();
          refresh();
        });
    Shizuku.addBinderReceivedListenerSticky(connected);
    Shizuku.addRequestPermissionResultListener(granted);
  }

  @Override
  protected void onResume() {
    super.onResume();
    refresh();
  }

  @Override
  protected void onPause() {
    memoryTask = task.getText().toString();
    memoryKey = key.getText().toString();
    prefs
        .edit()
        .putString("base", base.getText().toString())
        .putString("model", model.getText().toString())
        .apply();
    super.onPause();
  }

  @Override
  protected void onDestroy() {
    Shizuku.removeBinderReceivedListener(connected);
    Shizuku.removeRequestPermissionResultListener(granted);
    super.onDestroy();
  }

  void begin() {
    if (Pilot.running != null) {
      tip("请先停止当前任务");
      return;
    }
    if (!ready() || !Settings.canDrawOverlays(this)) {
      tip("请先开启 Shizuku 和悬浮窗权限");
      return;
    }
    if (Build.VERSION.SDK_INT >= 33
        && checkSelfPermission("android.permission.POST_NOTIFICATIONS") != 0) {
      requestPermissions(new String[] {"android.permission.POST_NOTIFICATIONS"}, 2);
      return;
    }
    if (!getSystemService(NotificationManager.class).areNotificationsEnabled()) {
      tip("请开启通知以保留紧急停止入口");
      return;
    }
    if (!consent.isChecked()) {
      tip("请确认截图发送范围");
      return;
    }
    goal = task.getText().toString().trim();
    if (goal.isEmpty()) {
      tip("请填写任务");
      return;
    }
    try {
      client =
          new Vision(
              base.getText().toString(), model.getText().toString(), key.getText().toString());
    } catch (Exception e) {
      tip("请检查 HTTPS 接口地址和模型名称");
      return;
    }
    auto = unattended.isChecked();
    consent.setChecked(false);
    unattended.setChecked(false);
    startForegroundService(new Intent(this, Pilot.class).setAction("start"));
    moveTaskToBack(true);
  }
}
